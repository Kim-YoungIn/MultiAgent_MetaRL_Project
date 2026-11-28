# Task Brief: `TASK-019` — `U3-A` Rigorous Higher-Order Bilevel / Double Meta-Gradient Auxiliary Discovery

- **Task ID:** `TASK-019`
- **Assigned Agent:** `Codex CLI`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`
- **Priority:** `HIGH`

## Objective
Implement a mathematically rigorous, unit-tested study (`src/mamrl/study_u3_bilevel_aux.py`, `configs/u3_bilevel_aux.json`, `tests/test_u3_bilevel_aux.py`) evaluating **true higher-order bilevel (double-gradient) auxiliary task discovery** via `torch.func.functional_call` + `torch.autograd.grad(..., create_graph=True)` head-to-head against our existing 1st-order local cosine gates on TWO benchmarks:
1. **Track 1A (`R3 + Distractor`, `T=24`, 4 candidate aux heads: `cand_y, cand_r, cand_noise1, cand_noise2`, 5 seeds `1001..1005`):**
   - Exact parity with `src/mamrl/study_exp4b_compact.py` (`AuxDiscoveryQNet`, `encode_public_obs`, `compute_recurrent_double_dqn_targets`, `configs/exp4b_compact_multibarrier.json` `r3_distractor` hyperparams).
   - Import & SHA-256 verify existing sealed checkpoints from `runs/exp4b_compact_multibarrier/fits/r3_<arm>_seed<S>/` for baselines: `drqn_vanilla`, `drqn_aux_yr`, `drqn_aux_uniform`, `drqn_aux_discovery` (with clean fallback to training if an import directory is absent, e.g., in tiny smoke tests!).
   - Train 3 new bilevel arms (`5 seeds = 15 fits`):
     - `bilevel_global_m1`: 1-step differentiable inner SGD (`create_graph=True`) on $\mathcal{B}_{\text{tr}}$ → outer TD validation loss on strictly disjoint $\mathcal{B}_{\text{val}}$ (`meta_every=8` grad steps = 1 meta-update per post-warmup iteration).
     - `bilevel_global_m2`: **2-step true higher-order Hessian-vector** differentiable inner SGD (`create_graph=True` through both steps!) → outer TD validation loss on disjoint $\mathcal{B}_{\text{val}}$.
     - `bilevel_samebatch_m1`: identical to `bilevel_global_m1` EXCEPT $\mathcal{B}_{\text{val}} = \mathcal{B}_{\text{tr}}$ (control testing whether held-out validation prevents distractor overfitting).
2. **Track 1B (`Exp 6B` Multi-Family Conflict `F1+F2+F3`, `T=48`, 6 candidate aux heads, 5 seeds `1001..1005`):**
   - Exact parity with `src/mamrl/study_exp6_ordinal.py` (`OrdinalAuxDRQN`, `PublicEncoder`, `recurrent_double_dqn_targets`, `DynamicGate`, `jensen_shannon`, `configs/exp6_ordinal.json` hyperparams).
   - Import & SHA-256 verify existing sealed checkpoints from `runs/exp6_ordinal/fits/6b_mixed_<arm>_seed<S>/` for baselines: `aux_yr`, `uniform`, `global_gate`, `dyn_gate`, `masked`, `prior_only` (with clean fallback to training if absent in unit tests!).
   - Train 4 new bilevel arms (`5 seeds = 20 fits`):
     - `bilevel_global_m1`: 1-step bilevel global simplex weights $w_\eta \in \Delta^5$ (`floor=1e-4`) on disjoint balanced-3-family $\mathcal{B}_{\text{val}}$ (`meta_every=4` grad steps = 1 meta-update per iteration).
     - `bilevel_global_m2`: **2-step true higher-order Hessian-vector** bilevel global simplex weights on disjoint balanced-3-family $\mathcal{B}_{\text{val}}$.
     - `bilevel_dyn_m1`: 1-step bilevel **context-conditioned dynamic gate** `DynamicGate(hidden_dim=64, n_heads=6, floor=1e-4)` updated strictly via $\nabla_\eta \mathcal{L}_{\text{TD}}(\theta^{(1)}(\eta); \mathcal{B}_{\text{val}})$ (detached hidden input `h.detach()` so `gate` receives ONLY outer bilevel meta-gradients).
     - `bilevel_dyn_m1_samebatch`: identical to `bilevel_dyn_m1` EXCEPT $\mathcal{B}_{\text{val}} = \mathcal{B}_{\text{tr}}$.

## Mandatory Mathematical & Engineering Requirements
1. **Exact Higher-Order Bilevel Core (`bilevel_meta_step`):**
   - Run strictly on CPU (`torch.set_num_threads(1)` per worker, `mp.get_context("spawn")`) so `nn.GRU` double-backward is 100% supported and deterministic (never rely on cuDNN RNN double-backward).
   - Separate inner parameters $\theta$ (`gru`, `q_head`, all candidate `aux` heads) from meta-parameters $\eta$ (`meta_logits` for global gates, or `gate.parameters()` for dynamic gate). Meta-parameters MUST NOT be updated by inner SGD or inner `Adam`.
   - Pre-sample random distractor labels (`z_bern`, `z_shuf_idx` for 6B; `z1`, `z2` already stored in replay for R3) ONCE per meta-step and pass them explicitly into candidate aux loss calculation so `M=2` steps and finite-difference unit tests are 100% deterministic.
   - Compute Double-DQN targets `targets_tr` and `targets_val` with `torch.no_grad()` from frozen `target_net` and detached `q_online`.
   - For `m in range(inner_steps)`:
     - Use `torch.func.functional_call` with current `fast_params` to compute `(q_in, h_in)` and all candidate `aux` losses (using `fast_params` for aux heads as well, e.g., via a helper forward or `functional_call` method!).
     - Compute `loss_in = td_in.mean() + aux_scale * weighted_aux_in.mean()`.
     - Compute `grads = torch.autograd.grad(loss_in, tuple(fast_params.values()), create_graph=True, allow_unused=True)`.
     - Apply smooth differentiable global-norm clipping (`clip_coef = (max_inner_grad_norm / (total_norm + 1e-12)).clamp(max=1.0)`) and update `fast_params = {k: v - inner_lr * g * clip_coef if g is not None else v ...}`.
   - Compute outer validation loss `meta_loss = td_val_loss(functional_call(..., fast_params, (x_val,)), a_val, targets_val).mean()`.
   - Compute exact `meta_grads = torch.autograd.grad(meta_loss, meta_params, allow_unused=False)`.
   - Update meta-parameters with dedicated `meta_opt = torch.optim.Adam(meta_params, lr=meta_lr)` (clip `meta_grads` norm to `5.0`; for global `meta_logits`, clamp logits to `[-6.0, 6.0]` after step so simplex stays alive).
   - Default bilevel hyperparams in `configs/u3_bilevel_aux.json`: `inner_lr: 0.01`, `max_inner_grad_norm: 5.0`, `meta_lr_global: 0.05`, `meta_lr_dyn: 0.003`, `gate_floor: 0.0001`.
   - **Disjoint validation sampling (`same_batch=False`):** Draw `2 * minibatch_episodes` WITHOUT replacement from the replay pool (per family in 6B, or from replay in R3 when `size >= 2 * minibatch_episodes`, splitting cleanly into disjoint `tr` and `val` halves). Never overlap episode indices between `B_tr` and `B_val`!
2. **Diagnostic Logging (Essential for Positive, Conditional, and Negative/Null Scientific Value):**
   - Record per-meta-step trace in `train_curve.csv` and summarize in `receipt.json`:
     - `val_td_loss_before`, `val_td_loss_after`, `val_td_delta` (`after - before`),
     - `meta_grad_norm`, `outer_grad_snr` (`mean_i(|mean_t(g_{t,i})| / (std_t(g_{t,i}) + 1e-8))` across meta-steps),
     - Final & trace learned weights (`learned_weights`), `noise_weight_mass` (sum of weights on pure noise distractors),
     - Periodic checkpointed/logged `val_td_loss` vs periodic quick eval return (every ~50 iters on a fixed tiny eval probe, e.g. 64 episodes, strictly zero-leakage) so we can compute **`val_td_return_corr`** (Spearman/Pearson correlation between outer validation TD loss and actual episode return!) — directly testing the Outer-Objective Mismatch Hypothesis!
3. **Evaluation, Statistical Protocol & Output Contract:**
   - Reuse exact evaluators from `study_exp4b_compact.py` (for `R3+Distractor`, `n_eval_episodes=512`, Layer-1 K=4 rule ID & commitment value) and `study_exp6_ordinal.py` (for `6B` on `trust_ladder`, `bait_switch`, `stag_escalation`, `eval_horizons=[48, 64]`, `n_eval_episodes=512`, `eval_seed_base=99000`, `gate_js_mean` across the 3 families!).
   - Report BOTH 10,000-resample hierarchical paired bootstrap (`delta_return=0.30`, 4-way verdict) AND exact **seed-level Student-t 95% CI** (`df = N - 1`) AND **`k/N` seed sign counts** (`seeds_positive`, `seeds_negative`, `seeds_tied`).
   - Output compact CSVs + `summary.json` + `manifest.json` under `results/u3_bilevel_aux/` (and raw fits/checkpoints under gitignored `runs/u3_bilevel_aux/`):
     - `results/u3_bilevel_aux/tables/r3_bilevel_methods.csv`
     - `results/u3_bilevel_aux/tables/r3_bilevel_contrasts.csv`
     - `results/u3_bilevel_aux/tables/exp6b_bilevel_methods.csv`
     - `results/u3_bilevel_aux/tables/exp6b_bilevel_gates.csv`
     - `results/u3_bilevel_aux/tables/exp6b_bilevel_contrasts.csv`
4. **Mandatory Unit Tests (`tests/test_u3_bilevel_aux.py`):**
   - **Test 1 (Float64 Finite-Difference Exactness — `M=1` Global):** Verify `bilevel_meta_step(..., inner_steps=1)` exact gradient matches central finite difference (`eps=1e-6` in `float64`) with `rel_err < 1e-5` on `nn.GRU` model!
   - **Test 2 (Float64 Finite-Difference Exactness — `M=2` Higher-Order HVP!):** Verify `bilevel_meta_step(..., inner_steps=2)` exact gradient matches central finite difference in `float64` with `rel_err < 1e-5` **AND explicitly assert** that the exact `M=2` gradient differs measurably from the 1st-order truncated (`create_graph=False` on step 1) gradient — mathematically proving the 2nd-order Hessian-vector product is active!
   - **Test 3 (Float64 Finite-Difference Exactness — `DynamicGate` `M=1`):** Verify `bilevel_meta_step` for `DynamicGate` (`h.detach()`) matches central finite difference in `float64` with `rel_err < 1e-5` AND verify `gate` params are NOT modified by inner step!
   - **Test 4 (Disjoint Batch Split & Zero Leakage):** Verify `tr_idx ∩ val_idx = ∅` when `same_batch=False`, exact equality when `same_batch=True`, and unprivileged inputs (no `theta`/family label).
   - **Test 5 (Tiny End-to-End Smoke + Atomic Resume + All 5 CSVs + Schema Check):** Run full pipeline on tiny config (2 seeds, tiny iters/episodes) into a temp dir, re-run to verify atomic SHA-256 resume skips training cleanly, and assert all 5 CSVs + `t_ci_low/t_ci_high` + `gate_js_mean` + `outer_grad_snr` exist with finite values.

## Allowed Write Paths
- `src/mamrl/study_u3_bilevel_aux.py`
- `configs/u3_bilevel_aux.json`
- `tests/test_u3_bilevel_aux.py`
- `handoff/reports/TASK-019_u3_bilevel_aux_impl.md`

## Validation & Deliverable
- Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_u3_bilevel_aux.py -v` and ensure ALL tests PASS.
- Do **NOT** launch the full 5-seed production study inside this worker task; the Lead Agent will run the full study after reviewing your code and tests.
- Write a concise implementation & verification report (<= 120 lines) to `handoff/reports/TASK-019_u3_bilevel_aux_impl.md` covering exact math verification (`rel_err` numbers!), HVP non-zero check, estimated runtime, and any edge cases.
