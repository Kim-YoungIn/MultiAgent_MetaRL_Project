# TASK-024: Candidate 2 (`Equivariant + 2nd-Order MAML`) + `EquivariantDRQN` Mechanism Dissection

- **Assigned Agent:** Codex CLI (`experiment_worker`)
- **Assigned Role:** `experiment_worker`
- **Status:** `QUEUED`
- **Lead:** `Antigravity-Gemini`
- **Reference Context:** Read `AGENTS.md`, `handoff/BOARD.md`, `src/mamrl/study_u3b_maml_vs_incontext.py`, `src/mamrl/agents/equivariant_drqn.py`, `src/mamrl/study_exp3b_controls.py`, and `configs/exp3b_d031_n10.json`.

## Objective

Implement and unit-test `src/mamrl/study_equiv_maml_ablation.py` (with `configs/equiv_maml_ablation.json` and `tests/test_equiv_maml_ablation.py`) covering two tightly linked, high-value investigations:

### Part 1 — Candidate 2: `Equivariant + 2nd-Order MAML` (L4 × L5 Complementarity & Self-Play Symmetry Breaking)
Test whether combining exact $S_4$ permutation equivariance (L4) with exact 2nd-order MAML (L5) produces additive gains over L4-only / L5-only AND whether test-time inner-loop weight updates (`equiv_maml2` / `equiv_online_ft`) break `Equiv×Equiv`'s self-play symmetry trap on unseen `dual_eq_battle`:
1. **`EquivariantMAMLNet`** (wrapping exact $S_4$ equivariant tokenwise GRU `token_dim=6, hidden_dim=32, n_actions=4`):
   - MUST be 100% `torch.func.functional_call`-compatible AND dtype-preserving (use `dtype=x_seq.dtype` for `init_hidden` and `one_hot(...).to(h_seq.dtype)` so exact **float64 finite-difference gradient verification** works to `<= 1e-6`!).
   - Accepts full sequence `x_seq: (B, T+1, 4, 6)` so Double-DQN stop-gradient targets (`ddqn_targets`) use aligned full recurrent history (identical to `study_u3b_maml_vs_incontext.py`).
   - Exact $S_4$ equivariance BEFORE adaptation (`K=0`): `Q(pi(x)) == pi(Q(x))` to `< 1e-6`.
2. **Matched Neural Methods (EXACT equal offline transition budget on `VectorizedSemanticGameEnv(n_sem_train=4, eval_suite='in_dist')`):**
   - `equiv_incontext_frozen` (L4 only, frozen weights at eval)
   - `equiv_online_ft` (reuses `equiv_incontext_frozen` checkpoint — 0 extra offline transitions; performs `eval_inner_steps=2` SGD on $K$ live support episodes)
   - `equiv_fomaml` (L4 + 1st-order MAML, detached inner steps)
   - `equiv_maml2` (L4 + exact 2nd-order MAML, `create_graph=True` through smooth-clipped SGD steps `coef = (1 + sq / max_inner_grad_norm^2).rsqrt()`, logging `hessian_grad_diff_norm`)
   - `onehot_maml2` (L5 only, `PublicDRQN(obs_dim=11, hidden_dim=64, n_actions=4)` + exact 2nd-order MAML on the EXACT same task stream & offline transition budget)
   - Reference: `ucb_vs_ucb` (persistent `SymUCBPolicy` across support + query episodes).
3. **Training & Evaluation Config (`configs/equiv_maml_ablation.json`):**
   - `seeds: [1001, 1002, 1003, 1004, 1005]`, `workers: 8`, `horizon: 24`.
   - Part 1 MAML training: `maml_iterations: 160`, `maml_warmup_iters: 10`, `meta_batch_tasks: 4`, `support_episodes: 6`, `query_episodes: 6`, `replay_capacity: 192`, `inner_steps: 2`, `eval_inner_steps: 2`, `inner_lr: 0.01`, `outer_lr: 0.003`, `max_inner_grad_norm: 5.0`, `lambda_y: 1.5`, `lambda_r: 1.0`, `gamma: 1.0`, `tau: 0.05`, `diagnostic_every: 10`.
   - Part 1 Eval (`k_shots: [0, 1, 4, 8]`, `eval_adapt_eps: 0.10`, `eval_task_instances: 16`, `eval_query_episodes: 16`, cost-inclusive!):
     - **Regime A (`vs_ucb`):** evaluate across `('unseen_perm', 'unseen_params', 'unseen_family')` vs `SymUCBPolicy` (same CRN query seeds across all methods and `K`).
     - **Regime B (`self_xseed` on `unseen_family` `dual_eq_battle`):** pair `(seed_i, seed_{(i+1) % N})` for all 5 neural methods. During $K$ live support episodes, P1 and P2 play each other LIVE (`eval_adapt_eps=0.10`), each collecting ONLY its own public `(x, a, y, r)` tensor; then BOTH independently adapt their weights via `adapt_parameters` (for `online_ft`, `fomaml`, `maml2`) on their own support episodes; then play `eval_query_episodes=16` greedy episodes against each other! Report `welfare_mean`, `welfare_median`, `p1_return`, `p2_return`, `high_eq_late_rate` (turns 12..23 joint `(1,1)` under canonical inverse permutation), `mutual_eq_late_rate` (`(1,1)` or `(2,2)`), `miscoord_early_rate` (turns 0..7 `(1,2)` or `(2,1)`), `cumulative_cost_inclusive_welfare`, `adapt_gain_k_minus_0`, and `param_delta_l2`.
   - **Self-contained resumability:** atomic checkpoint + SHA-256 `receipt.json` per fit and eval job, identical to `study_u3b_maml_vs_incontext.py`.

### Part 2 — `EquivariantDRQN` Mechanism Dissection (External Review §6.2)
Separate **(1) factored per-action memory slots (4×32=128)**, **(2) cross-action weight sharing (exact $S_4$ equivariance)**, and **(3) cross-action relational mean-pool**:
1. Train TWO new ablation architectures on `VectorizedSemanticGameEnv(n_sem_train=4, eval_suite='in_dist')` with the **EXACT SAME training hyperparameters as `configs/exp3b_d031_n10.json`** (`n_iters=300`, `warmup_iters=45`, `batch_episodes=64`, `horizon=24`, `hidden_dim=32`, `replay_capacity=8192`, `grad_steps_per_iter=8`, `minibatch_episodes=128`, `lr=0.003`, `gamma=1.0`, `polyak_tau=0.05`, `aux_opp_weight=1.5`, `aux_r_weight=1.0`, `seeds=[1001..1005]`):
   - **`equiv_shared_nopool`** (`EquivariantNoPoolQNet`): shared tokenwise `GRUCell(TOKEN_FEAT_DIM, hidden_dim)` + shared `q_head(hidden_dim -> 1)` + shared `pred_opp_head` / `pred_r_head` with **NO cross-action mean-pool `h_mean`** (each action slot sees only its own hidden state, plus `h_chosen` and `1[j==a]` in `pred_opp_head`? Even cleaner: `pred_opp_head` takes `[h_seq, h_chosen, 1[j==a]]` without `h_mean`, and `GRUCell` + `q_head` + `pred_r_head` have ZERO cross-action `h_mean`!). Still exact $S_4$ equivariant!
   - **`slot_unshared_pool_aug`** (`UnsharedSlotPoolQNet`): 4 **independent/unshared** `GRUCell(TOKEN_FEAT_DIM + hidden_dim, hidden_dim)` + 4 independent `q_head` / `pred_opp_head` / `pred_r_head` slots WITH the exact same cross-action `h_mean = h.mean(dim=1)` pooling, trained WITH random $S_4$ permutation augmentation (`augment=True` on token axis + actions `a`, `opp`, identical to `onehot_aux_yr_s128_aug`!). Same 4×32=128 factored state and pooling, NO weight sharing!
2. Load receipt-verified sealed checkpoints from `runs/exp3b_d031_n10/fits/` (seeds `1001..1005`, frozen verified!) for:
   - **`equiv_shared_pool`** (`equiv_aux_yr_n4_b1_seed{seed}/checkpoint.pt`)
   - **`onehot_s128_aug`** (`onehot_aux_yr_s128_aug_seed{seed}/checkpoint.pt`)
3. Evaluate ALL 4 models (`equiv_shared_pool`, `equiv_shared_nopool`, `slot_unshared_pool_aug`, `onehot_s128_aug`) + `ucb` on the exact same CRN test episodes (`n_eval_episodes=512`, `eval_seed_base=99200`) across all 4 suites (`in_dist`, `unseen_perm`, `unseen_params`, `unseen_family`) × BOTH `vs_ucb` and `self_xseed`!
4. Compute hierarchical paired bootstrap (10,000 resamples) + seed Student-t 95% CIs + sign counts for all 4 key contrasts:
   - `equiv_shared_pool - slot_unshared_pool_aug` (Pure Weight-Sharing Equivariance)
   - `equiv_shared_pool - equiv_shared_nopool` (Pure Cross-Action Relational Pooling)
   - `slot_unshared_pool_aug - onehot_s128_aug` (Pure Factored Per-Action Memory)
   - `equiv_shared_pool - onehot_s128_aug` (Total Equivariant Advantage)

## Output Files (when executed in production later)
- `results/equiv_maml_ablation/manifest.json`, `summary.json`, and 6 CSVs in `results/equiv_maml_ablation/tables/`:
  - `equiv_maml_vs_ucb_methods.csv`, `equiv_maml_vs_ucb_contrasts.csv`
  - `equiv_maml_selfplay_methods.csv`, `equiv_maml_selfplay_contrasts.csv`
  - `equiv_mechanism_ablation_methods.csv`, `equiv_mechanism_ablation_contrasts.csv`
- CLI flags: `--config configs/equiv_maml_ablation.json --workers 8` (plus optional `--part {all,maml,ablation}` for modular execution if desired; default `all`).

## Mandatory Tests (`tests/test_equiv_maml_ablation.py`)
1. Exact **float64 finite-difference check** of `equiv_maml2` 2nd-order outer gradient (`max_abs_diff <= 1e-6`, `rel_diff <= 1e-5`) and non-zero `hessian_grad_diff_norm` vs `equiv_fomaml`.
2. Exact $S_4$ permutation equivariance check (`< 1e-6`) for `EquivariantMAMLNet` AND `EquivariantNoPoolQNet`, and verification that `UnsharedSlotPoolQNet` is NOT equivariant at random init while having exact 4×32=128 state shape and `augment` permutation consistency.
3. Self-play support/query isolation check: P1 and P2 independently adapt ONLY on their own public trajectories with zero cross-player parameter/state leakage, and identical CRN query seeds across `K`.
4. Tiny end-to-end smoke test of BOTH Part 1 and Part 2 (using tiny temporary `runs/` and `results/` dirs, 2 seeds, tiny iters) verifying all 6 CSV schemas, receipts, and resumability.

## Allowed Write Paths
- `src/mamrl/study_equiv_maml_ablation.py`
- `configs/equiv_maml_ablation.json`
- `tests/test_equiv_maml_ablation.py`
- `handoff/reports/TASK-024_equiv_maml_ablation_impl.md`

## Acceptance Criteria
- Implementation only + tiny smoke tests in `unittest` (do NOT run the full production training — Lead will run production after reviewing).
- `PYTHONPATH=src .venv/bin/python -m unittest tests/test_equiv_maml_ablation.py -v` passes 100%.
- Report `handoff/reports/TASK-024_equiv_maml_ablation_impl.md` (`<= 120` lines) summarizing architecture, FD verification accuracy, parameter counts, and test results.
