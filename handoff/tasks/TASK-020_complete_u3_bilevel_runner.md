# Task Brief: `TASK-020` — Complete `U3-A` Bilevel Auxiliary Discovery Runner, Evaluation & Smoke Test

- **Task ID:** `TASK-020`
- **Assigned Agent:** `Codex CLI`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`
- **Priority:** `HIGH`

## Context
`TASK-019` already implemented and verified (via float64 finite-difference unit tests, `rel_err <= 4.41e-6` and verified non-zero HVP) the exact bilevel core (`FunctionalAuxAdapter`, `bilevel_meta_step`, `split_indices`, `sample_ordinal_distractors`) in `src/mamrl/study_u3_bilevel_aux.py`. Keep that verified core intact and complete the full study runner, checkpoint import/resume, evaluation, 5 CSV tables, and end-to-end smoke test.

## Required Deliverables in `src/mamrl/study_u3_bilevel_aux.py` & `configs/u3_bilevel_aux.json`
1. **Track 1A (`R3 + Distractor`, `T=24`, 4 candidate aux heads `cand_y, cand_r, cand_noise1, cand_noise2`):**
   - Exact parity with `src/mamrl/study_exp4b_compact.py` (`AuxDiscoveryQNet`, `encode_public_obs`, `compute_recurrent_double_dqn_targets`, `VectorizedDelayedResponseEnv`, `r3_distractor` config from `configs/exp4b_compact_multibarrier.json`).
   - Baseline arms imported & SHA-256 verified from `runs/exp4b_compact_multibarrier/fits/r3_<arm>_seed<S>/` (`drqn_vanilla`, `drqn_aux_yr`, `drqn_aux_uniform`, `drqn_aux_discovery`), with clean fallback to training inside `output_dir` if the source directory is missing (e.g., unit-test temp dir). Note: inspect `runs/exp4b_compact_multibarrier/fits/r3_drqn_aux_discovery_seed1001/receipt.json` & `checkpoint.pt` schema so loading is 100% exact!
   - 3 new bilevel arms trained (`5 seeds = 15 fits`):
     - `bilevel_global_m1`: `inner_steps=1`, `same_batch=False`, `meta_every=r3_meta_every` (`8`, i.e., `g_step == 0` once per post-warmup iteration, once `size >= 2 * minibatch_episodes`).
     - `bilevel_global_m2`: `inner_steps=2`, `same_batch=False`, `meta_every=r3_meta_every` (true 2nd-order HVP).
     - `bilevel_samebatch_m1`: `inner_steps=1`, `same_batch=True`, `meta_every=r3_meta_every`.
   - Inner parameter update uses `Adam(lr=r3_cfg['lr'])` over inner parameters (`qnet.parameters()`, strictly disjoint from `meta_logits`), `clip_grad_norm_(..., 5.0)`, and Polyak `0.05`, using detached current `gate_w * aux_scale`.
   - Evaluation (`n_eval_episodes=512`, paired balanced `theta`, exact same evaluator + Layer-1 `K=4` `rule_id_rate_k4` & `L1_commit_k4` from `study_exp4b_compact.py` / `mamrl.eval.exact_dp`).
2. **Track 1B (`Exp 6B` Multi-Family `F1+F2+F3`, `T=48`, 6 candidate aux heads):**
   - Exact parity with `src/mamrl/study_exp6_ordinal.py` (`OrdinalAuxDRQN`, `PublicEncoder`, `recurrent_double_dqn_targets`, `DynamicGate`, `jensen_shannon`, `evaluate`, `configs/exp6_ordinal.json`).
   - Baseline arms imported & SHA-256 verified from `runs/exp6_ordinal/fits/6b_mixed_<arm>_seed<S>/` (`aux_yr`, `uniform`, `global_gate`, `dyn_gate`, `masked`, `prior_only`), with clean fallback to training if absent.
   - 4 new bilevel arms trained (`5 seeds = 20 fits`):
     - `bilevel_global_m1`: `inner_steps=1`, `same_batch=False`, `meta_every=ordinal_meta_every` (`4`, i.e., `g_step == 0` once per iteration once per-family replay pool has `>= 2 * minibatch_episodes` episodes).
     - `bilevel_global_m2`: `inner_steps=2`, `same_batch=False`, `meta_every=ordinal_meta_every`.
     - `bilevel_dyn_m1`: `inner_steps=1`, `same_batch=False`, `meta_every=ordinal_meta_every`, updating `model.gate` strictly via `bilevel_meta_step` (exclude `model.gate.parameters()` from inner `Adam`!).
     - `bilevel_dyn_m1_samebatch`: identical to `bilevel_dyn_m1` except `same_batch=True`.
   - **Important replay detail for 6B:** In `study_exp6_ordinal.py`, iteration 1 only has `batch_episodes=32` episodes per family (`minibatch_episodes=32`). For `same_batch=False`, require `len(pool_f) >= 2 * minibatch_episodes` (which becomes true from iteration 2 onward!) before running `bilevel_meta_step`; on iteration 1 simply skip the meta-step and keep uniform initial weights `1/6`.
   - For `bilevel_global_*`, save `global_weights` into `model.global_weights` buffer so evaluation logs learned weights cleanly! For `bilevel_dyn_*`, `model.gate(h)` already produces per-step weights during evaluation, yielding exact per-family mean weights and pairwise `gate_js_mean` across `F1, F2, F3`!
3. **Diagnostics & Outer-Objective Alignment:**
   - Every bilevel fit logs in `train_curve.csv` and summarizes in `receipt.json`:
     - `val_td_loss_before`, `val_td_loss_after` (clearly documented as virtual-step post-inner TD loss), `val_td_delta`, `meta_grad_norm`, `outer_grad_snr` (mean across meta-gradient entries of `|mean_t(g_t)| / (std_t(g_t) + 1e-8)`), `learned_weights` (final mean weights), `noise_weight_mass`.
     - Periodic probe every `probe_every` iters (default `50` in prod, `1` in smoke; `probe_episodes=64`, zero-leakage) recording `(val_td_loss_before, probe_return)` so `receipt.json` reports **`val_td_return_corr`** (Pearson correlation across probe checkpoints, or `None` if fewer than 3 finite points or zero variance).
4. **CLI, Multiprocessing & Atomic Resume:**
   - CLI: `PYTHONPATH=src .venv/bin/python -m mamrl.study_u3_bilevel_aux --config configs/u3_bilevel_aux.json --workers 4`
   - Use `mp.get_context("spawn")` (`ProcessPoolExecutor(..., mp_context=mp.get_context("spawn"))`) and `torch.set_num_threads(1)` per worker.
   - Atomic `tmp -> replace` for `checkpoint.pt`, `receipt.json`, `manifest.json`, `summary.json`, and all CSVs. Re-running verifies `checkpoint_sha256` and skips completed fits cleanly.
5. **5 Required Compact CSV Outputs under `results/u3_bilevel_aux/tables/` (plus `manifest.json`, `summary.json`):**
   - `r3_bilevel_methods.csv` (Mean, Median, IQR, `seed_std`, `t_ci_low`, `t_ci_high`, `rule_id_rate_k4`, `L1_commit_k4`, `w_y`, `w_r`, `w_noise1`, `w_noise2`, `noise_weight_mass`, `outer_grad_snr`, `mean_val_td_delta`, `val_td_return_corr`, `source`)
   - `r3_bilevel_contrasts.csv` (paired 10k hierarchical bootstrap + Student-t 95% CI + `seeds_positive/negative/tied` + 4-way verdict for `bilevel_global_m1/m2` vs `drqn_aux_discovery`, `drqn_aux_uniform`, `drqn_aux_yr`, `bilevel_samebatch_m1`, and `bilevel_global_m2` vs `bilevel_global_m1`)
   - `exp6b_bilevel_methods.csv` (per-family `trust_ladder`, `bait_switch`, `stag_escalation` + `avg_3fam` macro average over the 3 families at `eval_horizons=[48, 64]`; Mean, Median, IQR, `seed_std`, `t_ci_low`, `t_ci_high`, `early_auc_1_8`, `rep_early_1_8`, `rep_late_25_48`, `opp_return`, `noise_weight_mass`, `gate_js_mean`, `outer_grad_snr`, `mean_val_td_delta`, `val_td_return_corr`, `source`)
   - `exp6b_bilevel_gates.csv` (per-arm × per-family mean weights across all 6 heads + `noise_weight_mass` + `gate_js_mean`)
   - `exp6b_bilevel_contrasts.csv` (paired contrasts on each family AND `avg_3fam` at `T=48` and `T=64`: `bilevel_global_m1`, `bilevel_global_m2`, `bilevel_dyn_m1` vs `global_gate`, `dyn_gate`, `uniform`, `aux_yr`, `bilevel_dyn_m1_samebatch`, plus `bilevel_global_m2 − bilevel_global_m1`!)
6. **Tests (`tests/test_u3_bilevel_aux.py`):**
   - Keep all 4 existing finite-difference / HVP / split tests untouched and passing!
   - Add `test_tiny_end_to_end_smoke_and_atomic_resume`: runs full `run_study()` on a tiny temp config (2 seeds, tiny iters/episodes, missing import dirs so fallback trains cleanly), checks all 5 CSVs + `manifest.json` + `summary.json` + required columns (`t_ci_low`, `t_ci_high`, `gate_js_mean`, `outer_grad_snr`, `noise_weight_mass`, `verdict`), re-runs to assert SHA-256 atomic resume skips retraining, AND verifies zero `theta`/family leakage and that `model.gate` parameters never receive inner-Adam updates during `bilevel_dyn_m1`.

## Allowed Write Paths
- `src/mamrl/study_u3_bilevel_aux.py`
- `configs/u3_bilevel_aux.json`
- `tests/test_u3_bilevel_aux.py`
- `handoff/reports/TASK-020_complete_u3_bilevel_runner.md`

## Validation & Deliverable
- Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_u3_bilevel_aux.py -v` and confirm ALL tests PASS.
- Do **NOT** launch the full 5-seed production study; report a timed single-iter benchmark estimate in `handoff/reports/TASK-020_complete_u3_bilevel_runner.md` (<= 120 lines).
