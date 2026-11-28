# TASK-017: U2 Matched-Learner Training & Unseen Expected SARSA Transfer on Ordinal Games (`F1`, `F3`)

- **Task ID:** `TASK-017`
- **Assigned Role:** `experiment_worker`
- **Lead Agent:** `Antigravity-Gemini`
- **Status:** `IN_PROGRESS`

## Allowed Write Paths
- `src/mamrl/study_exp6c_matched.py`
- `configs/exp6c_matched.json`
- `tests/test_exp6c_matched.py`
- `handoff/reports/TASK-017_exp6c_u2_matched_impl.md`

## Protected Paths (DO NOT MODIFY)
- `AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, all existing files in `src/mamrl/`, `configs/`, `results/`.

## Objective
Build a clean, parallel, resumable study runner `src/mamrl/study_exp6c_matched.py` + `configs/exp6c_matched.json` + unit tests `tests/test_exp6c_matched.py` for the second half of **`U2`**:
> *When online learning partners are included directly in meta-training on zero-probe 4-action ordinal games (`F1 Trust Ladder` and `F3 Stag-Hunt Escalation`), can `mt_drqn_aux_yr` outperform BOTH `fixed_dp_fallback` (whose fixed-type support collapses in `1.8–7.8` turns) AND `arm_ucb` AND `mt_drqn_prior_only` — and how does it generalize to an **unseen** online learning algorithm (`Expected SARSA`)?*

## Experimental Specification
1. **Environments & Horizon:**
   - Reuse `mamrl.envs.ordinal_games` (`trust_ladder` = F1, `stag_escalation` = F3), `horizon = 48`, `mask_k = 8`, `seeds = [1001, 1002, 1003, 1004, 1005]`.
   - Reuse the exact online partner dynamics (`q_alpha0.1`, `q_alpha0.3`, `q_alpha0.5`, `arm_ucb`) and `fixed_dp_fallback` from `mamrl.study_exp6_ordinal` (import directly where clean; never duplicate conflicting logic).
   - Add one **held-out UNSEEN online partner** for evaluation only: `expected_sarsa` over the 4-action ordinal game with exact Exp 2A hyperparameters (`alpha=0.25`, `gamma=0.75`, `temp=0.45`, softmax policy over 4 actions, stateful on `(prev_focal_act, prev_partner_act)` or previous focal action consistent with the online Q partner in `study_exp6_ordinal.py` — inspect `study_exp6_ordinal.py`'s Q-partner state representation and match it cleanly!).
2. **Matched-Learner Training (`300 iters`, `batch_episodes=32`, `grad_steps_per_iter=4`, `lr=0.003`, `gamma=1.0`, `polyak_tau=0.05`, matching `configs/exp6_ordinal.json`):**
   - In every training episode, sample the online partner uniformly from `["q_alpha0.1", "q_alpha0.3", "q_alpha0.5", "arm_ucb"]` (NEVER include `expected_sarsa` in training!).
   - Train 4 unprivileged recurrent methods per family × 5 seeds (`4 * 2 * 5 = 40` fits):
     - `mt_drqn_vanilla`
     - `mt_drqn_aux_yr`
     - `mt_drqn_aux_yr_masked` (`mask_k = 8`)
     - `mt_drqn_prior_only`
   - Log per-fit `train_curve.csv` (meta-training sample efficiency timescale).
3. **Paired Evaluation (`n_eval_episodes = 512`, `eval_seed_base = 99500`):**
   - Evaluate every method under BOTH `continuous` AND `restored` (opponent learner state reset after turn `K=8` with visible reset indicator, matching `study_exp6_ordinal.py`) AND same-checkpoint `eval_reset_mem` (continuous deployment with GRU hidden state reset every turn, for `mt_drqn_aux_yr` and `mt_drqn_vanilla`).
   - Evaluate against:
     - All 4 in-distribution online partners (`q_alpha0.1`, `q_alpha0.3`, `q_alpha0.5`, `arm_ucb`), plus pooled `in_dist_avg` summary across the 4 partners.
     - Held-out unseen online partner (`expected_sarsa`).
   - Include paired baselines on the EXACT same episodes:
     - `fixed_dp_fallback` (`role="misspecified_diagnostic"`)
     - `arm_ucb` (`role="unprivileged"`)
     - `greedy` (`role="unprivileged"`)
     - `zs_drqn_aux_yr` (loaded from `runs/exp6_ordinal/fits/exp6a_<family>_drqn_aux_yr_seed<S>/checkpoint.pt` if present, gracefully skipped if absent during isolated smoke tests!).
4. **Metrics & Statistical Protocol:**
   - Every methods table row reports: `family, partner, method, horizon, deployment, mean_return, total_return, seed_std, median, iqr, boot_ci_low, boot_ci_high, t_ci_low, t_ci_high, n_seeds, n_episodes_per_seed, opp_return, early_auc_1_8, rep_early_1_8, rep_late_25_48, role, win_rate_vs_arm_ucb, tie_rate_vs_arm_ucb`.
   - Every contrasts table row reports: 10k hierarchical paired bootstrap CI + Student-t 95% seed CI (`df = N - 1`), `diff_mean, diff_median, seed_diff_sd, win_rate, tie_rate, loss_rate, verdict` (`delta_return = 0.3`), `seeds_positive, seeds_negative, seeds_tied`.
   - Required paired contrasts per `(family, partner, deployment)`:
     - Each method minus `arm_ucb`
     - `mt_drqn_aux_yr` minus `fixed_dp_fallback`
     - `mt_drqn_aux_yr` minus `mt_drqn_vanilla`
     - `mt_drqn_aux_yr` minus `mt_drqn_aux_yr_masked`
     - `mt_drqn_aux_yr` minus `mt_drqn_prior_only`
     - `mt_drqn_aux_yr` minus `zs_drqn_aux_yr` (when `zs_drqn_aux_yr` is loaded)
     - `continuous_vs_restored` and `continuous_vs_eval_reset_mem` for `mt_drqn_aux_yr` & `mt_drqn_vanilla`.

## Required Outputs & Engineering Standards
- Resumable fits under `runs/exp6c_matched/fits/` with `checkpoint.pt`, `receipt.json`, `train_curve.csv`.
- `ProcessPoolExecutor` parallelism controlled by `--workers` / config `workers` (default `6`).
- Mirror compact outputs (`manifest.json`, `summary.json`, `tables/*.csv`) into `results_dir` (`results/exp6c_matched`) ONLY when `results_dir` is non-empty!
- Required CSV tables under `tables/`:
  1. `u2_matched_methods.csv`
  2. `u2_matched_contrasts.csv`
  3. `u2_unseen_sarsa_methods.csv`
  4. `u2_unseen_sarsa_contrasts.csv`
- CLI: `PYTHONPATH=src .venv/bin/python -m mamrl.study_exp6c_matched --config configs/exp6c_matched.json --workers 6`
- Unit tests (`tests/test_exp6c_matched.py`): verify (1) `expected_sarsa` partner updates deterministically under seeded RNG and never appears in training partner list, (2) `restored` resets partner learner state at `K=8`, (3) tiny smoke run (`n_iters=3`, `batch_episodes=8`, `n_eval_episodes=16`, `seeds=[1001, 1002]`, `workers=1`, `results_dir=""`, using `tmp_path`) writes all 4 CSVs with valid finite stats.
- Run ONLY `tests/test_exp6c_matched.py` with `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp6c_matched.py`. Do NOT run the full 40-fit study (Lead will run it).
- Deliver concise report (`<= 100` lines) to `handoff/reports/TASK-017_exp6c_u2_matched_impl.md`.
