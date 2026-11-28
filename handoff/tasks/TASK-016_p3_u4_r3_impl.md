# TASK-016: P3 (`rl2_ppo` 691k Budget Match) + U4 (Noise-Matched Training) + R3 `N=10` Headline Seeds

- **Task ID:** `TASK-016`
- **Assigned Role:** `experiment_worker`
- **Lead Agent:** `Antigravity-Gemini`
- **Status:** `IN_PROGRESS`

## Allowed Write Paths
- `src/mamrl/study_p3_u4_r3.py`
- `configs/p3_u4_r3.json`
- `tests/test_p3_u4_r3.py`
- `handoff/reports/TASK-016_p3_u4_r3_impl.md`

## Protected Paths (DO NOT MODIFY)
- `AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, all existing files in `src/mamrl/`, `configs/`, `results/`.

## Objective
Build a clean, self-contained, parallel, resumable study runner `src/mamrl/study_p3_u4_r3.py` + `configs/p3_u4_r3.json` + unit tests `tests/test_p3_u4_r3.py` covering two remaining pre-freeze roadmap tracks + `N=10` headline seed check on `R3`:

### Track 1 — `P3` (`rl2_ppo` Budget Match at `691,200` Transitions + `N=10` Headline Seeds on `R3`)
1. Exact budget parity with Exp 1 DRQN (`450 iters * 64 batch_episodes * 24 horizon = 691,200` transitions):
   - Train `rl2_ppo_691k` on `R3` using `mamrl.agents.ppo_rl2.train_ppo_rl2` with `total_transitions=691200` (`batch_episodes=128`, `horizon=24`, exact PPO hyperparams from `configs/core_v3_sealed.json`: `hidden_dim=64`, `ppo_epochs=4`, `minibatches=4`, `gamma=1.0`, `gae_lambda=0.95`, `clip_eps=0.2`, `lr=0.002`, `entropy_coef=0.10`, `entropy_coef_end=0.005`, `value_coef=0.5`, `max_grad_norm=1.0`).
   - Run across `seeds = [1001..1010]` (10 independent seeds).
2. `N=10` Headline Seeds on `R3`:
   - For `drqn_aux_yr`, `drqn_vanilla`, `drqn_aux_yr_masked`, `drqn_prior_only`: load existing checkpoints for `1001..1005` from `runs/core_v3_sealed/fits/R3_<method>_seed<S>/checkpoint.pt` if present (else train with exact `core_v3_sealed.json` DRQN hyperparams), and train `drqn_aux_yr` & `drqn_vanilla` (and `drqn_prior_only` / `drqn_aux_yr_masked`) for extra seeds `1006..1010` so all headline contrasts on `R3` have BOTH `N=5` (`1001..1005`) AND `N=10` (`1001..1010`) paired evaluations (`n_eval_episodes=512`, `eval_seed_base=90000`, `eval_deterministic=False` matching `core_v3_sealed.json`).
   - Also evaluate deterministic/online baselines (`arm_ucb`, `greedy`, `bayes_optimal`) on identical paired episodes.
   - Log per-fit `train_curve.csv` (meta-training timescale) AND per-turn average reward curve in `summary.json` (in-episode adaptation timescale), plus `rep_explore`, `rep_exploit`, `opp_return`, `early_auc`, and Layer-1 `K=4` restored audit (`restored_commitment_value`, `restored_adaptive_value`, `rule_id_rate`) via `mamrl.eval.audit_v3.compute_episode_audit`!
   - Report BOTH 10,000-resample hierarchical paired bootstrap 95% CI AND exact small-sample Student-t 95% seed CI (`df = N - 1`, using exact critical values for `df=4` -> `2.776445` and `df=9` -> `2.262157`, or `scipy.stats.t.ppf` with fallback lookup table) + `seeds_positive`, `seeds_negative`, `seeds_tied` + Win/Tie/Loss rates!

### Track 2 — `U4` (Noise-Matched Training on `R3`: $d_{\text{train}} \in \{0.0, 0.3\} \to d_{\text{eval}} \in \{0.0, 0.3, 0.6\}$)
1. Train 3 noise-matched DRQN variants (`5 seeds: 1001..1005`, exact Exp 1 DRQN hyperparams `450 iters / 100 warmup / batch 64 / aux_y=2.0, aux_r=1.0`):
   - `noise_mt_drqn_aux_yr`
   - `noise_mt_drqn_vanilla`
   - `noise_mt_drqn_aux_yr_masked` (`mask_k=4`)
   where each training episode draws observation corruption $d \sim \text{Uniform}(\{0.0, 0.3\})$ using the EXACT discrete symmetric corruption channel on `y_obs` from `src/mamrl/study_reliability_sweep.py` (`P_d(y_obs=y_true)=1-d`, uniform over other 3 symbols with prob `d/3`, while true payoff `r_F(q, a, y_true)` is unchanged).
   - IMPORTANT: During auxiliary prediction training (`aux_y`), predict the observed `y_obs` (strictly unprivileged — NEVER leak `y_true`!).
2. Evaluate across $d_{\text{eval}} \in \{0.0, 0.3, 0.6\}$ on identical paired episodes (`n_eval_episodes=512`, `eval_seed_base=98000`, matching `configs/exp3a_reliability_sweep.json`):
   - Compare `noise_mt_drqn_aux_yr`, `noise_mt_drqn_vanilla`, `noise_mt_drqn_aux_yr_masked` against clean-trained `exp1_drqn_aux_yr`, `exp1_drqn_vanilla`, `drqn_prior_only`, `arm_ucb`, and privileged reference `shifted_bayes_ref` (clearly marked `role="privileged_diagnostic"`).
3. Same-checkpoint causal channel ablation (`u4_channel_ablation.csv`):
   - Evaluate `noise_mt_drqn_aux_yr` vs `exp1_drqn_aux_yr` at `d=0.0` and `d=0.6` under `full`, `eval_reset_mem`, `eval_mask_y_only`, and `eval_mask_r_only` — directly testing whether noise-matched training induces `r_t` cross-checking!

## Required Outputs & Engineering Standards
- Resumable fits under `runs/p3_u4_r3/fits/` with `checkpoint.pt`, `receipt.json`, `train_curve.csv`.
- `ProcessPoolExecutor` parallelism controlled by `--workers` / config `workers` (default `6`).
- Mirror compact outputs (`manifest.json`, `summary.json`, and CSVs under `tables/`) into `results_dir` (`results/p3_u4_r3`) ONLY when `results_dir` is non-empty!
- CSV tables required:
  1. `tables/p3_r3_n5_n10_methods.csv`
  2. `tables/p3_r3_n5_n10_contrasts.csv`
  3. `tables/u4_noise_matched_methods.csv`
  4. `tables/u4_noise_matched_contrasts.csv`
  5. `tables/u4_channel_ablation.csv`
- CLI: `PYTHONPATH=src .venv/bin/python -m mamrl.study_p3_u4_r3 --config configs/p3_u4_r3.json --workers 6`
- Unit tests (`tests/test_p3_u4_r3.py`): verify (1) exact corruption channel symmetry & non-leakage (`y_obs` only in aux loss), (2) Student-t 95% CI calculation for `N=5` and `N=10`, (3) end-to-end tiny smoke run (`n_iters=4`, `total_transitions=1024`, `n_eval_episodes=16`, `seeds=[1001, 1002]`, `workers=1`, `results_dir=""`, using `tmp_path`) produces all 5 CSVs with valid non-NaN metrics.
- Run ONLY your unit tests (`tests/test_p3_u4_r3.py`) with `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_p3_u4_r3.py`. Do NOT launch the full 5/10-seed run (Lead will run it after review).
- Deliver concise report (`<= 100` lines) to `handoff/reports/TASK-016_p3_u4_r3_impl.md`.
