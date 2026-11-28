# TASK-015: Complete Exp 6A / 6B (U1) / 6C (U2) Runner, Config & End-to-End Tests

- **Task ID:** `TASK-015`
- **Assigned Role:** `experiment_worker` (`.codex/agents/experiment_worker.toml`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Build directly on top of the verified primitives already in `src/mamrl/study_exp6_ordinal.py` (from `TASK-014`) to complete the full, runnable Step 2B experimental suite (`6A`, `6B/U1`, `6C/U2`), `configs/exp6_ordinal.json`, and end-to-end smoke tests in `tests/test_exp6_ordinal.py`. Do NOT run full multi-seed training inside this task (Lead will execute the parallel runs after verifying tests).

Specific requirements (keep code clean, compact, and modular):
1. **Network (`OrdinalAuxDRQN`):**
   - GRU(`obs_dim=12`, `hidden_dim=64`) + `q_head(64->4)` + 6 strictly public candidate heads from `(h_t, a_t)` (1-hot `a_t` concatenated):
     - `pred_opp_action` (4-class CE on `y_t`), `pred_self_reward` (MSE on `r_t/3.0`), `pred_2step_return` (MSE on `(r_t + r_{t+1})/6.0`), `pred_partner_shift` (BCE on `1[y_{t+1} != y_t]`), `distractor_bern` (BCE on i.i.d. Bernoulli(0.5)), `distractor_shuf_y` (4-class CE on batch-shuffled `y_t`).
   - Integrates `DynamicGate(hidden_dim, n_heads=6)` and `activation_alignment_targets()` already in `study_exp6_ordinal.py`!
   - Uses `recurrent_double_dqn_targets()` (full-history `B x (T+1) x 4` unroll, terminal `dones[:, -1] = 1`) — ZERO turn-0 hidden-state bug!
2. **Track `6a` (Single-Family Ordinal Games `F1` & `F3`, `T=48`, 5 seeds):**
   - Trains `drqn_vanilla`, `drqn_aux_yr`, `drqn_aux_yr_masked` (`mask_k=8`, strict `turn > 8`), `drqn_prior_only` on each family (`F1`, `F3`), plus evaluates `arm_ucb`, `greedy`, `random`, and privileged `bayes_optimal` (`AutomatonBayesDP`).
   - Evaluates Continuous, Restored (`K=8`, `env.snapshot_partner_state()` / `restore_partner_state()`, `is_restored=True`), and same-checkpoint `eval_reset_mem` (resets GRU `h=0` every turn).
   - Exports `tables/exp6a_methods.csv` & `tables/exp6a_contrasts.csv` (Mean, seed_std, Median, IQR, `opp_return`, `early_auc_1_8`, `rep_early_1_8`, `rep_late_25_48`, `bayes_norm_rho`, 10k hierarchical bootstrap CI, Student-t 95% seed CI, `seeds_positive/negative`, verdict).
3. **Track `6b` (`U1` Multi-Family `F1+F2+F3` × Global vs Dynamic Context Gate):**
   - Balanced episode sampling across `F1`, `F2`, `F3` during training (`T=48`).
   - Arms: `vanilla`, `aux_yr`, `uniform`, `global_gate` (global cosine alignment), `dyn_gate` (`DynamicGate` trained via MSE/KL toward `activation_alignment_targets` per step!), `masked`, `prior_only`.
   - Logs pre-registered `U1` mediators: `cross_family_grad_conflict_rate` (under `uniform`), per-family mean 6-head gate weights on `F1`, `F2`, `F3`, mean pairwise `jensen_shannon` across families (`gate_js_mean`), `distractor_weight`, and Bayes-normalized return $\rho$ evaluated at BOTH `T=48` and held-out `T=64`!
   - Exports `tables/exp6b_u1_methods.csv`, `tables/exp6b_u1_gates.csv`, `tables/exp6b_u1_contrasts.csv`.
4. **Track `6c` (`U2` Online Learning Partners on `F1` & `F3` — Gate-0b + Eval-Only Transfer):**
   - Vectorized online Q-learner (`α ∈ {0.1, 0.3, 0.5}`) & Arm-UCB partners on `F1` (choosing `y ∈ {0,1}`) and `F3` (choosing `y ∈ {0,1,2,3}`).
   - `U2 Gate-0b`: runs fixed `AutomatonBayesDP` (`ε`-fallback after `t_empty`) against online learners, reporting `P(t_empty <= 16)` and mean `t_empty`.
   - Eval-only transfer of `6a` checkpoints (`drqn_vanilla`, `drqn_aux_yr`, `drqn_prior_only`) vs `fixed_dp_fallback` vs `arm_ucb` (Continuous & Restored `K=8` + `opp_return`), exporting `tables/exp6c_u2_transfer.csv` & `tables/exp6c_u2_gate0b.csv`.
5. **CLI & Config (`configs/exp6_ordinal.json`):**
   - `--config`, `--track all|6a|6b|6c`, `--workers N`, `--resume` (refuses overwriting non-empty `output_dir` unless `--resume` is set).
   - Writes compact CSVs + `summary.json` to both `output_dir` and `results_dir` (if non-empty).
6. **Tests (`tests/test_exp6_ordinal.py`):**
   - Keep all 4 existing primitive tests AND add end-to-end 1-seed, 2-iter smoke tests for tracks `6a`, `6b`, `6c` writing to a `TemporaryDirectory` (`results_dir=""`, `workers=1`), verifying every CSV is created and non-empty.
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp6_ordinal.py -v`.

## Required Reading
- `AGENTS.md`, `PROGRESS.md`, `handoff/BOARD.md`
- `src/mamrl/study_exp6_ordinal.py`, `tests/test_exp6_ordinal.py`
- `src/mamrl/envs/ordinal_games.py`, `src/mamrl/eval/automaton_dp.py`

## Allowed Write Paths
- `src/mamrl/study_exp6_ordinal.py`
- `configs/exp6_ordinal.json`
- `tests/test_exp6_ordinal.py`
- `handoff/reports/TASK-015_complete_exp6_ordinal_runner.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, `src/mamrl/envs/`, `results/`).

## Verification & Expected Report Output
1. Confirm ALL tests in `tests/test_exp6_ordinal.py` pass (primitive + 6a/6b/6c E2E smoke).
2. Write a concise summary report (`<= 80` lines) to `handoff/reports/TASK-015_complete_exp6_ordinal_runner.md`.
3. Do NOT run full multi-seed training or `git commit`.
