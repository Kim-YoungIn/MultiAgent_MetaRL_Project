# TASK-010: Upgrade Exp 4B with 7 Stage-Lock Behavioral Decomposition Metrics & Seed t-CIs

- **Task ID:** `TASK-010`
- **Assigned Role:** `claude_architect` (`CLAUDE.md`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Upgrade `src/mamrl/study_exp4b_compact.py` and `tests/test_stage_lock.py` so the upcoming bug-fixed Exp 4B re-seal (`P2`) captures full cyclic Exploration–Exploitation behavioral decomposition (External Review `§16` + Claude `TASK-008` §3B) and seed-level t-interval sensitivity alongside bootstrap CIs. Do NOT launch the full 60-fit training run (Lead will run the parallel 10-worker training after verifying scope).

Specific requirements:
1. **Add 7 Stage-Level Behavioral Metrics in `study_exp4b_compact.py`** (computed identically inside a shared helper called by BOTH `_eval_stage_lock_model` and `_eval_stage_lock_baseline`):
   - `p_before_exploit_rate`: fraction of reached stages where the policy played `P` (probing) before attempting any exploit arm `A0..A3` in that stage (proves genuine probing vs brute-force arm-repeat trial!).
   - `repeat_trial_discovery_rate`: fraction of unlocked stages discovered via arm-repeat without prior `P` in that stage.
   - `time_to_first_probe`: mean turns from entering a stage until first `P` (averaged over probed stages; `-1` if never probed).
   - `time_to_id`: mean turns from entering a stage until the exact neutral posterior belief over `k_stage in {0..3}` collapses to a singleton (exact tracking of `mask` from public `(q, y)`!).
   - `time_to_unlock`: mean turns from entering a stage until first positive hit (`rf > 0.25`) in that stage.
   - `post_unlock_dwell`: mean extra turns spent in Stage 0 or Stage 1 *after* unlocking before playing `P` to cross the barrier (measures hesitation/switching cost!).
   - `wrong_exploit_rate`: fraction of all turns playing an exploit arm `A0..A3` that results in a miss (`rf < 0`, excluding intentional 1st-entry confirmation after key is already identified, OR report both total miss rate and post-ID wrong-exploit rate!).
   - `re_explore_latency`: after an unintended miss (when belief is not yet singleton), mean turns until next `P` (or `-1` if none).
   - Also log `rep_explore` (action repeat rate while current stage belief is non-singleton) and `rep_exploit` (action repeat rate once singleton).
2. **Add Seed-Level 95% t-Confidence Interval** (`seed_t_ci95_lo`, `seed_t_ci95_hi`) in `_verdict_with_floor_guard` (using exact Student-t critical value for `df = n_seeds - 1`, fallback normal if `n_seeds > 30`) so every contrast CSV reports bootstrap CI + seed t-CI + `seeds_positive/negative`!
3. **Add Unit Tests in `tests/test_stage_lock.py`:**
   - Verify the shared behavioral metrics helper on `bayes_optimal` (`p_before_exploit_rate == 1.0`, `repeat_trial_discovery_rate == 0.0`, `post_unlock_dwell == 0.0`, `time_to_id` exact, `reach_stage2_unlock == 1.0`) and on `arm_ucb` / `greedy`.
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_stage_lock.py -v`.

## Required Reading
- `AGENTS.md`, `CLAUDE.md`, `PROGRESS.md`, `handoff/BOARD.md`
- `src/mamrl/envs/stage_lock.py`, `src/mamrl/study_exp4b_compact.py`, `tests/test_stage_lock.py`

## Allowed Write Paths
- `src/mamrl/study_exp4b_compact.py`
- `tests/test_stage_lock.py`
- `handoff/reports/TASK-010_exp4b_behavioral_metrics.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, `src/mamrl/study_diagnostics_v3.py`, `results/`).

## Verification & Expected Report Output
1. Run `tests/test_stage_lock.py` and confirm all tests pass.
2. Write a concise report (`<= 80` lines) summarizing the added metrics, exact definitions, and unit test verification to `handoff/reports/TASK-010_exp4b_behavioral_metrics.md`.
3. Do NOT run full 60-fit training or `git commit`.
