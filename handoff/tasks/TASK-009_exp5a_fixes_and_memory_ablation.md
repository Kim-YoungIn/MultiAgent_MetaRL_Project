# TASK-009: Exp 5A Precision Fixes (Diag 1B/1D) + Same-Checkpoint Memory Intervention (Diag 1E)

- **Task ID:** `TASK-009`
- **Assigned Role:** `experiment_worker` (`.codex/agents/experiment_worker.toml`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Resolve two exact config mismatches caught by external independent review (`handoff/reviews/external_MAMRL_2026-11-27_28.md` §9.2 & §14.3) and add the zero-retrain same-checkpoint causal memory ablation (`§10.2`, `§11 #1–2`) in `src/mamrl/study_diagnostics_v3.py`, then re-run `study_diagnostics_v3.py` to refresh `results/exp5a_gate0_and_surprise/`.

Specific requirements:
1. **Fix Diag 1D (`run_diag_1d`) Exact Warmup Budget + Confirmation Rate:**
   - Match `configs/exp4_multibarrier.json` EXACTLY: `n_warmup_eps = 70 * 48 = 3,360` episodes (`215,040` transitions, NOT `90 * 48 = 4,320`).
   - Add `tier3_confirm_rate_late` (fraction of turns `t >= 8` where `tier == 3` AND `rf > 0.25`, distinguishing successful Tier-3 confirmations from failed Tier-3 attempts).
   - Add seed-level 95% t-interval (`seed_t_ci95_lo`, `seed_t_ci95_hi`) to `summary` (using exact Student-t critical value `t_{0.975, df=n-1}`, e.g. `2.776445` for `n=5`).
   - Clarify in docstrings/JSON that Diag 1D uses freshly generated equal-budget warmup-distribution episodes (`215,040` transitions), not the archived DRQN replay buffer.
2. **Fix Diag 1B (`run_diag_1b`) Exact Exp 2A `Expected SARSA` Config:**
   - Add exact Exp 2A `Expected SARSA` parameters (`alpha=0.25, gamma=0.75, temperature=0.45, warmup_steps=40, warmup_temperature=0.80`) as condition `ood_sarsa_exp2a_d0` (keep `ood_sarsa_qhp_d0` with `alpha=0.35, gamma=0.50, warmup_steps=80` so hyperparameter sensitivity is documented cleanly!).
   - Add `seed_t_ci95_lo` and `seed_t_ci95_hi` columns to `diag1b_surprise_contrasts.csv`.
3. **Add Diag 1E (`run_diag_1e` — Same-Checkpoint Causal Memory & Channel Ablation):**
   - Load the 5 sealed Exp 1 `R3_drqn_aux_yr` checkpoints (`runs/core_v3_sealed/fits/R3_drqn_aux_yr_seed{1001..1005}/checkpoint.pt`) — ZERO retraining!
   - Evaluate 5 eval-only interventions on `R3` (`n_eval=512`, `horizon=24`, paired seeds):
     - `full`: intact policy
     - `eval_mask_k4`: mask `y` and `r` for `step_t <= 4` at eval time ONLY (separates eval info from train aux loss!)
     - `eval_reset_mem`: reset GRU hidden state `h = 0` at every turn `t` (proves online memory causality!)
     - `eval_mask_y_only`: zero out opponent action `y` at all turns, keep reward `r`
     - `eval_mask_r_only`: zero out reward `r` at all turns, keep opponent action `y`
   - Export `tables/diag1e_memory_ablation.csv` (Mean, seed_std, Median, IQR, `rep_explore`, `rep_exploit`, `open_probe_rate`) and `tables/diag1e_memory_contrasts.csv` (each ablation minus `full`, with hierarchical paired bootstrap CI, seed t-CI, win/tie/loss, `seeds_positive`, verdict).
4. **Run & Verify:**
   - Execute `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m mamrl.study_diagnostics_v3 --config configs/exp5a_diagnostics.json`.
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_stage_lock.py -v`.

## Required Reading
- `AGENTS.md`, `PROGRESS.md`, `handoff/BOARD.md`
- `src/mamrl/study_diagnostics_v3.py`, `configs/exp5a_diagnostics.json`, `configs/exp4_multibarrier.json`, `src/mamrl/agents/opponents_v3.py`

## Allowed Write Paths
- `src/mamrl/study_diagnostics_v3.py`
- `results/exp5a_gate0_and_surprise/`
- `handoff/reports/TASK-009_exp5a_fixes_and_memory_ablation.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, `src/mamrl/study_exp4b_compact.py`, `tests/`, other sealed `results/`).

## Verification & Expected Report Output
1. Write a concise summary report (`<= 100` lines) with exact new Diag 1B/1D/1E numbers and test pass output to `handoff/reports/TASK-009_exp5a_fixes_and_memory_ablation.md`.
2. Do NOT run `git commit`.
