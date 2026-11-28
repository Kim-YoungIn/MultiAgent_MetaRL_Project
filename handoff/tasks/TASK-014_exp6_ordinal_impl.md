# TASK-014: Implement Step 2B Runner (Exp 6A Single-Family + U1 Dynamic Context Aux Gate + U2 Online-Learner Eval)

- **Task ID:** `TASK-014`
- **Assigned Role:** `experiment_worker` (`.codex/agents/experiment_worker.toml`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Implement the clean, modular Step 2B experimental runner `src/mamrl/study_exp6_ordinal.py` (+ `configs/exp6_ordinal.json` + `tests/test_exp6_ordinal.py`) building directly on `src/mamrl/envs/ordinal_games.py` and `src/mamrl/eval/automaton_dp.py` (from `TASK-013`) and the adopted `TASK-011` blueprint. Do NOT run full multi-seed training inside this task (Lead will execute the parallel runs after verifying scope and unit tests).

Specific requirements:
1. **Shared Public Observation Encoder & Full-History Recurrent Double-DQN:**
   - Strictly unprivileged public obs over `A = {0,1,2,3}`, `y ∈ {0..3}`, scalar `prev_self_reward / 3.0`, `is_start`, `step_t / horizon`, `is_restored`.
   - Strict `step_t > mask_k` (`mask_k=8` for `T=48`) masking boundary for `masked` and zero-feedback for `prior_only`.
   - MUST use full-history target unrolls (`q_all.detach()[:, 1:, :]` + `tnet(tx)[:, 1:, :]`) preserving turn-0 hidden state!
2. **Track 1 — Exp 6A (Single-Family Ordinal Games `F1` Trust Ladder & `F3` Stag-Hunt Escalation, `T=48`, 5 seeds):**
   - Methods: `drqn_vanilla`, `drqn_aux_yr`, `drqn_aux_yr_masked`, `drqn_prior_only`, plus baselines `arm_ucb`, `greedy`, `random`, and privileged `bayes_optimal` (`AutomatonBayesDP`).
   - Evaluation: Continuous AND Restored (`K=8`, resetting partner automaton state while focal keeps GRU hidden state, setting `is_restored=1`), plus same-checkpoint `eval_reset_mem` causal check, reporting `mean_return`, `seed_std`, `median`, `iqr`, `opp_return`, `early_auc_1_8`, `rep_early_1_8`, `rep_late_25_48`, `bayes_norm_rho`, 10k hierarchical bootstrap CI, **seed 95% Student-t CI**, and `k/N` seed sign counts.
3. **Track 2 — Exp 6B (`U1` Multi-Family `F1+F2+F3` × Global vs Activation-Space Context-Conditioned Dynamic Aux Gate + Richer Public Candidates `U3`):**
   - 6 strictly public candidate heads from `(h_t, a_t)` (NO privileged partner reward):
     1. `pred_opp_action` (next `y`, CE)
     2. `pred_self_reward` (`r_t`, MSE)
     3. `pred_2step_return` (`r_t + r_{t+1}`, MSE)
     4. `pred_partner_shift` (`1[y_{t+1} != y_t]`, BCE)
     5. `distractor_bern` (i.i.d. Bernoulli(0.5), BCE)
     6. `distractor_shuf_y` (batch-shuffled `y`, CE)
   - Arms: `vanilla`, `aux_yr`, `uniform`, `global_gate` (global cosine gradient-alignment simplex weights), `dyn_gate` (`w_{i,t} = softmax_i(g_psi(sg[h_t]))` trained to regress onto activation-space alignment targets `w*_{i,t} ∝ relu(cos(∇_{h_t} ℓ^i_t, ∇_{h_t} ℓ^TD_t))` + uniform floor `1e-4`), `masked`, `prior_only`.
   - Log pre-registered `U1` mediators: cross-family gradient conflict rate under `uniform`, per-family mean gate vectors on `F1 / F2 / F3`, pairwise Jensen–Shannon divergence `gate_js_mean` across families, total distractor weight (`distractor_bern + distractor_shuf_y`), and Bayes-normalized return $\rho$ across `F1, F2, F3` (with `T=48` and held-out `T=64` eval!).
4. **Track 3 — Exp 6C (`U2` Online Learning Partners on `F1` & `F3` — Gate-0b Support-Collapse Check + Eval-Only Transfer):**
   - Implement vectorized tabular Q-learner & Arm-UCB online partners on `F1` and `F3` (hidden `α ∈ {0.1, 0.3, 0.5}`).
   - Compute `U2 Gate-0b`: support-collapse turn $t_\emptyset$ where the fixed-automaton Bayes-DP consistent set empties, plus eval-only comparison of fixed-DP (`ε`-smoothed fallback) vs Exp 6A DRQN checkpoints (Continuous vs Restored + Counterpart Return).
5. **CLI & Multiprocessing (`--track all|6a|6b|6c --workers N`):**
   - Support running tracks independently or together with `ProcessPoolExecutor`, exporting compact CSVs under `results_dir/tables/` and `summary.json` without overwriting nonempty `output_dir` unless `--resume` is set.
6. **Unit Tests (`tests/test_exp6_ordinal.py`):**
   - Test full-history Double-DQN target alignment (preserving turn-0 hidden state).
   - Test strict `step_t > mask_k` masking boundary.
   - Test activation-space dynamic gate gradients & finite simplex weights + JS divergence computation.
   - Test `U2` online-learner support collapse (`t_empty`) and tiny 1-seed, 2-iter end-to-end smoke test for tracks `6a`, `6b`, `6c` into a temporary directory.
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp6_ordinal.py -v`.

## Required Reading
- `AGENTS.md`, `PROGRESS.md`, `handoff/BOARD.md`
- `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md`
- `src/mamrl/envs/ordinal_games.py`, `src/mamrl/eval/automaton_dp.py`, `src/mamrl/study_exp4b_compact.py`

## Allowed Write Paths
- `src/mamrl/study_exp6_ordinal.py`
- `configs/exp6_ordinal.json`
- `tests/test_exp6_ordinal.py`
- `handoff/reports/TASK-014_exp6_ordinal_impl.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, existing `src/mamrl/envs/`, existing `results/`).

## Verification & Expected Report Output
1. Confirm `tests/test_exp6_ordinal.py` passes completely.
2. Write a concise summary report (`<= 80` lines) documenting the implemented tracks (`6A`, `6B/U1`, `6C/U2`), CLI usage, and unit test output to `handoff/reports/TASK-014_exp6_ordinal_impl.md`.
3. Do NOT run full multi-seed training or `git commit`.
