# TASK-013: Implement Mathematically Structured Ordinal Commitment Games (F1/F2/F3) + Exact Rational AutomatonBayesDP Oracle

- **Task ID:** `TASK-013`
- **Assigned Role:** `experiment_worker` (`.codex/agents/experiment_worker.toml`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Implement **Step 2A** from the adopted `TASK-011` blueprint (`handoff/reports/TASK-011_math_games_and_oracle_blueprint.md`): the 3 mathematically grounded ordinal commitment repeated-game families over a shared compact action space `A = {0, 1, 2, 3}` (NO `PROBE` button, NO 1-to-1 action-per-attribute enumeration) paired with a reusable **exact rational-arithmetic `AutomatonBayesDP` Gate-0 Oracle**.

Specific requirements:
1. **`src/mamrl/envs/ordinal_games.py`:**
   - Implement exact rational & fast vectorized NumPy environments over shared `A = {0, 1, 2, 3}` (`y ∈ {0..3}`), delayed-response simultaneous move timing (`y_t = out_θ(s_t)` simultaneous with `x_t`, reward `r(x_t, y_t)`, then `s_{t+1} = δ_θ(s_t, x_t)`):
     - **F1 (`trust_ladder`):** `θ = (τ, L)` with `τ ∈ {1, 2, 3, ∞}` and `L ∈ {1, 2}` (8 types uniform); `n' = min(L, n+1)*1[x >= τ]`, `y = 1[τ < ∞ and n >= L]`; `r_F = 0.2*1[x==0] - 0.5*x*1[x>0] + 2.0*y`, `r_O = 1.5*x_{t-1} - 1.2*y` (use `x_{t-1}=0` at `t=0`).
     - **F2 (`grim_public_goods`):** 6 types (`match`, `gen`, `grim1`, `grim2`, `free`, `sucker`) uniform, all opening with `y_1 = 1` (zero passive turn-1 leakage); `r_F = -0.2*x + 0.8*y`, `r_O = -0.2*y + 0.8*x`.
     - **F3 (`stag_escalation`):** `θ = (C, m)` with `C ∈ {0, 1, 2, 3}`, `m ∈ {1, 2, 3}` (12 types uniform); state `(ℓ, k)`, `y = ℓ`, leading `x == ℓ+1 <= C` increments `k` and promotes `ℓ -> ℓ+1` when `k == m`, `x < ℓ` demotes `ℓ -> x` and resets `k=0`, else resets `k=0`; `r_F = u_x` if `x <= y` else `-0.4*x` with `u = (0.2, 0.8, 1.6, 2.6)` and symmetric partner utility `r_O = u_y` if `y <= x` else `-0.4*y`.
   - Support optional `VectorizedOrdinalGameEnv(family, batch_size, horizon=48, seed=0)` with clean `reset(type_ids=...)`, `step(focal_actions, opp_actions=None)` (supporting future `U2` online learning opponents!), and `snapshot_partner_state()` / `restore_partner_state()` for exact Continuous vs Restored evaluation.
2. **`src/mamrl/eval/automaton_dp.py`:**
   - Implement generic **exact rational (`fractions.Fraction`)** `AutomatonBayesDP` over consistent `(type_id, internal_state)` sets.
   - Compute for any family & horizon `T ∈ {4, 8, 16, 48}`:
     - `bayes_optimal`, `greedy_myopic`, `best_blind_open_loop`, `clairvoyant`, `voi = bayes_optimal - best_blind_open_loop`, `types_with_positive_voi`, `optimal_opening`, `greedy_opening`, `must_change_opening`, `opening_margin`, `belief_node_count`.
     - **Exact Shaping vs Information Decomposition** at `K ∈ {4, 8}`: `V_cont - V_restored(K)` (where `V_restored(K)` knows partner state resets to `s_0` at turn `K` while focal keeps its Bayesian posterior!).
   - Provide CLI/function to write verified exact rational Gate-0 report to `results/gate0_ordinal_games.json`.
3. **`tests/test_ordinal_games.py`:**
   - Assert exact rational DP matches vectorized simulator rollouts to `1e-9` across ALL types for F1, F2, and F3 at `T=48`!
   - Assert F1 horizon-dependent opening progression (`T=4→0`, `T=8→2`, `T=16→3`, `T=48→1`), F2 opening `2` vs greedy `0`, F3 opening `1` vs greedy `0`, and `VoI > 0` across all 3 families.
   - Assert exact Shaping-vs-Info decomposition (`F3` shaping > `F1` shaping > 0 at `K=8`).
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_ordinal_games.py -v` and generate `results/gate0_ordinal_games.json`.

## Required Reading
- `AGENTS.md`, `CLAUDE.md`, `PROGRESS.md`, `docs/SPEC.md` (§8)
- `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md`
- `src/mamrl/envs/stage_lock.py` (for style & rational DP conventions)

## Allowed Write Paths
- `src/mamrl/envs/ordinal_games.py`
- `src/mamrl/eval/automaton_dp.py`
- `tests/test_ordinal_games.py`
- `results/gate0_ordinal_games.json`
- `handoff/reports/TASK-013_ordinal_games_gate0.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, existing `src/mamrl/study_*.py`, other `results/`).

## Verification & Expected Report Output
1. Verify all unit tests in `tests/test_ordinal_games.py` pass and `results/gate0_ordinal_games.json` is generated via exact rational arithmetic.
2. Write a concise summary report (`<= 80` lines) with the exact rational Gate-0 table (F1, F2, F3 across `T=4, 8, 16, 48` + Shaping vs Info at `K=4, 8`) to `handoff/reports/TASK-013_ordinal_games_gate0.md`.
3. Do NOT run `git commit`.
