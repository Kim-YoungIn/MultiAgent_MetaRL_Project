# TASK-025: External Review Reinforcements (Layer 2 Prefix-Swap, F1/F3 Trajectories, Unified VoI $\eta$, Same-Replay Exp 4)

- **Assigned Agent:** Codex CLI (`experiment_worker`)
- **Assigned Role:** `experiment_worker`
- **Status:** `QUEUED`
- **Lead:** `Antigravity-Gemini`
- **Reference Context:** Read `AGENTS.md`, `handoff/BOARD.md`, `src/mamrl/study_forced_bridge.py`, `src/mamrl/study_forensic_audit.py`, `src/mamrl/study_exp6_ordinal.py`, `src/mamrl/study_exp6c_matched.py`, `src/mamrl/study_exp4_multibarrier.py`, and `src/mamrl/study_diagnostics_v3.py`.

## Objective

Implement and unit-test `src/mamrl/study_review_reinforcements.py` (with `configs/review_reinforcements.json` and `tests/test_review_reinforcements.py`) to close ALL remaining external-review recommendations (`external_MAMRL_2026-11-28_8266bae.md` §25.2, §29 #4/#6/#7, §30.3 and `MetaRL_Integrated_Research_Analysis.md` §9.1):

### Part A — Layer 2 Cross-Utilization / Prefix-Swap Audit (`external_MAMRL §25.2 & §29 #7`, `AGENTS.md §3`)
Strictly zero-retrain on receipt-verified sealed checkpoints (frozen weights verified before & after):
1. **Track 1 — `R3` ($N=10$ seeds `1001..1010`, $K=4$ prefix $\to$ $t=4..23$ continuation, `n_eval_episodes=512`):**
   - Collectors $A \in \{\text{oracle\_dp}, \text{drqn\_aux\_yr}, \text{drqn\_vanilla}, \text{drqn\_aux\_yr\_masked}, \text{rl2\_ppo\_691k}\}$
   - Exploiters $B \in \{\text{oracle\_dp}, \text{drqn\_aux\_yr}, \text{drqn\_vanilla}, \text{drqn\_aux\_yr\_masked}, \text{rl2\_ppo\_691k}\}$
   - Load checkpoints strictly from `runs/p3_u4_r3/fits/R3_{method}_seed{seed}/checkpoint.pt` (receipt-verified!).
   - **Exact Protocol (per §25.2):** Collector $A$ runs turns `0..3` on `VectorizedDelayedResponseEnv('R3', horizon=24)` with CRN seed, recording public history $\tau_4 = (a_t, y_t, r_t)_{t=0..3}$ and exact continuing env state. Exploiter $B$ starts from $h_0 = 0$ and **replays the public history $\tau_4$ through $B$'s own native observation encoder & GRU** (no cross-network hidden-state copying! For `drqn_aux_yr_masked`, respect its native `variant='rl2_masked', mask_k=4` during replay; for `oracle_dp`, perform exact Bayesian belief update over $\tau_4$!), then acts freely for turns `4..23` on the exact continuing env state!
   - Metrics for every $(A, B)$ cell: `post_k_return`, `post_k_median`, `post_k_match_rate`, `post_k_safe_rate`, `total_return`, `prefix_return`, `k4_rule_id_rate`, and **`oracle_continuation_gap = V_oracle(A->oracle_dp) - V_B(A->B)`** (exact per-episode paired utilization gap $G_{\text{util}} = V^*(h_K) - V^B(h_K)$ from `MetaRL_Integrated_Research_Analysis §9.1`!).
   - Also output `layer2_r3_decomposition.csv` with paired row-effect contrasts (collector quality holding exploiter $B$ fixed) and column-effect contrasts (exploiter quality holding collector $A$ fixed) + hierarchical bootstrap & seed Student-t 95% CIs!
2. **Track 2 — `Exp 6A` `F1 (trust_ladder)` & `F3 (stag_escalation)` ($N=5$ seeds `1001..1005`, $K=8$ prefix $\to$ $t=8..47$ continuation, `n_eval_episodes=512`):**
   - Collectors & Exploiters $\in \{\text{drqn\_aux\_yr}, \text{drqn\_vanilla}, \text{drqn\_aux\_yr\_masked}, \text{drqn\_prior\_only}\}$ loaded from `runs/exp6_ordinal/fits/6a_{family}_{method}_seed{seed}/checkpoint.pt` (receipt-verified!).
   - Exact protocol on `VectorizedOrdinalGameEnv`: Collector $A$ runs turns `0..7` (mutating the live automaton state!), Exploiter $B$ replays the exact public history $\tau_8$ from $h_0=0$ through $B$'s own native encoder & GRU, then acts freely on turns `8..47` on the EXACT live continuing automaton state!
   - Outputs `layer2_exp6_matrix.csv` and `layer2_exp6_decomposition.csv` (cleanly testing on `F3` whether `early_masked`'s edge is prefix-collection vs post-K exploitation!).

### Part B — `F1` & `F3` Per-Turn Adaptation Trajectories (`external_MAMRL §29 #4`)
Zero-retrain per-turn (`t = 0..47`) audit separating good Prior ($J_{\text{prior}}$) from within-episode fast adaptation ($\Delta J_{\text{adapt}}(t)$):
1. **Regime 1 — `Exp 6A` Fixed Opponent (`F1`, `F3`, $N=5$, `512` CRN episodes):**
   - Methods: `drqn_aux_yr`, `drqn_vanilla`, `drqn_aux_yr_masked`, `drqn_prior_only`, `drqn_aux_yr_mem_reset` (same checkpoint as `drqn_aux_yr` with hidden state zeroed every step), `arm_ucb`.
2. **Regime 2 — `Exp 6C` Unseen `Expected SARSA` (`F1`, `F3`, $N=5$, `512` CRN episodes):**
   - Methods: `mt_drqn_aux_yr`, `mt_drqn_vanilla`, `mt_drqn_aux_yr_masked`, `mt_drqn_prior_only`, `mt_drqn_aux_yr_mem_reset` (same checkpoint as `mt_drqn_aux_yr` with hidden state zeroed every step), `arm_ucb` (loaded from `runs/exp6c_matched/fits/`).
3. Outputs:
   - `exp6_turn_trajectories.csv`: per `(regime, family, method, turn)` — `mean_reward`, `cum_reward`, `mean_action_intensity`, `mean_opp_reward`, `delta_vs_prior_only`, `delta_vs_mem_reset`.
   - `exp6_prior_vs_adapt_summary.csv`: summary across Early (`0..7`), Mid (`8..23`), Late (`24..47`), Total (`0..47`), plus `prior_share = J_prior_only / J_full`, `adapt_lift_vs_prior = J_full - J_prior_only`, `memory_lift = J_full - J_mem_reset` (with seed Student-t CIs!).

### Part C — Unified Cross-Environment VoI Realization Table $\eta$ (`external_MAMRL §30.3`)
Pure aggregation from existing sealed JSON/CSV files under `results/` (zero hardcoding — read directly from sealed files!):
- Benchmarks: `R0`, `R1`, `R3 (N=10)`, `U4 (d=0.0, 0.3, 0.6)`, `Stage-Lock (P2)`, `Exp 4 (Multi-Barrier)`, `Exp 6A F1`, `Exp 6A F3`.
- For each benchmark & key methods (`best_neural`, `vanilla`, `aux_yr`, `early_masked`, `arm_ucb`, etc.): compute exact `J_blind_opt`, `J_bayes_opt` (or `PBVI_lb` clearly labeled in `oracle_type` for `U4 d>0`), `voi = J_bayes_opt - J_blind_opt`, `J_policy`, **`voi_realization_eta = (J_policy - J_blind_opt) / voi`** (NA if `voi == 0`, e.g., `R0` where `must_change_opening=False` — wait: check `R0` `feedback_value > 0` so `voi > 0`! Handle `voi <= 0` safely), and `oracle_ratio = J_policy / J_bayes_opt`.
- Output: `unified_voi_eta_table.csv`.

### Part D — Exact Same-Replay `Exp 4` Structural Planner vs DRQN Audit (`external_MAMRL §29 #6`)
Close the last caveat on `Exp 4`: feed the **LITERAL BIT-FOR-BIT IDENTICAL warm-up replay buffer** (`70 iters × 48 eps × 64 turns = 215,040` transitions per seed, `N=5` seeds `[1001..1005]`, matching `configs/exp4_multibarrier.json` `warmup_iters=70`) with a cryptographic **`buffer_sha256`** digest to BOTH:
1. **`StructuralPlanner`** (learns empirical response/reward tables strictly from the hashed warm-up buffer, evaluated on `512` CRN episodes), AND
2. **`MultiBarrierQNet` (`drqn_vanilla` and `drqn_aux_yr`)** trained strictly offline on the **EXACT SAME hashed warm-up buffer** (`70 * 6 = 420` minibatch gradient steps, `minibatch_episodes=96`, matching `configs/exp4_multibarrier.json`), plus reporting `tier3_success_events`, `all_8_tier3_covered`, `buffer_sha256`, and reference online `sealed_drqn_vanilla_mean` from `results/exp4_multibarrier_aux_discovery/tables/methods.csv`!
- Output: `exp4_same_replay_audit.csv`.

## Output Files (when executed in production later)
- `results/review_reinforcements/manifest.json`, `summary.json`, and 8 CSVs in `results/review_reinforcements/tables/`:
  - `layer2_r3_matrix.csv`, `layer2_r3_decomposition.csv`
  - `layer2_exp6_matrix.csv`, `layer2_exp6_decomposition.csv`
  - `exp6_turn_trajectories.csv`, `exp6_prior_vs_adapt_summary.csv`
  - `unified_voi_eta_table.csv`
  - `exp4_same_replay_audit.csv`

## Mandatory Tests (`tests/test_review_reinforcements.py`)
1. Layer 2 `R3` & `Exp 6` diagonal consistency check: `(A -> A)` prefix-swap MUST match free rollout of `A` to numerical tolerance (`< 1e-6` for deterministic policies), proving replay-from-$h_0$ and continuing env/automaton state handoff are 100% bug-free!
2. Layer 2 zero-leakage & frozen-weight check: verify `weights_before == weights_after`, no cross-network hidden state sharing, and `oracle_dp -> oracle_dp` matches exact Bayes value.
3. `Exp 6` per-turn trajectory consistency check: `sum_t mean_reward(t) == total_mean` and `cum_reward(47) == total_mean` to `< 1e-6`.
4. Unified VoI $\eta$ formula check: verifies `eta == 1.0` when `J_policy == J_bayes_opt`, `eta == 0.0` when `J_policy == J_blind_opt`, and reads real sealed files in `results/`.
5. Same-replay `Exp 4` SHA-256 identity check: verifies both `StructuralPlanner` and `MultiBarrierQNet` consume the exact same buffer bytes (`buffer_sha256` identical) on a tiny smoke run.
6. Tiny end-to-end smoke test verifying all 8 CSVs are written cleanly to a temporary directory.

## Allowed Write Paths
- `src/mamrl/study_review_reinforcements.py`
- `configs/review_reinforcements.json`
- `tests/test_review_reinforcements.py`
- `handoff/reports/TASK-025_review_reinforcements_impl.md`

## Acceptance Criteria
- Implementation + unit/smoke tests only (Lead will run the full production script after reviewing).
- `PYTHONPATH=src .venv/bin/python -m unittest tests/test_review_reinforcements.py -v` passes 100%.
- Report `handoff/reports/TASK-025_review_reinforcements_impl.md` (`<= 120` lines) summarizing implementation, verification checks, and expected runtime.
