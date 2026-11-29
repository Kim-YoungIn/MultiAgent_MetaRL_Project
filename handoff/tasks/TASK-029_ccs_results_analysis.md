# TASK-029 — Independent Unbiased Results Analysis of Stage 2 (`ccs_utilization`)

- **Task ID:** `TASK-029`
- **Assigned Role:** `results_analyst`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/reports/TASK-029_ccs_analysis.md`

## Read-Only Reference Paths
- `AGENTS.md`, `handoff/BOARD.md`
- `results/ccs_utilization/tables/ccs_r3_methods.csv`
- `results/ccs_utilization/tables/ccs_r3_contrasts.csv`
- `results/ccs_utilization/tables/ccs_exp4_methods.csv`
- `results/ccs_utilization/tables/ccs_exp4_contrasts.csv`
- `results/ccs_utilization/tables/ccs_exp6_methods.csv`
- `results/ccs_utilization/tables/ccs_exp6_contrasts.csv`

## Objective

Independently audit all 6 sealed CSV tables in `results/ccs_utilization/tables/` with strict unbiased scientific integrity (`AGENTS.md` §3):
1. **Track 1 (`R3`):** Summarize DRQN (`vanilla`, `ccs_difftd`, `ccs_mi`, `ccs_both`, `aux_yr`) and PPO (`vanilla`, `ccs_mi`) on both native rollout (`mean`, `median`, `voi_eta`, `win_rate_vs_ref`, `t-CI`) and Layer 2 `oracle_dp` prefix utilization (`oracle_post_k_mean`, `gap`, `match`, `safe`). Clearly distinguish directional gains (`INCONCLUSIVE` under `N=5` seed variance) from statistically supported verdicts (`SUPPORTED_NEG` for `ccs_both - aux_yr` on `oracle_post_k`, `RESOLVED_NULL` for `ppo_ccs_mi - ppo_vanilla`).
2. **Track 2 (`Exp 4` Same-Replay):** Verify exact `all_seeds_same_sha == True` and `RESOLVED_NULL` (`12.80`) across all four 1-step offline DRQN arms vs `StructuralPlanner (114.42, T3=95%)`.
3. **Track 3 (`Exp 6A` F1 vs F3 safety control):** Audit mean, median, counterpart return, and verdicts; explicitly flag the `trust_ladder` median & counterpart shift (`17.15/57.7` for `vanilla/ccs_mi` vs `6.30/38.4` for `ccs_difftd/aux_yr`) despite flat means, and confirm no `F3` collapse.
4. Provide a concise, non-overclaimed 3-bullet scientific conclusion (`<= 110` lines).
