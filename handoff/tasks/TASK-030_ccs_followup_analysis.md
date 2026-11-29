# TASK-030 — Stage 2 Follow-up Results Analysis (F1 Restored Audit + R3 N=10)

- **Task ID:** `TASK-030`
- **Assigned Role:** `results_analyst`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/reports/TASK-030_ccs_followup_analysis.md`

## Objective
Independently audit the sealed Stage 2 follow-up tables under `results/ccs_followup/tables/`:
1. `results/ccs_followup/tables/f1_audit_summary.csv`
2. `results/ccs_followup/tables/f1_audit_by_type.csv`
3. `results/ccs_followup/tables/f1_audit_contrasts.csv`
4. `results/ccs_followup/tables/r3_n10_methods.csv`
5. `results/ccs_followup/tables/r3_n10_contrasts.csv`
6. `results/ccs_followup/tables/r3_n10_per_seed.csv`

## Required Checks
1. **Part A (`Exp 6A F1 trust_ladder` Trajectory & Opponent-Restored Audit, `N=5`):**
   - Verify exact continuous vs opponent-restored metrics (`total_mean`, `total_median`, `seed_median_mean`, `counterpart_post_k_mean`, `unlock_rate_post_k`, and `x=3` rates).
   - Check the per-type (`threshold_t in {1,2,3,4}`) breakdown to verify whether the median & counterpart gap comes from `t=3` abandonment (`0%` `x=3` play, `0%` unlock for `ccs_difftd`/`aux_yr`) vs `t=4` probe savings.
   - Check whether the counterpart/median gap **persists after opponent state restoration** at `K=8`, directly evaluating the opponent-shaping vs policy-level abandonment hypotheses. Clearly distinguish pooled episode median vs per-seed median contrasts (`INCONCLUSIVE` under `N=5`).
2. **Part B (`R3` CCS `N=5 -> N=10` Seed Expansion, `df=9`):**
   - Audit all 5 DRQN arms (`vanilla`, `ccs_difftd`, `ccs_mi`, `ccs_both`, `aux_yr`) across seeds `1001..1010` (`5` reused `sealed_base_n5` + `5` new `followup_extra_n5`).
   - Verify every verdict (`INCONCLUSIVE` for all `CCS vs vanilla`, `SUPPORTED_NEG` for `ccs_mi - aux_yr`, `t-CI [-2.535, -0.083]` yet `INCONCLUSIVE` against `delta=0.3` for `ccs_both - aux_yr` oracle_post_k).
   - Compare `N=5` vs `N=10` honestly (noting `ccs_mi` reversal `-0.23`, `ccs_both` variance stabilization `min 12.53` & `7/10` native seeds, and continued gap to `aux_yr`).
3. Provide a concise, zero-overclaim 3-bullet scientific conclusion (`<= 110` lines).
