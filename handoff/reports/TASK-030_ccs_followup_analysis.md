# TASK-030 — CCS Follow-up Results Analysis

Status: proposal for Lead review. Audited only the six assigned CSVs; no repository files modified. Values below are rounded; calculations used stored precision.

## Audit and statistical scope

- Three in-memory `unittest` checks passed: R3 seed coverage/aggregates, all R3 paired contrasts, and F1 contrast means/behavioral invariants.
- R3 contains all five arms × seeds `1001..1010`: five `sealed_base_n5` and five `followup_extra_n5` per arm.
- Recomputed R3 means, paired t-CIs (`df=9`, critical value `2.262157163`), and positive/negative/tie counts match every contrast.
- Every supplied verdict agrees with the practical threshold `δ=0.3`: support requires the t-CI entirely beyond ±0.3.
- Independent units are training seeds. Evaluation episodes do not increase N. F1 seed-level CIs cannot be independently reconstructed from these aggregate-only tables; their contrast means were verified.

## Part A — F1 trust_ladder, N=5, restoration at K=8

Each deployment/method has 2,560 evaluation episodes. Total return includes the prefix and its costs. `Seed median` means the average of within-seed episode medians, distinct from the pooled episode median.

| Deployment | Method | Total mean | Pooled median | Seed median | Counterpart post-K | Unlock post-K |
|---|---|---:|---:|---:|---:|---:|
| Continuous | vanilla | 26.121211 | 17.15 | 21.98 | 44.444766 | 58.5225% |
| Continuous | difftd | 26.053633 | 6.30 | 20.98 | 28.395000 | 47.1084% |
| Continuous | mi | 26.468281 | 16.70 | 16.58 | 43.844883 | 59.1143% |
| Continuous | aux_yr | 25.624180 | 6.30 | 20.80 | 29.175117 | 47.1934% |
| Restored | vanilla | 24.654570 | 15.20 | 19.88 | 43.555547 | 56.6641% |
| Restored | difftd | 24.752852 | 6.30 | 19.38 | 27.940781 | 45.5107% |
| Restored | mi | 24.526680 | 13.00 | 14.88 | 43.843828 | 57.2109% |
| Restored | aux_yr | 24.580664 | 6.30 | 19.44 | 28.402031 | 45.8535% |

| Method | Early x=3, both deployments | Continuous post-K x=3 | Restored post-K x=3 |
|---|---:|---:|---:|
| vanilla | 9.6924% | 11.0840% | 11.2031% |
| difftd | 0% | 0% | 0% |
| mi | 12.8418% | 14.6904% | 16.7852% |
| aux_yr | 0% | 0% | 0% |

### Threshold diagnosis

Entries below give `steps_l=1 / steps_l=2`. At t=3, difftd and aux_yr have **100% post-K safe play and 0% unlock** in both deployments. Their globally zero x=3 rates also imply zero observed x=3 play on these types.

| Deployment | Method | t=3 focal total | t=3 counterpart post-K | t=3 unlock | t=4 focal total |
|---|---|---|---|---|---|
| Continuous | vanilla | 8.70 / 8.22 | 53.22 / 52.02 | 38.5% / 38.5% | 3.08 / 3.08 |
| Continuous | difftd | 5.78 / 5.78 | 0 / 0 | 0% / 0% | 5.78 / 5.78 |
| Continuous | mi | 9.04 / 8.34 | 52.68 / 52.92 | 39.0% / 38.5% | 2.60 / 2.60 |
| Continuous | aux_yr | 5.22 / 5.22 | 0.60 / 0.60 | 0% / 0% | 5.22 / 5.22 |
| Restored | vanilla | 8.30 / 6.68 | 51.36 / 51.24 | 38.0% / 37.0% | 3.08 / 3.08 |
| Restored | difftd | 5.78 / 5.78 | 0 / 0 | 0% / 0% | 5.78 / 5.78 |
| Restored | mi | 8.64 / 7.54 | 51.42 / 51.90 | 38.5% / 37.5% | 2.60 / 2.60 |
| Restored | aux_yr | 5.22 / 5.22 | 0 / 0 | 0% / 0% | 5.22 / 5.22 |

- **t=1:** All arms unlock at 99.5–100% continuously and 95–97.5% after restoration. MI earns higher focal totals with lower counterpart returns, showing an additional action-allocation tradeoff.
- **t=2:** The counterpart deficit also includes `steps_l=2`: continuous vanilla/difftd/aux_yr counterpart returns are 82.50/57.60/57.78; restored values are 82.08/56.88/57.00. Thus t=3 is not the sole source.
- **t=4:** No arm unlocks. Difftd/aux_yr total gains over vanilla are +2.70/+2.14 in both deployments, consistent with avoiding futile probe costs. This offsets t=3 losses in the mean.
- The t=3 abandonment/t=4 savings pattern is consistent with the pooled-median collapse, but type-level means cannot establish an exact decomposition of a nonlinear pooled median.

### Persistence and uncertainty

- Difftd’s counterpart gap versus vanilla is **−16.049766 continuous → −15.614766 restored**; aux_yr’s is **−15.269648 → −15.153516**. Restoration leaves both descriptive gaps largely intact.
- Pooled-median gaps remain **−10.85 → −8.90** for both arms. However, paired **seed-median** gaps are only difftd **−1.00 → −0.50** and aux_yr **−1.18 → −0.44**.
- All F1 between-method contrasts are **INCONCLUSIVE**. For restored counterpart gaps, t-CIs are difftd **[−35.958, 4.728]**, aux_yr **[−40.183, 9.876]**; restored seed-median CIs are **[−7.008, 6.008]** and **[−4.959, 4.079]**.
- Restoration reduces focal post-K return for every arm: vanilla −1.466641, difftd −1.300781, mi −1.941602, aux_yr −1.043516; all four are `SUPPORTED_NEG`.
- Therefore opponent state matters for absolute performance, while its restoration does not remove the observed abandonment pattern. This supports a policy-level explanation without proving its training-time cause or excluding other shaping effects.

## Part B — R3 N=5 → N=10

All arms report 691,200 transitions and 5,120 evaluation episodes. Every arm’s pooled native median is **16.9**, and oracle post-K median is **17.0**.

| Method | Native total mean | Episode win/tie vs vanilla | Early AUC | Counterpart | Oracle post-K | Continuation gap |
|---|---:|---:|---:|---:|---:|---:|
| vanilla | 14.071543 | 0% / 100% | −0.203257 | 55.346973 | 14.819004 | 3.664590 |
| difftd | 15.142188 | 40.94% / 25.04% | −0.196333 | 56.235352 | 16.307051 | 2.176543 |
| mi | 13.843750 | 26.91% / 45.20% | −0.188472 | 55.310059 | 15.108594 | 3.375000 |
| both | 15.754648 | 48.09% / 18.46% | −0.172998 | 56.715527 | 16.732090 | 1.751504 |
| aux_yr | 17.153613 | 43.48% / 34.18% | −0.233374 | 57.598242 | 18.041113 | 0.442480 |

### Complete contrast audit

Each cell gives paired difference `[t-CI]`. Verdicts apply to native/oracle respectively.

| Contrast | Native total | Oracle post-K | Verdicts |
|---|---|---|---|
| difftd − vanilla | +1.071 [−1.051, 3.192] | +1.488 [−1.433, 4.409] | INCONCLUSIVE / INCONCLUSIVE |
| mi − vanilla | −0.228 [−2.150, 1.694] | +0.290 [−2.615, 3.194] | INCONCLUSIVE / INCONCLUSIVE |
| both − vanilla | +1.683 [−0.455, 3.821] | +1.913 [−0.685, 4.511] | INCONCLUSIVE / INCONCLUSIVE |
| difftd − aux_yr | −2.011 [−4.160, 0.138] | −1.734 [−3.996, 0.528] | INCONCLUSIVE / INCONCLUSIVE |
| mi − aux_yr | −3.310 [−6.100, −0.520] | −2.933 [−5.405, −0.460] | SUPPORTED_NEG / SUPPORTED_NEG |
| both − aux_yr | −1.399 [−2.881, 0.083] | −1.309 [−2.535, −0.083] | INCONCLUSIVE / INCONCLUSIVE |

The last oracle CI excludes zero but crosses **−0.3**; it does not establish a deficit beyond the practical threshold.

### Seed expansion and mechanisms

| Method | Original N=5 mean | New N=5 mean | Combined N=10 mean |
|---|---:|---:|---:|
| vanilla | 12.835352 | 15.307734 | 14.071543 |
| difftd | 14.497852 | 15.786523 | 15.142188 |
| mi | 14.014453 | 13.673047 | 13.843750 |
| both | 14.889961 | 16.619336 | 15.754648 |
| aux_yr | 17.528750 | 16.778477 | 17.153613 |

- MI versus vanilla changes **+1.179102 original → −1.634688 new → −0.227793 combined**. Its native seed signs are 2 wins/5 losses/3 ties; seeds 1008–1009 contribute substantial new losses.
- Both retains **7/10 native seed wins** (2 losses, 1 tie), distinct from its 48.09% episode win rate. Minimum seed mean is **12.530664**; seed SD is **2.299380 original → 2.189927 combined**, versus vanilla’s combined 3.858056. This is descriptive robustness, not supported superiority.
- Both still trails aux_yr by 1.398965 native and 1.309023 oracle. Oracle post-K match/safe rates are **86.54%/8.56%** versus aux_yr’s **94.75%/2.60%**, consistent with residual safe fallback/incomplete utilization.
- Aux_yr is not uniformly stable: new seed 1007 falls to native 13.927734. Its superior totals coexist with the lowest early AUC; early behavior alone does not establish efficient adaptation.

## Compact next tests for Lead consideration

- **F1:** Expand preregistered paired seeds with t=3/t=4 trajectory stratification; test total cost and counterpart return separately. Falsify persistence if restoration removes the t=3 safe-play/unlock deficit.
- **R3:** Use a fixed additional seed block and unchanged settings to test both’s lower-tail advantage and gap to aux_yr. Falsify robustness if its seed variability/lower tail no longer improves on vanilla; require paired CIs beyond δ for superiority claims.

## Scientific conclusion

- **F1:** Restoration preserves descriptive abandonment and counterpart/pooled-median gaps; t=4 savings mask t=3 losses in mean return. Seed-level between-method evidence remains inconclusive.
- **R3:** N=10 supports no CCS advantage over vanilla. MI’s native advantage reverses, and MI underperforms aux_yr beyond δ on both audited return metrics.
- **Research implication:** Both shows promising descriptive stability but remains below aux_yr in mean utilization and return. These results extend the mean-versus-median warning; they do not establish improved exploration, opponent-shaping independence, or a diversity-versus-exposure mechanism.