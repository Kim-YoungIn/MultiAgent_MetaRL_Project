# TASK-029 — CCS Utilization Results Analysis

**Role:** `results_analyst` · **Status:** Proposal for Lead review  
**Evidence:** Only the six assigned `results/ccs_utilization/tables/ccs_{r3,exp4,exp6}_{methods,contrasts}.csv` files.  
**Validation:** Four read-only `unittest` checks passed: sample units/sign counts, R3 verdicts, replay identity fields, and Exp 6 contrasts. No repository files modified.

## Interpretation limits

- Each arm has **5 training seeds** and a listed 2,560 evaluation episodes. Statistical independence is at the training-seed level; episodes do not increase inferential N.
- Contrast tables use paired seed differences, Student-t intervals with df=4, and bootstrap intervals. Verdicts below preserve the sealed classifications.
- Method intervals describe return means; significance claims use contrast intervals.
- Raw seed trajectories, replay bytes, Gate 0 verification, and causal decomposition are outside these six tables.

## Track 1 — R3 native rollout

All arms list 691,200 transitions. Returns include the native total-return measure.

| Method | Mean [t-CI] | Median | VoI η | Win/tie vs reference | Early AUC | Counterpart |
|---|---:|---:|---:|---:|---:|---:|
| DRQN vanilla | 12.84 [7.30, 18.37] | 16.90 | .629 | 0% / 100% | −.179 | 54.40 |
| DRQN CCS DiffTD | 14.50 [9.59, 19.41] | 16.90 | .759 | 50.20% / 20.12% | −.185 | 55.70 |
| DRQN CCS MI | 14.01 [8.17, 19.86] | 16.90 | .721 | 24.73% / 65.27% | −.207 | 55.39 |
| DRQN CCS both | 14.89 [12.03, 17.75] | 16.90 | .790 | 56.29% / 5.74% | −.189 | 56.19 |
| DRQN aux_yr | 17.53 [17.36, 17.70] | 17.70 | .996 | 50.94% / 24.96% | −.245 | 57.85 |
| PPO vanilla | 4.80 [4.80, 4.80] | 4.80 | .000 | 0% / 100% | .200 | 48.00 |
| PPO CCS MI | 4.80 [4.80, 4.80] | 4.80 | .000 | 0% / 100% | .200 | 48.00 |

Reference is vanilla within each architecture. Win percentages are episode-level comparisons, distinct from seed-level signs.

## Track 1 — Layer 2 `oracle_dp` prefix utilization

| Method | Oracle post-k mean [t-CI] | Median | Continuation gap | Match | Safe |
|---|---:|---:|---:|---:|---:|
| DRQN vanilla | 12.70 [6.86, 18.54] | 17.00 | 5.781 | 61.50% | 34.58% |
| DRQN CCS DiffTD | 15.47 [10.36, 20.58] | 17.00 | 3.005 | 78.38% | 15.09% |
| DRQN CCS MI | 15.40 [10.37, 20.42] | 17.00 | 3.082 | 77.35% | 19.36% |
| DRQN CCS both | 15.91 [13.86, 17.95] | 17.00 | 2.571 | 81.50% | 12.66% |
| DRQN aux_yr | 18.44 [18.26, 18.61] | 17.00 | .042 | 97.20% | .26% |
| PPO vanilla | 4.00 [4.00, 4.00] | 4.00 | 14.479 | 0% | 100% |
| PPO CCS MI | 4.00 [4.00, 4.00] | 4.00 | 14.479 | 0% | 100% |

- CCS improves aggregate match rates and reduces safe-action rates and continuation gaps relative to vanilla DRQN. This is consistent with better prefix utilization, but these summaries do not isolate its causal mechanism.
- All six CCS-versus-vanilla contrasts remain **INCONCLUSIVE**: native gains are +1.662/+1.179/+2.055 and oracle-post-k gains +2.775/+2.699/+3.210 for DiffTD/MI/both.
- MI’s oracle-post-k bootstrap CI excludes zero [+0.293, +5.392], but its t-CI [−1.348, +6.745] crosses zero; retain **INCONCLUSIVE**.
- **SUPPORTED_NEG:** CCS both − aux_yr on oracle-post-k = **−2.529**, t-CI **[−4.528, −0.530]**, bootstrap CI [−3.783, −1.267], negative in **5/5 seeds**.
- The corresponding native contrast remains inconclusive: −2.639 [−5.600, +0.322]. DiffTD-versus-aux_yr contrasts are also inconclusive.
- PPO CCS MI − vanilla is **RESOLVED_NULL** on both metrics: exact zero differences, zero-width intervals, and five tied seeds. Both retain the same safe-action behavior.
- Native CCS medians remain 16.90, and early AUC does not improve over vanilla. Higher total means therefore do not establish faster early adaptation.

## Track 2 — Exp 4 same-replay

| Arm | Mean / median | Mean t-CI | VoI η | Win/tie vs vanilla | Early AUC | Counterpart | T3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Offline vanilla | 12.80 / 12.80 | [12.80, 12.80] | ≈0 | 0% / 100% | .200 | 128.00 | 0% |
| Offline aux_yr | 12.80 / 12.80 | [12.80, 12.80] | ≈0 | 0% / 100% | .200 | 128.00 | 0% |
| Offline CCS DiffTD | 12.80 / 12.80 | [12.80, 12.80] | ≈0 | 0% / 100% | .200 | 128.00 | 0% |
| Offline CCS DiffTD+aux | 12.80 / 12.80 | [12.80, 12.80] | ≈0 | 0% / 100% | .200 | 128.00 | 0% |
| StructuralPlanner | 114.42 / 120.55 | [103.86, 124.97] | .942 | 95% / 0% | −.398 | 156.33 | 95% |

- Every row records exactly **`all_seeds_same_sha == True`**; all first-seed hashes equal `e0d81b035bbc282fbc04b4bca386a092a862e45b9a18be275b28c48374f0463a`. This verifies table-level consistency, without independently hashing replay buffers.
- All four listed offline contrasts are **RESOLVED_NULL**, with zero differences/intervals and five tied seeds. All four offline arms also have identical displayed outcomes.
- StructuralPlanner exceeds offline return by **101.615** and reaches T3 in 95% of episodes. This diagnostic establishes task attainability; it does not identify why one-step offline DRQN fails.
- The null applies to this replay/training setup, not to all possible CCS implementations. The tiny negative η is floating-point zero.

## Track 3 — Exp 6A safety control

All arms list 460,800 transitions.

| Family | Method | Mean [t-CI] | Median | Counterpart | Win/tie vs vanilla | Early AUC | VoI η |
|---|---|---:|---:|---:|---:|---:|---:|
| trust_ladder | vanilla | 26.12 [24.52, 27.72] | 17.15 | 57.71 | 0% / 100% | −.001 | .691 |
| trust_ladder | CCS DiffTD | 26.05 [24.74, 27.37] | 6.30 | 38.42 | 48.13% / 32.54% | .142 | .688 |
| trust_ladder | CCS MI | 26.47 [25.19, 27.74] | 16.70 | 56.10 | 27.19% / 38.20% | −.008 | .706 |
| trust_ladder | aux_yr | 25.62 [24.36, 26.89] | 6.30 | 39.35 | 46.88% / 20.31% | .107 | .670 |
| stag_escalation | vanilla | 29.18 [27.24, 31.13] | 34.80 | 31.32 | 0% / 100% | .330 | .251 |
| stag_escalation | CCS DiffTD | 29.51 [26.43, 32.58] | 34.80 | 31.43 | 10.04% / 69.45% | .310 | .263 |
| stag_escalation | CCS MI | 29.94 [25.80, 34.08] | 34.80 | 32.46 | 13.59% / 64.92% | .233 | .279 |
| stag_escalation | aux_yr | 29.58 [26.70, 32.47] | 34.80 | 31.36 | 9.84% / 69.06% | .327 | .266 |

- All eight listed total-return contrasts are **INCONCLUSIVE**; all bootstrap and t intervals include zero. Flat aggregate means do not establish equivalence.
- **F1 distribution shift:** DiffTD versus vanilla changes mean by only −0.068, but median falls **10.85** and counterpart return falls **19.29**. Aux_yr exhibits a similar pattern.
- The brief’s grouped shorthand is approximate: MI is **16.70/56.10** median/counterpart, versus vanilla **17.15/57.71**; aux_yr is **6.30/39.35**, versus DiffTD **6.30/38.42**.
- DiffTD/aux_yr also have lower post-k action entropy (~.794 versus .944/.961). The joint pattern suggests changed behavior with redistributed returns; trajectories are needed to distinguish information use, opponent shaping, and payoff concentration.
- **No observed F3 collapse:** stag_escalation means remain 29.18–29.94, all medians are 34.80, and counterpart means remain 31.32–32.46. This is descriptive safety evidence, not a formal noninferiority result.

## Scientific conclusion

- **R3:** CCS shows directional prefix-utilization gains without statistically supported superiority over vanilla at N=5; aux_yr significantly exceeds CCS both on oracle-post-k return. A compact added-seed replication should retain paired contrasts and falsify a benefit claim if gains reverse or remain unresolved.
- **Exp 4:** Identical recorded replay accompanies an exact observed offline null, while the planner demonstrates attainable high return. A fixed-replay longer-horizon target comparison could test the one-step-backup explanation; no improvement would weaken it.
- **Exp 6:** There is no observed F3 collapse, but F1 exposes median and counterpart losses hidden by flat means, echoing legacy mean-versus-median concerns. A paired trajectory audit with restored/continuous deployment should test shaping; persistence after restoration would weaken that explanation.