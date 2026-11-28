# TASK-009 — Exp 5A corrections and memory intervention

Status: implementation and diagnostic refresh complete; proposals for Lead review.

- Diag 1B retains `ood_sarsa_qhp_d0` (alpha .35, gamma .50, warmup 80) and adds `ood_sarsa_exp2a_d0` (alpha .25, gamma .75, temperature .45, warmup 40, warmup temperature .80). Added seed-level Student-t intervals to all contrasts. Original condition seeds remain unchanged.
- Diag 1D uses 3,360 freshly generated warmup-distribution episodes, 215,040 transitions per seed; these are not archived replay. Added late Tier-3 successful confirmation fraction and t-interval for mean return.
- Diag 1E loads the five sealed Exp 1 R3 auxiliary-yr checkpoints without retraining, evaluates 512 balanced episodes per seed, horizon 24, and exports paired contrasts. Masking removes encoded channels; memory reset retains the current public observation. `eval_mask_k4` follows the existing encoder's `step_t <= 4` convention.
- Seed t intervals use Student-t critical values evaluated by numerical quadrature; paired bootstrap verdicts use the existing ±0.30 practical threshold. Interventions may themselves create out-of-distribution inputs, so these are causal intervention effects, not an estimate of performance under retraining.

## Diag 1B: SARSA sensitivity

| Condition | Raw mean / median | p95 mean / median | p99 mean / median | p95 minus raw (bootstrap 95%; seed t 95%) | p99 minus raw (bootstrap 95%; seed t 95%) |
|---|---:|---:|---:|---:|---:|
| Q-learning-hyperparameters SARSA | 11.6009 / 16.6 | 11.3021 / 16.1 | 11.5348 / 16.6 | -0.2987 [-0.4302, -0.1744]; [-0.4570, -0.1405] | -0.0660 [-0.1235, -0.0235]; [-0.1202, -0.0118] |
| Exp 2A SARSA | 3.6430 / 2.7 | 4.0767 / 4.2 | 3.9090 / 4.1 | +0.4337 [0.1878, 0.6758]; [0.2354, 0.6320] | +0.2660 [0.0740, 0.4569]; [0.0536, 0.4784] |

The Exp 2A p95 and p99 bootstrap verdicts against raw are INCONCLUSIVE at the practical threshold; both increases occur in 5/5 seeds. The existing `prior_only` contrast is the fixed 4.8 safe-return reference, not an evaluated checkpoint. Exp 2A p95 and p99 versus this reference are -0.7233 (INCONCLUSIVE; seed t [-1.4555, 0.0088]) and -0.8910 (SUPPORTED_NEG; seed t [-1.5992, -0.1828]).

## Diag 1D

- Return mean 84.8650, median of seed means 120.6250, seed t 95% [24.0652, 145.6648]; 5/5 seeds above 15.0.
- Mean late Tier-3 attempt rate 1.0000; successful confirmation rate 0.9500. The two rates distinguish the 1002/1003 failed-turn share (each confirmation rate 0.8750).
- Mean warmup positive Tier-1/2/3 event counts: 429.4 / 433.4 / 436.2. Every seed observed all 2 / 4 / 8 positive exploit cells. Full per-seed results are in `tables/diag1d_exp4_structural_arbitration.csv`.

## Diag 1E

| Variant | Mean | Seed SD | Median | IQR | Explore / exploit repetition | Opening probe |
|---|---:|---:|---:|---:|---:|---:|
| full | 17.520 | 0.123 | 17.3 | 1.100 | .0667 / .9750 | 1.0 |
| eval_mask_k4 | -3.040 | 8.431 | 2.8 | 33.925 | .0000 / .7950 | 1.0 |
| eval_reset_mem | -2.420 | 3.885 | -0.6 | 3.600 | .2833 / .4575 | 1.0 |
| eval_mask_y_only | -13.735 | 9.067 | -7.7 | 26.125 | .0000 / .7625 | 1.0 |
| eval_mask_r_only | 17.400 | 0.103 | 16.9 | 1.100 | .0667 / .9675 | 1.0 |

| Contrast vs full | Difference | Bootstrap 95% | Seed t 95% | Win / tie / loss | Positive seeds | Verdict |
|---|---:|---:|---:|---:|---:|---|
| mask k4 | -20.560 | [-28.230, -15.926] | [-31.077, -10.043] | .00 / .05 / .95 | 0/5 | SUPPORTED_NEG |
| reset memory | -19.940 | [-23.202, -17.052] | [-24.787, -15.093] | .00 / .00 / 1.00 | 0/5 | SUPPORTED_NEG |
| mask y | -31.255 | [-38.181, -24.262] | [-42.494, -20.016] | .00 / .00 / 1.00 | 0/5 | SUPPORTED_NEG |
| mask r | -0.120 | [-0.203, -0.037] | [-0.256, 0.016] | .00 / .85 / .15 | 0/5 | RESOLVED_NULL |

Bootstrap verdicts are based on the existing bootstrap classifier, while seed t intervals are reported separately; five independent training seeds limit precision.

## Verification

- Full requested diagnostics command passed, 52.5 s, with `MAMRL_RESULTS_ONLY=1` to avoid writes outside authorized paths; summary records configuration and commit. Existing results are refreshed under the assigned unsealed directory.
- `python -m unittest tests/test_stage_lock.py -v`: 5 tests passed.
- Full required unittest discovery: 45 tests passed in 138.438 s. `git diff --check` passed for the modified source.
