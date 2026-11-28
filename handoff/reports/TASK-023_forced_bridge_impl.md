# TASK-023 — Forced bridge implementation (proposal for Lead review)

- Implemented only the four assigned paths; no commit or production evaluation.
- No `results/` artifacts, production checkpoints, or governance files were written.
- Existing initial changes to `handoff/BOARD.md` and the task brief were preserved.

## Delivered

- `src/mamrl/study_forced_bridge.py`: zero-retrain CLI, three complete evaluation parts.
- `configs/forced_bridge.json`: N=10/N=5, T=24, 512 balanced episodes,
  five lambda values, three noise levels, 10,000 paired bootstrap resamples.
- `tests/test_forced_bridge.py`: eight synthetic tests with receipt-verified fixtures.
- Evaluation streams match source study seed bases; PPO retains stochastic sampling.
- All required checkpoints are receipt/SHA-256 checked before evaluation; cached
  models have gradients disabled; model and checkpoint hashes are verified afterward.
- Per-rollout frozen-weight checks also cover PPO and DRQN intervention evaluation.
- Nonempty output directories are rejected. All eight output files use atomic replace;
  no output is emitted until evaluation and integrity verification complete.
- Six CSVs, manifest, summary; paired hierarchical bootstrap, seed t intervals,
  sign counts, medians, early AUC, counterpart returns, and paired win/tie rates.

## Mathematical clarification and intervention semantics

- Actual equivariant implementation is `agents/equivariant_drqn.py`, imported
  through `study_exp3b_controls.py`; the brief's `study_exp3b_equivariant.py` is absent.
- Network symmetry is diagonal S4 on BOTH input action channels and action outputs;
  raw independent self/opponent permutations are not a symmetry.
- Part A implements all four requested conditions plus the explicit
  `relabeled_partner_asymmetric_obs` and `shared_obs_asymmetric_seed` controls.
- Raw-private condition: P2 acts in an independently numbered held-out permutation;
  each player sees the opponent's RAW internal symbol. Physical rewards use roles.
- Consistent-remapping condition: both channels are expressed in each player's
  own coordinate system. P2's equivariant recurrence computes in fixed physical
  slot order, with physically coupled tie-break noise, to prevent numerical/tie
  artifacts. Tests show action trajectories and welfare differ by exactly zero.
- This is coordinate covariance with an observation translator, not proof of
  independent-private-symbol invariance. One-hot has a constructive counterexample;
  no mathematical claim is made that EVERY one-hot checkpoint must change.
- High-equilibrium cue overrides only turn 1; epsilon overrides only turns 1–2.
  Every forced turn advances the policy GRU with real public feedback as usual.
- Clean R3 prefix uses exact `ExactDelayedDP('R3')` adaptive actions through turn 4;
  exact observed-history posterior identification is 1.0 for all four types.
- **Noise qualification for Lead review:** at d>0, force the clean DP policy on
  tied MAP support of the exact noisy-symbol/reward posterior. This is a declared
  clean-DP projection, NOT a noise-optimal adaptive DP. No clean symbols or theta
  enter the controller. The brief does not specify a noisy exact-DP extension.
- Policies act freely from turn 5; injected-prefix/OOD caveats are in manifest and
  summary, especially for PPO. The intervention is a diagnostic utilization probe.
- Rule-ID audits condition on imposed actions without treating them as evidence.
- Self-cross-seed CIs are descriptive because cyclic partner reuse creates dependence.
- No equilibrium-hit episodes: conditional latency/switch rates remain undefined;
  never-reached rate and valid bootstrap counts expose this explicitly.

## Structural results (analytic, not checkpoint performance)

- Stag-to-dual adds (2,2) at lambda = 5/11.
- Stag-to-chicken loses (1,1) above 12/43; adds (1,2)/(2,1) at 8/17.
- Manifest records exact rational transition points and equilibrium sets before,
  at, and after crossings; CSVs provide cosine, Nash Jaccard, and BR overlap.
- Lambda=0 uses stag payoffs with HELD-OUT labels; it is not fully in-distribution.

## Verification

- Focused required command: **8/8 PASS**, latest run 0.975 s.
- Tests include source-evaluator parity; diagonal recurrence covariance; exact
  consistent-remapping trajectories; raw private reward/observation mapping;
  forcing/release boundaries; stochastic no-payoff dependence; clean R3 ID;
  noisy posterior normalization; PPO/DRQN weight invariance; analytic Nash math;
  synthetic end-to-end six CSVs + manifest + summary; overwrite/corruption rejection.
- Full repository unittest discovery: **116/116 PASS**, 133.347 s.
- Scope checker identifies only assigned implementation files plus the two
  pre-existing Lead changes; production checkpoint evaluation is deferred to Lead.
