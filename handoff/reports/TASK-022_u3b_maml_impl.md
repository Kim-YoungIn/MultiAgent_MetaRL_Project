# TASK-022 — U3-B implementation handoff

Status: implementation proposal for Lead review; production study NOT launched.

## Delivered (only assigned paths)
- `src/mamrl/study_u3b_maml_vs_incontext.py`: shared CPU runner, CLI, training/evaluation, statistics, resume.
- `configs/u3b_maml_vs_incontext.json`: registered five-seed, two-track production defaults.
- `tests/test_u3b_maml_vs_incontext.py`: eight mathematical and end-to-end contract tests.
- This report. No commits, governance edits, sealed results, or permanent study outputs.

## Mathematical and fairness contract
- GRU-64 + Q/y/r heads; R3 public encoder 15 -> 8 actions; semantic public encoder 11 -> 4 actions.
- Exact MAML differentiates through both functional SGD steps, including smooth clipping.
- Clip coefficient `(1 + ||g||² / cap²)^(-1/2)` is smooth and caps the resulting norm.
- FOMAML detaches each fast iterate, then explicitly maps query gradients onto base parameters.
- Double-DQN targets use aligned full histories including final observation, frozen target values,
  detached online argmax, and an explicit terminal mask. Target values stay fixed across inner steps.
- Outer gradients average tasks, clip at 5, update Adam, and Polyak-update targets with tau=.05.
- Per-task FIFO replay; support/query episode samples are disjoint, without replacement.
- All three fits share task schedules, collection RNG schedules, epsilon schedule and transition budget.
  Behavior policies evolve independently: realized trajectories need not be identical across methods.
- Offline transitions/seed/model: R3 368,640; semantic 307,200, including warmup collection.
- `online_ft` loads the exact frozen checkpoint and target; additional offline cost is zero.
- Test adaptation uses only live public support data. Hidden state resets each episode;
  fresh weights are restored for every task/K/method; support precedes a single adaptation phase.
- Support epsilon=.10; query epsilon=0; query CRN seeds do not depend on K or method.
- UCB reference memory persists through support and query; semantic UCB partner resets each episode.
- Actual support returns enter cumulative total and average; query mean/median are separate.
- Tables include gains vs K=0, opponent return, early AUC, parameter displacement, Hessian diagnostic,
  query win/tie rates against each reference, t intervals, hierarchical paired bootstrap and sign counts.
- Verdict uses the union of bootstrap/t intervals with the registered .30 practical threshold.
- Checkpoints, curves, receipts, evaluation artifacts and tables publish via temporary-file rename.
- Resume validates config/source/git fingerprints and checkpoint/curve/evaluation SHA-256;
  changed or corrupt artifacts raise errors instead of silently retraining or overwriting.
- CPU workers use spawn and one Torch thread. Temporary tests/benchmarks write only to temp directories.

## Verified checks
- Requested targeted unittest command: 8/8 PASS (latest run 7.229 s).
- Float64 central finite differences, eps=1e-6, EVERY parameter of a two-step GRU model:
  relative gradient error 5.002e-10 (required <1e-5).
- MAML2 vs FOMAML gradient difference norm .023985; FOMAML equals direct detached-query gradient.
- Tests also verify meta-batch averaging, Polyak updates, recurrent targets, uncorrupted rewards,
  public-only tensors, transition parity, split disjointness, K=0 identity and support cost accounting.
- Tiny two-seed/two-track study: 12 fits via two spawn workers, all four CSVs and required columns.
  Second run makes zero collection calls and leaves checkpoint hashes/mtimes unchanged.
  Corrupt checkpoint and evaluation bytes each cause integrity rejection.
- Full repository unittest discovery: 108/108 PASS (133.889 s).
- Scope checker identifies assigned files plus concurrent Lead/TASK-021 changes; those were untouched.

## Timed single-iteration estimate (hidden=64, 4 tasks, 8+8 episodes, T=24)
Each fit consumed exactly 1,536 transitions; warmup disabled to measure an actual update.
| Track | Frozen | FOMAML | MAML2 including gradient diagnostic |
|---|---:|---:|---:|
| R3 | 1.020 s (cold Adam startup) | .112 s | .505 s |
| Semantic | .043 s | .138 s | .560 s |
MAML2 relative Hessian-gradient differences: R3 .0765; semantic .0680.
These are single-update measurements, not validated whole-study runtime predictions.
Production evaluation is additional work; neither production fits nor production evaluation ran.

## Scientific limits for Lead adoption
- Clean R3 exact Gate-0: feedback value 12.775, opening margin .8, must-change opening true.
- All noisy R3 channels: reward-only achievable value 12 vs safe 4.8 (VoI lower bound +7.2).
  This is not an exact noisy-channel oracle; noisy opening necessity remains unverified.
- Existing semantic uniform-partner Gate-0: positive-VoI rule fraction 1 for all three suites,
  all four myopic openings tie. This is not an exact oracle for the online UCB partner.
  Manifest records that online-UCB opening necessity is unverified; no stronger claim is made.
- Default semantic evaluation samples 16 task instances from a shuffled suite bank;
  unseen_perm has 32 tasks, so one seed does not exhaust that suite. Training uses all 64 tasks.
- No learning-performance conclusion or production claim follows from these implementation checks.
