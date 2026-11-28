# TASK-015 — Exp 6 runner completion

Status: implemented; pending Lead review/adoption. No full multi-seed experiment or git commit.

## Delivered
- Public GRU-64 / 4-action `OrdinalAuxDRQN` and six action-conditioned heads.
- Full-history `T+1` Double-DQN targets with terminal masking; full-episode replay.
- Strict `turn > 8` feedback masking, matching auxiliary-label masking, prior-only control.
- Dynamic gate regresses per-step detached activation-alignment targets; global gate uses
  shared-GRU parameter-gradient cosine alignment. Both retain a simplex floor.
- 6A: F1/F3 fits, four neural arms, UCB/Greedy/Random and privileged Bayes diagnostic;
  Continuous, Restored K=8, and same-checkpoint per-turn hidden-state reset.
- 6B: seven arms, equal training episodes per family on every collection/update;
  F1/F2/F3 evaluation at T=48 and held-out T=64; family gate vectors, within-seed
  pairwise JS, distractor mass, and uniform-arm cross-family gradient conflict.
- 6C: evaluation-only 6A transfer against Q partners (alpha .1/.3/.5) and arm-UCB;
  fixed-DP support collapse/fallback, Continuous/Restored, counterpart returns.
- Seven requested CSVs plus summary/manifest JSON; checkpoint/curve/receipt per fit.
- Config defaults: five seeds, 10,000 paired hierarchical bootstrap replicates.
- CLI supports all/6a/6b/6c, workers, and resume; compact outputs mirror to results_dir.

## Verification
- Targeted required unittest command: 8 tests PASS (four original primitives retained).
- End-to-end smoke: one seed, two iterations, workers=1, results_dir="", temporary
  destinations; 6A/6B/6C all seven CSVs nonempty, both U1 horizons present.
- Additional assertions cover terminal targets, gate parameter updates, partner state/RNG
  restoration, nonempty-output refusal, changed-config resume refusal, Student-t quantile,
  logged mediators, and no extra training checkpoints during 6C.
- CLI two-worker smoke PASS: byte-identical mirrors, resume preserves checkpoints,
  standalone external-checkpoint 6C creates no fits. All additional outputs were temporary.
- Full unittest discovery: 67 tests PASS (308.083 seconds).
- Commands used (CPU, one thread for BLAS/OMP/MKL, PYTHONPATH=src):
  `.venv/bin/python -m unittest tests/test_exp6_ordinal.py -v` (43.599 s),
  `.venv/bin/python -m unittest discover -s tests -v`.

## Definitions and execution notes
- Exact Gate-0 computes VoI, positive-VoI type fraction, and opening necessity (including
  all myopic ties) before any training. It records results without forcing positive outcomes.
- rho = mean return / exact fixed-automaton Bayes value for the same horizon/deployment;
  no fixed-automaton ceiling is claimed for online partners.
- Early AUC is mean reward over turns 1..8; repetition windows count within-window pairs.
- Q partners use public context prev_x, gamma=.5, epsilon=.1; UCB is arm-independent.
- Restored resets the initial partner state (including online Q/UCB state and RNG),
  retaining focal history/GRU and emitting a reset indicator before turn 9.
- Fixed-DP collapse is absorbing; fallback is public empirical arm-greedy with epsilon=.1.
- mean_t_empty uses horizon+1 for noncollapse; observed-only mean and censor bound also
  appear. Single-seed inference is marked DEV_ONLY_SINGLE_SEED; seed-t CI is absent.
- Resume verifies scientific config, git commit, runner/dependency hashes, and checkpoint
  hashes. Completed checkpoints are reused. Incomplete fits deterministically restart.
- Standalone 6C requires 6A checkpoints in output_dir or the configured transfer_dir.
- Example: `PYTHONPATH=src .venv/bin/python -m mamrl.study_exp6_ordinal
  --config configs/exp6_ordinal.json --track all --workers 5` (join onto one line).

## Scope
- Only the four assigned paths were edited; no governance/sealed evidence writes.
- Repository-wide check-scope already failed at entry due to pre-existing unrelated
  changes. Final baseline content-hash comparison confirms exactly the four assigned paths changed.
- Defaults require Lead review before production training; smoke results imply no
  scientific efficacy finding.
