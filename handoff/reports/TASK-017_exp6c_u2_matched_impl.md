# TASK-017 — U2 matched online-learner runner

Status: implemented; proposal for Lead review/adoption. Full study not launched.

## Deliverables
- `src/mamrl/study_exp6c_matched.py`: mixed-online-partner training, evaluation,
  resumable hashed fits, spawned process pool, CLI, compact output mirroring.
- `configs/exp6c_matched.json`: F1/F3, T=48, K=8, five requested seeds,
  300 iterations, batch 32, four updates/iteration, workers=6, 10k bootstrap.
- `tests/test_exp6c_matched.py`: six focused unittest contracts.
- Only these three implementation paths and this report were written.

## Behavior and statistical definitions
- Each training episode independently draws uniformly from the four ID partners;
  Expected SARSA is excluded by the fixed training-partner constant.
- Imports the original Q/UCB partner dynamics, public encoder, recurrent model,
  full-history Double-DQN targets, ID evaluator and fixed-DP fallback directly.
- Unseen rollout follows the same simultaneous-action/reset/fallback protocol;
  parity tests compare its rollout implementation against the imported evaluator.
- Expected SARSA: alpha=.25, gamma=.75, temperature=.45, four-action softmax;
  state is previous focal action, matching the original online Q partner.
- Restored deployment restores initial learner tables, learner RNG and environment
  partner state before turn 9; retains focal memory/public history and exposes
  the reset bit. Eval-reset-memory uses the same checkpoint, resetting GRU each turn.
- Both continuous/restored deployments include all four trained methods, the
  three requested baselines, and optional zero-shot auxiliary checkpoints.
- Memory-reset rows cover vanilla/auxiliary methods; their baseline contrasts
  use identical continuous-deployment baseline episodes.
- Optional zero-shot models load only when all requested seeds exist per family;
  skipped families and loaded checkpoint hashes are recorded in the manifest.
- Tables include all requested return/behavior/seed statistics and paired contrasts,
  bootstrap CIs, Student-t seed CIs, seed sign counts and delta=.3 verdicts.
- `in_dist_avg` averages partner returns per aligned episode within each seed.
  Its median/IQR and win rates describe these partner-averaged episode returns.
  This preserves common-random-number episode clusters across partner strata;
  neither partner count nor episode count increases the independent seed count.
- Per-fit curve logs training returns/losses and cumulative transition budget;
  receipts include config, commit, seed, wall time, partner counts and hashes.
- Resume rejects changed scientific config, source/dependencies, commit,
  transfer checkpoint availability/content, or corrupted completed fit artifacts.
- Empty `results_dir` creates no mirror. Nonempty mirrors contain only compact
  manifests, summaries and the four required CSV tables.

## Verification
Command (only the assigned test module):
```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp6c_matched.py
```
- Six tests pass, including seeded SARSA numerical updates, training exclusion,
  reset timing/indicator, ID rollout parity, zero-shot model routing, and smoke.
- Smoke: both families, seeds 1001/1002, 3 iterations, batch 8, 16 eval episodes,
  four gradient steps; 16 fits, 1,152 training transitions per fit.
- Smoke uses 30 bootstrap draws for speed; production default remains 10,000.
- Checks all four CSVs for finite statistics and required contrasts; verifies
  no-retrain resume, two-worker process-pool resume, mirror contents, and hash rejection.
- `git diff --check` passes. Scope checker reports unrelated concurrent Lead/
  TASK-016/TASK-018 changes; none were edited or reverted by this worker.
- No full study, sealed-result writes, governance edits, or git commit performed.

## Interpretation limits / Lead handoff
- Gate 0 runs before fits, using the imported exact fixed-automaton oracle.
  Its values are diagnostic; this is not an exact oracle for online learners.
- F1's imported Q partner has two actions; requested unseen SARSA has four.
  F1 unseen transfer therefore changes action support as well as algorithm.
- No scientific performance conclusion follows from temporary smoke outputs.
- Launch the full study with the brief's CLI after Lead review; add `--resume`
  only when continuing outputs with unchanged scientific/source identity.
