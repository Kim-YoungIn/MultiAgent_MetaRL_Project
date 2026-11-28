# TASK-018 implementation report

Status: implementation verified; proposal pending Lead review/adoption. No full study run.

## Delivered
- `src/mamrl/study_exp3b_d031_n10.py`: parallel, resumable N10 + D-031 runner.
- `configs/exp3b_d031_n10.json`: requested seeds, budgets, six workers, 512 eval episodes, 10k bootstrap.
- `tests/test_exp3b_d031_n10.py`: four focused unittest contracts.
- This report. No governance, existing modules, or sealed results modified; no commit.

## Implementation
- Delegates to the unchanged controls training function using a private globals dictionary
  whose environment constructor selects canonical family subsets. No global monkey patch.
- Pair A/B use exactly the existing training permutations; all-family bank retains ordering.
- Four headline conditions and six factorial conditions; shared N4/B1 fits are deduplicated.
- Default plan: 65 total fits, 30 eligible legacy imports, 35 new fits if imports exist.
- Only seeds 1001..1005 import legacy checkpoints; missing sources train locally.
- Imports normalize legacy config through the controls dataclass, require exact training
  config equality and source curve, and record source path/hash in local receipts.
- Local resumes verify config, family list, git commit, curve presence, and checkpoint hash.
  Incomplete/incompatible artifacts fail explicitly instead of silently retraining/overwriting.
- ProcessPoolExecutor controls fit parallelism; sequential mode is available for smoke tests.
- All suites include UCB/UCB, Q/Q, and each condition vs UCB, Q learner, cyclic self_xseed.
- Tables include focal/opponent/welfare mean, median, IQR, early AUC, repetition,
  late mutual equilibrium, trap rate, and paired win/tie rates vs UCB.
- Contrasts include hierarchical paired bootstrap, Student-t CI, df/critical value,
  positive/negative/tied seed counts. All 11 D-031 contrasts cover focal/welfare
  vs UCB and self_xseed; pair averages are formed within seed/episode before resampling.
- Four requested CSVs, manifest and summary are written locally; compact mirroring
  occurs only for nonempty results_dir, with incompatible-result overwrite guards.

## Validation
Command (only requested test module):
```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp3b_d031_n10.py
```
Result: 4 tests passed in 6.066 seconds.
- Exhaustive bank comparisons verify disjoint pair families and no held-out permutations/family.
- df=9 critical value matches 2.2621571627409915 to eight decimal places.
- Tiny run uses requested 3/6 iterations, warmup 1, 16 episodes, 3/2 seeds,
  workers=1, no existing directories or result mirroring; reduced replay/batch/gradient
  and 20 bootstrap draws keep it small. All four CSVs contain finite numeric metrics.
- Smoke also verifies legacy import provenance/hash, exact resume without training,
  and rejection of incompatible source/checkpoint/manifest configurations.
- `git diff --check` passed.

## Scope and limits
- check-scope initially reported five pre-existing Lead/task changes outside TASK-018.
  Concurrent TASK-016/017 files appeared subsequently; all were left untouched.
- Tiny runs allow deterministic partial rule coverage (flagged in manifest); the default
  512-episode run balances all rule banks exactly.
- Cyclic self-play shares partner seeds: requested focal-seed bootstrap/t intervals are
  provided, with this dependence caveat recorded in manifest/summary.
- Reuse was tested with temporary smoke checkpoints; real runs/checkpoints were not read.
- Full 35-new-fit execution, substantive scientific findings, and adoption remain Lead work.
