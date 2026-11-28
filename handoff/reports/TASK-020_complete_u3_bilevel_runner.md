# TASK-020 — U3-A runner completion

Status: implementation proposal delivered for Lead review; no production study or commit.

## Delivered
- Preserved TASK-019 functional adapter, virtual SGD, exact meta-gradient core, and four original tests.
- Completed R3 (4 baseline + 3 bilevel arms) and mixed ordinal (6 baseline + 4 bilevel arms) orchestration.
- Original collectors, public encoders, recurrent Double-DQN targets, baseline trainers, and evaluators reused.
- Real inner Adam excludes dynamic gates; weights detached; clipping 5.0 and Polyak 0.05.
- Disjoint episode splits enforced independently within each family; ordinal iteration 1 skips disjoint meta-updates.
- Production meta cadence: once per eligible iteration at g_step=0 (8 R3 / 4 ordinal real updates).
- SHA-256 import and resume, identity/config checks, atomic checkpoints/receipts/manifests/CSVs/summaries, spawn workers.
- Independent public probe rollouts, virtual post-inner TD diagnostics, gradient SNR, Pearson alignment correlation.
- Global ordinal weights saved to model buffer; dynamic weights evaluated per family; JS computed within seed then averaged.
- All five requested tables, seed t intervals/sign counts, paired hierarchical bootstrap and four-way verdicts.
- Mean/median/IQR, cost-inclusive return, early AUC, counterpart return, win/tie rates and R3 K=4 exact audits.

## Verified
- Full required unittest discovery: **89/89 PASS**, 142.175 s.
- Focused prescribed unittest command: **6/6 PASS**, 8.465 s on final run.
- Original float64 relative errors: ordinal dynamic M1 4.41e-6; R3 M1 2.88e-7; R3 M2 9.54e-8.
- M2 HVP gradient difference: 0.000162784 (nonzero).
- Tiny two-seed study: 34 fallback fits, five CSVs, manifests and summaries; training/evaluation 3.014 s.
- Resume with two spawned workers preserves checkpoint hashes and mtimes; mocked trainers prohibit retraining.
- Tests exercise original R3 state_dict/spec/meta schema, ordinal schema, imports, corruption rejection,
  public-only batch keys/encoder invariance, gate exclusion from inner Adam, and an actual inner step with gate unchanged.
- Production Gate 0 before benchmarking: R3 VoI 12.775; ordinal VoI 23.9 / 10.3333 / 27.7667.
  All four distributions require changing the myopic opening; positive-VoI distribution fraction = 1.

## Timed single-iteration estimate (CPU, one Torch thread)
Production horizons, minibatches, hidden sizes, and update counts; seed 17; short replay-fill benchmarks only.
Warmup disabled for R3 benchmark; report last eligible iteration with one genuine meta-step, excluding final evaluation.

| Track / arm | seconds per iteration |
|---|---:|
| R3 global M1 | 0.1999 |
| R3 global M2 | 0.2552 |
| Ordinal global M1 | 0.2551 |
| Ordinal global M2 | 0.3183 |
| Ordinal dynamic M1 | 0.2885 |

Using M1 timings for same-batch arms: ~53 CPU-minutes for 35 new production fits,
or ~13.3 minutes with ideal four-worker scaling; excludes bootstrap/evaluation/probes,
startup, contention, replay-growth overhead, and any missing-baseline fallback training.
This is a throughput estimate, not measured full-study runtime.

## Contract discrepancies / scope
- The actual Exp 6B F2 is **grim_public_goods**, not the brief's nonexistent bait_switch.
  Outputs use the real family name and original F1+F2+F3 distribution, preserving checkpoint/training parity.
- Requested R3 seed1001 receipt/checkpoint directory is absent. Actual writer schema was inspected in source;
  matching schema import and SHA verification were exercised with temporary artifacts. Real legacy import remains untested here.
- Scope checker reports six pre-existing out-of-scope changes: docs/SPEC.md, handoff/BOARD.md,
  TASK-019 report/brief, TASK-020 brief, and external review. These were already present at entry and untouched.
- Only the four authorized paths were edited. No sealed results, governance files, or commits were changed.
