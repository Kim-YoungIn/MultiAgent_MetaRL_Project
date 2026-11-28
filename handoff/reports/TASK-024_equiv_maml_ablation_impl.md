# TASK-024 — Equivariant MAML and mechanism ablations

Status: implementation complete; proposal for Lead review/adoption. No production training or git commit.

## Delivered
- `src/mamrl/study_equiv_maml_ablation.py`: both study parts, CLI `--part {all,maml,ablation}`, spawn workers, atomic artifacts and verified resume.
- `configs/equiv_maml_ablation.json`: registered seeds, budgets, training/evaluation settings, and sealed checkpoint source.
- `tests/test_equiv_maml_ablation.py`: eight contract tests.
- Only these three paths and this report were written by this worker.

## Architectures and training
- `EquivariantMAMLNet`: shared token GRU + mean pool, dtype-safe full-history forward and auxiliary heads; compatible with `torch.func.functional_call`.
- Reuses U3-B stop-gradient, recurrent-history-aligned Double-DQN targets, smooth-clipped inner SGD, detached FOMAML and exact second-order MAML.
- Four independent MAML fits per seed; online FT aliases the frozen fit (zero extra offline transitions).
- MAML budget: **184,320 transitions per trained method/seed**; common task schedules are fingerprinted and tested.
- Mechanism trainer preserves Exp3B opponent mixture, exploration schedule, replay, MSE TD loss, auxiliary weights and Polyak schedule.
- New ablation budget: **460,800 transitions per method/seed**, matching the requested sealed-training hyperparameters.
- No-pool model has shared independent slot recurrence/Q heads; opponent auxiliary head compares candidate/chosen slots without mean pooling.
- Unshared model has four independent recurrent/Q/auxiliary parameter sets, mean pooling, and consistent old-label → new-label token/action/opponent augmentation.

| Model (production dimensions) | Parameters |
|---|---:|
| Equivariant MAML / shared-pool | 14,307 |
| One-hot MAML, hidden 64 | 15,389 |
| Shared no-pool | 7,107 |
| Unshared slots + pool | 57,228 |
| One-hot augmented, hidden 128 | 55,325 |

## Evaluation and integrity
- Both self-play players collect live support together, then independently adapt copies using only their own public `x/a/y/r` tensors.
- Neural recurrent state resets each episode; UCB public statistics persist across support/query episodes.
- Query environment and neural tie-breaking RNG seeds are independent of K; query actions are greedy with randomized exact ties.
- Evaluates all requested suites/regimes/K, with total return, median, baseline win/tie rate, early AUC, counterpart return, welfare, coordination, support-inclusive costs and parameter movement.
- Outputs six requested CSVs, manifest and summary; mechanism tables include both regimes.
- Atomic checkpoints and eval payloads have SHA-256 receipts; resume checks config/source contracts and checkpoint dependencies (including cross-seed partners).
- Imported sealed fits are verified against receipt hash, seed, training settings and payload/receipt config agreement before new training.
- New study tests use synthetic receipt-verified fixtures under temporary directories; no production checkpoint inspection or full training was needed.
- Bootstrap resamples paired seeds/tasks/episodes; contrasts include Student-t intervals, signs and conservative threshold verdicts.

## Verification
- Targeted unittest: **8/8 PASS**, 5.399 seconds on final revision.
- Float64 finite differences cover every parameter of a small two-step equivariant MAML network with fixed stop-gradient targets:
  - maximum absolute error **3.599e-10** (required ≤1e-6);
  - relative error **5.170e-10** (required ≤1e-5);
  - exact-MAML vs FOMAML gradient difference norm **2.127e-02**.
- Tests cover all 24 S4 permutations (Q/opponent equivariance and reward invariance), float64 functional calls, unshared non-equivariance, 4×32 hidden slots, augmentation consistency and terminal target alignment.
- Live self-play test checks own-public support, player isolation, unchanged source models, both parameter updates, fixed query seeds and support-inclusive welfare.
- Two-part smoke runs with two seeds/two workers, creates all six CSV schemas and 16 receipts, resumes without collection or checkpoint changes, and rejects mutated eval/checkpoint bytes.
- Registered config/budget parity and sealed receipt/training-contract rejection are tested.
- Full repository unittest discovery: **129/129 PASS**, 142.931 seconds (started before the final config-parity test/provenance refinements; final targeted 8/8 rechecked afterward).
- `git diff --check`: PASS (tracked diff); scope checker identifies all worker code paths as in scope.
- Global scope checker also reports pre-existing Lead files and concurrent TASK-025 files; those were left untouched.

## Interpretation limits / Lead handoff
- Gate 0 records exact uniform-partner semantic diagnostics before fitting; these are not exact adaptive-UCB or self-play oracles. No active-opening necessity claim is made.
- Cyclic cross-seed self-play pairs share training seeds. Their nominal bootstrap/t intervals are explicitly labeled descriptive, not independent-pair inference.
- Architecture contrasts change parameter count/optimization along with the requested design choice; summary records this limitation rather than claiming capacity-matched causal isolation.
- No accuracy or performance claim follows from smoke training. Lead should review/adopt, then run production with the registered config.
