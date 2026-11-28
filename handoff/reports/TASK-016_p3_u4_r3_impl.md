# TASK-016 implementation handoff

Status: implemented; proposal pending Lead review/adoption. No full study launched.

## Delivered
- `src/mamrl/study_p3_u4_r3.py`: self-contained orchestration around existing trainers.
- `configs/p3_u4_r3.json`: production P3/U4 defaults, six workers.
- `tests/test_p3_u4_r3.py`: six scoped unittest cases.
- This report replaces the earlier dispatch-blocked report under explicit authorization.

## Training and evaluation contracts
- PPO: exactly 691,200 transitions = 225 updates × 128 episodes × 24 turns.
- DRQN: original core hyperparameters, 450 × 64 × 24 = 691,200 transitions.
- P3: seeds 1001–1010; separately aggregates first five and all ten seeds.
- Clean core checkpoints for seeds 1001–1005 are copied only after exact trainer-config checks.
- Missing core checkpoints trigger training; incompatible checkpoints fail explicitly.
- U4: first five seeds, episode-wise uniform d in {0, 0.3}; eval d in {0, 0.3, 0.6}.
- Environment adapter corrupts y only after computing true focal/counterpart rewards.
- Both recurrent feedback and the trainer's auxiliary y target receive y_obs only.
- All production clean/noisy evaluation episode counts and seed formulas match the briefs.
- P3 records exact K=4 audits through compute_episode_audit, repetition, early AUC,
  counterpart return, total return distributions, and turn curves in summary.json.
- Privileged Bayes references have role=privileged_diagnostic in method tables.
- Paired contrasts include hierarchical bootstrap, exact Student-t seed intervals,
  positive/negative/tied seed counts, and episode Win/Tie/Loss rates.
- Causal controls reuse weights: full, reset memory, hide y only, hide reward only.
- Channel CSV includes between-training contrasts and paired full-minus-channel effects.

## Artifacts and resume
- Writes all five requested CSVs plus manifest.json and summary.json.
- Per-fit checkpoint.pt, train_curve.csv, receipt.json under output_dir/fits/.
- Receipts store trainer contract, full config, git revision, seed, source, wall time,
  transition count, and checkpoint SHA-256. Completed fits resume after hash checks.
- Changed run contracts fail before overwriting an existing manifest; workers may change.
- Evaluation is recomputed on resume; checkpoints are reused without retraining.
- Compact mirroring occurs only when results_dir is non-empty.
- Parallel fitting/evaluation uses ProcessPoolExecutor with explicit spawn context.

## Verification
Command:
```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_p3_u4_r3.py
```
Result: 6 tests passed in 7.496 seconds.
- Channel symmetry checked for every symbol, including d=0 and d=1 endpoints.
- Actual trainer-to-aux-loss targets inspected under forced corruption.
- True focal/counterpart rewards compared against an identical clean simulator.
- Selective channel masking tested at the encoded policy-input boundary.
- N=5/N=10 Student-t intervals and production transition parity checked.
- Temporary smoke run: four DRQN iterations, PPO 1,024 transitions, 16 eval episodes,
  seeds [1001,1002], workers=1, results_dir=""; all five CSVs have finite metrics.
- Smoke horizon=16 and PPO batch=8 ensure 1,024 transitions are exactly divisible.
- Resume with workers=2 reproduces summaries and preserves all 16 checkpoint mtimes.
- Changed hidden dimension is rejected as a run-contract mismatch.

## Scientific qualification and limits
- Before fitting, clean R3 runs its exact rational Gate-0 audit.
- For noisy training support, an exact reward-only conditional plan certifies an
  achievable VoI lower bound for every d and the hidden episode-wise mixture.
- This bound is explicitly labeled; noisy optimal opening necessity remains unverified.
  It must not be cited as an exact noisy Bayes Oracle or exact necessity fraction.
- No numerical P3/U4 study conclusions are claimed from tiny smoke settings.
- Default forkserver failed under sandbox socket restrictions; spawn passed.
- Full 5/10-seed execution and production checkpoint availability remain Lead checks.

## Scope
- Only the four TASK-016 Allowed Write Paths were edited; no git commit performed.
- check-scope identifies these four paths as in scope, but exits 2 because the shared
  tree also contains Lead/task-017/task-018 changes. Those paths were left untouched.
- No runs/ inputs, full summary.json inputs, or sealed results were inspected/modified.
