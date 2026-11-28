# TASK-025 — Review reinforcements implementation

Status: implementation delivered for Lead review; Stage-Lock exact eta needs evidence.
No production runs, sealed-result writes, governance edits, or git commits performed.

## Delivered paths
- `src/mamrl/study_review_reinforcements.py`
- `configs/review_reinforcements.json`
- `tests/test_review_reinforcements.py`
- This report (only four allowed paths written).

## Implementation
- A: R3 5x5 and Exp6A F1/F3 4x4 prefix/exploiter matrices; no training.
- Exploiter resets independently and replays collector public observations through
  its own encoder/GRU; collector proposed hidden states are never transferred.
- Native early-mask boundaries are preserved during replay and continuation.
- The original env instance continues, including the mutated ordinal automaton.
- Stochastic PPO replay advances its own native RNG; diagonals remain pathwise equal.
- Oracle replay uses exact Bayesian public-history updates.
- R3 reports paired realized oracle continuation gaps AND exact conditional Bayes
  values minus realized continuation returns, under distinct column names.
- All pairwise collector/exploiter contrasts hold the other axis fixed and report
  paired hierarchical bootstrap, seed Student-t CIs, and seed sign counts.
- B: per-turn fixed/SARSA trajectories, prior-only/memory-reset contrasts, four
  window summaries, prior shares, adaptation/memory lifts and seed t intervals.
- Native evaluator equivalence is tested for fixed and unseen SARSA opponents.
- Receipt hashes and checkpoint identities fail closed before costly evaluations;
  model weights and checkpoint files are verified again after evaluation.
- C: reads sealed CSV/gate/manifest evidence directly for all ten benchmark rows
  groups; adds post-hoc best-neural labels with selected method explicitly named.
- R0 VoI is positive despite its unnecessary active opening; noisy U4 uses PBVI_lb.
- D: one immutable fresh public warm-up buffer per seed, hashed over sorted keys,
  dtypes, shapes, and raw array bytes; all three consumers report the same digest.
- StructuralPlanner uses empirical rewards and unlabeled episode EM response
  clusters; neither fitter reads task identity or privileged response tables.
- Offline vanilla/aux DRQNs share initialization and minibatch streams, consume
  only the shared buffer, and use the original yr loss weights/Double-DQN update.
- Default D budget: 215,040 transitions, 420 updates per neural arm, 96 eps/update.
- Reports Tier3 events/coverage, distribution/return/counterpart metrics and sealed
  online vanilla reference. All eight CSVs plus manifest/summary are emitted.
- Manifest records config, git commit, seeds, receipt/weight hashes and source hashes.
- Existing outputs cause an error rather than silent overwriting.

## Verification
- Targeted unittest: 7/7 passed, final run 2.807 s.
- Full required unittest discovery: 122/122 passed in 145.836 s.
- Full discovery preceded final metadata/preflight edits; final targeted tests
  exercise those edits, all eight outputs and receipt/weight verification.
- Tests cover deterministic/stochastic diagonal consistency (<1e-6), exact balanced
  oracle value, incompatible-dimension hidden isolation, receipt tampering,
  trajectory totals, actual sealed eta inputs/formulas, immutable buffer SHA
  identity, native evaluator equivalence, and end-to-end temporary output.
- Full test log: `/tmp/task025-unittest.log` (untracked temporary artifact).
- Scope checker flags pre-existing Lead edits plus concurrent TASK-024 files;
  these were not modified. TASK-025 paths are disjoint from TASK-024 paths.

## Evidence limitations / adoption notes
- Stage-Lock sealed summary stores a safe-only floor, NOT an exact blind optimum.
  Its `J_blind_opt`, `voi`, and exact eta are therefore NA. Separate
  `J_safe_floor`/`safe_floor_eta_proxy` columns preserve the available diagnostic.
  This remains the one unmet exact-aggregation requirement; a certified sealed
  blind optimum is needed before claiming all external recommendations closed.
- Exp4's static blind safe optimum is checked against unconditional (q,a) rewards
  before reusing the sealed safe floor. No numeric policy/oracle values hardcoded.
- Only Stage-Lock's summary is read: its oracle block has no compact alternative.
  No local `runs/` contents or production checkpoints were opened during this task.
- Cross-policy replay can be out of distribution; it is a secondary diagnostic,
  not the separately trained mixed-prefix neutral-exploiter causal experiment.
- D shares literal fresh buffer bytes between consumers; it does not recover the
  archived DRQN replay or reproduce its interleaved optimizer/RNG history.
- Runtime estimate: allow tens of CPU minutes, unmeasured at production scale;
  10.44M evaluation turns, 4,200 offline gradient updates, EM/planning and 10k
  bootstrap draws per contrast dominate. Tests use tiny synthetic receipts/models.

## Production entry point (Lead only)
`PYTHONPATH=src .venv/bin/python -m mamrl.study_review_reinforcements --config configs/review_reinforcements.json`
