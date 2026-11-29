# TASK-028 — CCS Pre-production Audit

**Verdict: PASS_WITH_FIXES.** Loss mathematics and configured budgets pass inspection and targeted runtime checks. Address the reproducibility and metric issues below before production.

## Scope and verification

Reviewed the assigned source, configuration, tests, and reference modules. Read the referenced Exp 4 configuration to verify its budget. No `runs/`, full summaries, or sealed result contents were inspected. No files were modified or commits created.

| Contract | Result | Evidence |
|---|---|---|
| Differential-TD shift invariance | PASS | Same-turn, same-action pairing cancels `c_t(a)` exactly; float64 unit test passes. |
| Stop-gradient TD targets | PASS | Targets detached inside loss and constructed under `no_grad`; runtime target gradient is `None`. |
| Unprivileged CCS inputs | PASS within scope | Training paths use public observations, actions, rewards and opponent symbols; Oracle appears only in evaluation. |
| MI null cases | PASS | Unit tests confirm zero for identical collapsed distributions and uniform policies. |
| MI gradient and numerical stability | PASS, tested range | Random-logit MI `0.271457`, gradient norm `0.034724`; finite values/gradients at logits ±`1e30`. |
| R3 matched transition counts | PASS | DRQN: `450×64×24 = 691,200`; PPO: `225×128×24 = 691,200`. |
| Exp 4 collection budget | PASS by configuration | `70×48×64 = 215,040`; all offline neural methods share initialization and minibatch RNG. |
| Immutable shared replay | PASS by code and small probe | Public arrays are read-only; full-buffer SHA includes keys, dtypes, shapes and bytes; consumers check before/after identity. |
| Exp 6 matched transition counts | PASS | `300×32×48 = 460,800` per method/family. |
| Zero additional CCS parameters | PASS structurally | Method branches change losses, not constructors; auxiliary heads already exist in vanilla networks. |
| Exp 6 encoder parity | PASS | Training `'full'` equals `OrdinalPolicy(..., 'drqn_vanilla')` encoding in runtime probe. |
| PPO evaluation reproducibility | PASS in small probe | Stochastic evaluation repeated with identical seeds produces identical actions and rewards. |
| Layer 2 Oracle prefix alignment | PASS | Oracle→policy and Oracle→Oracle have identical prefix actions and observations at the switch. |
| Supplied unit suite | PARTIAL | Two mathematical tests pass; trainer smoke test blocked by read-only runtime cache initialization. |

## MUST-FIX

1. **Rename marginal entropy fields or compute actual policy MI.**  
   `src/mamrl/study_ccs_utilization.py:161`, `:482`, `:719`, `:748`, `:827`.  
   `empirical_action_mi_np` computes `H(A_t)`, without subtracting conditional policy entropy. Independent uniform actions produce `2.079064` nats for eight actions, almost `log(8)=2.079442`. Consequently, `native_action_mi` cannot support claims that CCS separates stochastic randomness from context sensitivity. Rename it `action_entropy`; separately record distribution-based MI where needed.

2. **Include the resolved Exp 4 configuration in provenance.**  
   `src/mamrl/study_ccs_utilization.py:544`, `:855`, `:866`.  
   The contract fingerprints the configuration filename, but not that file’s contents. Changing `configs/exp4_multibarrier.json` can alter collection budgets, architecture or optimization while preserving the study contract. Persist and fingerprint the resolved configuration; record actual replay transitions and gradient steps.

3. **Persist per-seed evidence before aggregation.**  
   `src/mamrl/study_ccs_utilization.py:561`, `:791`, `:884`, `:896`, `:907`, `:919`.  
   Per-seed returns and replay hashes remain in memory; saved summaries contain aggregated tables. Exp 4 exposes only the first seed’s hash under a hard-coded `seed1001` field. Save compact per-seed metrics/hashes and paired episode-return arrays under the run directory so reported bootstrap intervals, win rates and replay identity can be independently reproduced.

4. **Validate existing run identity before replacing its manifest.**  
   `src/mamrl/study_ccs_utilization.py:872`.  
   The manifest is overwritten before checkpoint-contract validation. An incompatible restart can replace existing provenance and subsequently fail receipt checks. Compare contracts first; reject incompatible reuse without altering the existing manifest.

## RECOMMENDED

- `src/mamrl/study_ccs_utilization.py:306`: DRQN MI uses a Boltzmann distribution over Q values, while deployment uses argmax. Positive surrogate MI does not establish different deployed actions; retain it as a surrogate and report greedy action behavior separately.
- `src/mamrl/study_ccs_utilization.py:158`: MI is bounded by `log(A)` for finite valid inputs, but its gradient is zero at exact uniform collapse. Do not claim it guarantees escape from collapse.
- `src/mamrl/study_ccs_utilization.py:343`: Assert PPO budget divisibility; arbitrary overrides currently truncate the requested budget or force one update.
- `src/mamrl/study_ccs_utilization.py:724`, `:768`, `:804`: Gate evidence is loaded during aggregation, after training. Add preflight validation of the applicable Gate-0 contract before launching trainers.
- `src/mamrl/study_ccs_utilization.py:731`: PPO win rate uses DRQN vanilla as reference, although its primary contrast uses PPO vanilla. Add a PPO-matched win rate or label the reference explicitly.
- Layer 2 replay correctly reconstructs public history and consumes observation `K` after replaying `0..K−1`. Treat Oracle-prefix utilization as a diagnostic with possible prefix distribution shift.
- Extend tests to cover target detachment, nonsaturated MI gradients, Exp 4 immutable replay, Exp 6 parameter parity, and evaluation seed reproducibility.
- Exact Gate-0 values, final-test seed separation, full production replay identity, and submission size were not independently certified by this scoped audit.

## Reproduction and limitations

Run the supplied suite without repository bytecode writes:

```bash
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
.venv/bin/python -B -m unittest discover -s tests -p test_ccs_utilization.py -v
```

Observed: **2 passed, 1 environment-blocked**. The smoke test fails during Adam initialization because PyTorch’s Dynamo import requires a writable temporary/cache directory. No trainer correctness conclusion follows from that failure; rerun the unchanged suite in a writable test environment.

All findings are proposals for Lead review and adoption.