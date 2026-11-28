# TASK-021 — Zero-retrain forensic audit implementation

Status: implemented; proposal for Lead review/adoption. Production audit not run.

## Delivered
- `src/mamrl/study_forensic_audit.py`: CLI and audits A/B/C; no optimizer or meta-training calls.
- `configs/forensic_audit.json`: N=10/N=5, 512 evaluation episodes, 256+256 probe episodes, 10k bootstrap.
- `tests/test_forensic_audit.py`: synthetic unit/integration tests.
- All eight requested CSVs plus summary/manifest are written atomically.
- Existing output files cause refusal; reruns require a fresh `results_dir`.
- Manifest records config contents/hashes, git commit, implementation hash, versions,
  seeds, checkpoint hashes and source training commits. No offline training transitions.

## Protocol and checkpoint compatibility
- Read-only verification found all **110** required checkpoints with matching receipt SHA-256.
- A: exact headline names `equiv_aux_yr_n4_b1`, `onehot_aux_yr_s128_aug`;
  original unseen-family CRN seeds, balanced eight permutations, cyclic next-seed self-play.
- A: semantic roles are computed after actions; high/low/safe/trap/mismatch are exhaustive.
- B: executes original evaluator functions with copied local globals for trajectory capture
  and encoder intervention; no process-global monkey patch.
- B: unseen partner label is the original `expected_sarsa`; partner updates/RNG are unchanged.
- B: full and vanilla checkpoints each receive all three deployment interventions;
  separate masked/prior checkpoints remain explicitly named references.
- B: follows `PublicEncoder` exactly: zero-based observation `turn <= 8` is hidden,
  `turn == 9` reveals feedback. No retrospective revelation of the hidden prefix.
- B: fixed-family exact Gate-0 supplies blind/Bayes values for eta and eta differences.
- C: actual noise fit name is `R3_noise_mt_drqn_aux_yr_seed<S>`.
- C: supports clean imported `drqn_config` and noise-trained `trainer_config` payloads.
- C: exact original observation-only symmetric corruption; true rewards remain unchanged.
- C: probes use pre-action h_t at turns 4/8/16, with previous-turn corruption labels.
- C: 256 train/test episodes use separate RNG namespaces; overlap is rejected.
- C: train-only normalization, unpenalized intercept, fixed L2 ridge, NumPy only.
- Frozen model weights are checked before/after B/C rollouts; input file hashes are
  checked across repeated loads and again before any output is written.

## Statistical and interpretation details
- Paired hierarchical bootstrap resamples seeds and paired episodes; Student-t uses seed means.
- Conditional recovery/switch endpoints pool event numerators/denominators within seed;
  bootstrap recomputes ratios, then averages seed estimates with equal seed weights.
- No eligible events => undefined endpoint (blank CSV/null JSON), never a fabricated zero.
- Undefined seed estimates invalidate Student-t intervals; bootstrap valid counts are exported.
- Probe accuracy contrasts resample seeds; each seed contributes one disjoint-test accuracy.
- C exports per-seed probe scores and conditional-event denominators.
- Equilibrium switch states are HighEq / LowEq / non-equilibrium; all transitions after
  first mutual equilibrium are eligible. Departures and reentries count as switches.
- Self-play cyclic seed pairing shares checkpoints: seed-based CIs/bootstrap are descriptive,
  not a claim of ten fully independent policy-pair draws.
- Linear probes are diagnostic, not causal; clean deterministic rollouts can repeat histories
  despite separate episode RNG seeds. Error/recovery endpoints retain right-censored episodes.

## Verification
- Focused unittest: **11 tests PASS** (mask boundary, weight invariance, exact evaluator parity,
  role classification/switching, recovery math, separable/random/imbalanced probes,
  corruption-label timing, hash rejection, RNG split rejection, atomic failure handling).
- Synthetic integration executes all three real audit paths with temporary synthetic fits;
  all eight CSVs, manifest and summary are created in a temporary directory.
- Full repository unittest discovery: **98 tests PASS** (140.975 s); final focused rerun:
  **11 tests PASS** (1.390 s), including the last metadata/validation changes.
- No production evaluation, retraining, `results/` writes or git commit performed.
- Scope checker detects Lead/concurrent changes outside this task, already present or appearing
  during execution (board/task briefs and TASK-022 implementation); these were not modified.

## Lead execution after adoption
```bash
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=src .venv/bin/python -m mamrl.study_forensic_audit --config configs/forensic_audit.json
```
