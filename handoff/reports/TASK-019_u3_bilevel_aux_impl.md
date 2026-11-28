# TASK-019 — partial implementation, not ready for production

Status: **INCOMPLETE; do not launch the study**. These files are a proposal for Lead review.

Implemented a CPU functional adapter for R3 and ordinal auxiliary heads, fixed
Double-DQN targets, differentiable one- and two-step SGD with global norm clipping,
a separate global or dynamic meta gate, optional clipped Adam meta update, explicit
ordinal distractor draws, and a without-replacement episode-index split helper.
The config records the requested default hyperparameters. No training was run.

Float64 GRU finite differences (central eps=1e-6, relative L2 error):
- R3 global M=1: 2.88e-7.
- R3 global M=2: 9.54e-8; exact versus truncated gradient L2 difference 1.62784e-4.
- Ordinal dynamic M=1: 4.41e-6; gate parameters unchanged by virtual steps.
- Disjoint and same-batch index sampling and insufficient-replay rejection tested.

Validation: `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest
 tests/test_u3_bilevel_aux.py -v` passed 4 tests. Full unittest discovery also passed: 87 tests in 113.312 seconds.

Outstanding: integration into both training loops, balanced per-family replay,
checkpoint verification/import and fallback, atomic resume, full evaluation,
periodic probe and diagnostics, all five CSVs, hierarchical bootstrap and t-CIs,
manifest/summary/receipt/curve output, and the required end-to-end smoke test.
The split helper alone does not establish end-to-end non-leakage. The config is
not yet consumed by a study runner. Runtime cannot be estimated responsibly until
integration and a timed smoke run exist. `val_td_loss_after` currently denotes the
virtual inner-update loss, before the optional meta optimizer update, and must not
be interpreted as a post-meta-update measurement.
