# TASK-018: Exp 3B Reinforcements — Full D-031 Factorial (`n2_b2` + Balanced 2-Family Subsets) & `N=10` Headline Seed Expansion

- **Task ID:** `TASK-018`
- **Assigned Role:** `experiment_worker`
- **Lead Agent:** `Antigravity-Gemini`
- **Status:** `IN_PROGRESS`

## Allowed Write Paths
- `src/mamrl/study_exp3b_d031_n10.py`
- `configs/exp3b_d031_n10.json`
- `tests/test_exp3b_d031_n10.py`
- `handoff/reports/TASK-018_exp3b_d031_n10_impl.md`

## Protected Paths (DO NOT MODIFY)
- `AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, all existing files in `src/mamrl/`, `configs/`, `results/`.

## Objective
Build a clean, parallel, resumable study runner `src/mamrl/study_exp3b_d031_n10.py` + `configs/exp3b_d031_n10.json` + unit tests `tests/test_exp3b_d031_n10.py` implementing the two remaining External Review / `TASK-004` reinforcements for Exp 3B:

### Track A — `N=10` Headline Seed Expansion (`seeds = 1001..1010`)
1. Upgrade the flagship Exp 3B representation & feedback controls from `N=5` to `N=10` independent seeds (`1001..1010`, `df=9` Student-t 95% CI + 10k hierarchical paired bootstrap CI + `k/10` seed sign counts):
   - Conditions (`n_iters=300`, `warmup_iters=45`, matching `configs/exp3b_equivariant_semantic.json` & `configs/exp3b_controls.json` identically!):
     1. `equiv_aux_yr_n4_b1` (`arch="equivariant"`, `hidden_dim=32`, `aux_mode="yr"`, `feedback="full"`, `augment=False`)
     2. `onehot_aux_yr_s128_aug` (`arch="onehot"`, `hidden_dim=128`, `aux_mode="yr"`, `feedback="full"`, `augment=True`)
     3. `equiv_aux_yr_masked` (`arch="equivariant"`, `hidden_dim=32`, `aux_mode="yr"`, `feedback="masked"`, `augment=False`)
     4. `equiv_prior_only` (`arch="equivariant"`, `hidden_dim=32`, `aux_mode="none"`, `feedback="prior"`, `augment=False`)
   - For seeds `1001..1005`: load existing checkpoints automatically from `runs/exp3b_equivariant_semantic/fits/` (`equiv_aux_yr_n4_b1`) and `runs/exp3b_controls/fits/` (`onehot_aux_yr_s128_aug`, `equiv_aux_yr_masked`, `equiv_prior_only`) when present; train if missing.
   - For seeds `1006..1010`: train all 4 conditions (`20` new fits) using the exact training loop and hyperparameters of `mamrl.study_exp3b_controls`.
2. Evaluate across all 4 suites (`in_dist`, `unseen_perm`, `unseen_params`, `unseen_family`) vs `ucb`, `q_learner`, and `self_xseed` (cyclic seed pairing `s -> s_next` across the 10 seeds), plus `ucb_vs_ucb` and `q_vs_q` baselines (`n_eval_episodes=512`, `eval_seed_base=99000`), logging focal return, opponent return, welfare, `mutual_eq_rate_late`, `trap_rate`, `rep_early`, `rep_late`, and `early_auc`!

### Track B — Full D-031 Factorial (`Exposure Dilution vs. Distribution Alignment`, `seeds = 1001..1005`)
1. Complete the balanced `2x2x2` factorial over semantic family subsets × budget using `EquivariantDRQN` (`aux_mode="yr"`, `hidden_dim=32`, `warmup_iters=45`):
   - **Pair A** (`stag_hunt`, `dilemma_tempt`):
     - `equiv_n2_pairA_b1` (`300 iters` — reuse existing `runs/exp3b_equivariant_semantic/fits/equiv_aux_yr_n2_b1_seed<S>/checkpoint.pt` when present!)
     - `equiv_n2_pairA_b2` (`600 iters` — **NEW**, 5 fits)
   - **Pair B** (`chicken_anticoord`, `cyclic_rps` — complementary 2-family subset!):
     - `equiv_n2_pairB_b1` (`300 iters` — **NEW**, 5 fits)
     - `equiv_n2_pairB_b2` (`600 iters` — **NEW**, 5 fits)
   - **All 4 Families** (`stag_hunt`, `dilemma_tempt`, `chicken_anticoord`, `cyclic_rps`):
     - `equiv_n4_b1` (`300 iters` — reuse existing `equiv_aux_yr_n4_b1`)
     - `equiv_n4_b2` (`600 iters` — reuse existing `equiv_aux_yr_n4_b2`)
   - IMPORTANT: Implement a clean local environment subclass/wrapper in `src/mamrl/study_exp3b_d031_n10.py` (inheriting from `VectorizedSemanticGameEnv` or sampling exclusively from `CANONICAL_TRAIN_FAMILIES[k]` for the specified family names + exact same `TRAIN_PERMS` from `mamrl.envs.semantic_games`) WITHOUT modifying `src/mamrl/envs/semantic_games.py`! Verify in unit tests that `pairB` ONLY samples `chicken_anticoord` and `cyclic_rps` and NEVER overlaps held-out test permutations or `unseen_family`!
2. Compute explicit causal decomposition contrasts across all 4 suites (vs `ucb` & `self_xseed` welfare & focal return), with 10k bootstrap CI + Student-t 95% CI + `k/5` seed counts:
   - **Pure Exposure Effects:** `pairA_b2 - pairA_b1`, `pairB_b2 - pairB_b1`, `n4_b2 - n4_b1`
   - **Pure Distribution-Alignment Effects:** `pairA_b1 - pairB_b1`, `pairA_b2 - pairB_b2`
   - **Pure Diversity at Matched Per-Family Exposure:** `n4_b2 - pairA_b1`, `n4_b2 - pairB_b1`, `n4_b2 - avg(pairA_b1, pairB_b1)` (paired per seed!)
   - **Fixed-Budget Diversity:** `n4_b1 - pairA_b1`, `n4_b1 - pairB_b1`, `n4_b1 - avg(pairA_b1, pairB_b1)`.

## Required Outputs & Engineering Standards
- Resumable fits under `runs/exp3b_d031_n10/fits/` with `checkpoint.pt`, `receipt.json`, `train_curve.csv`.
- `ProcessPoolExecutor` parallelism controlled by `--workers` / config `workers` (default `6`).
- Mirror compact outputs (`manifest.json`, `summary.json`, `tables/*.csv`) into `results_dir` (`results/exp3b_d031_n10`) ONLY when `results_dir` is non-empty!
- Required CSV tables under `tables/`:
  1. `n10_headline_matchups.csv`
  2. `n10_headline_contrasts.csv`
  3. `d031_factorial_matchups.csv`
  4. `d031_factorial_contrasts.csv`
- CLI: `PYTHONPATH=src .venv/bin/python -m mamrl.study_exp3b_d031_n10 --config configs/exp3b_d031_n10.json --workers 6`
- Unit tests (`tests/test_exp3b_d031_n10.py`): verify (1) `pairA` vs `pairB` subset env strictly isolates the 2 designated families and has zero overlap with held-out perms/families, (2) `N=10` t-CI uses exact `df=9` critical value, (3) tiny smoke run (`n_iters_b1=3`, `n_iters_b2=6`, `warmup_iters=1`, `n_eval_episodes=16`, `seeds_n10=[1001,1002,1003]`, `seeds_d031=[1001,1002]`, `workers=1`, `existing_exp3b_dir=""`, `existing_controls_dir=""`, `results_dir=""`, using `tmp_path`) writes all 4 CSVs with valid finite metrics.
- Run ONLY `tests/test_exp3b_d031_n10.py` with `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp3b_d031_n10.py`. Do NOT run the full 35-fit study (Lead will run it).
- Deliver concise report (`<= 100` lines) to `handoff/reports/TASK-018_exp3b_d031_n10_impl.md`.
