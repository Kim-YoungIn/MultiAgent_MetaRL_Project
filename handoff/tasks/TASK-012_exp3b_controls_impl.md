# TASK-012: Implement Exp 3B Representation & Feedback Controls (P1, 25 Fits) + Behavioral Logging

- **Task ID:** `TASK-012`
- **Assigned Role:** `experiment_worker` (`.codex/agents/experiment_worker.toml`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Implement a clean, standalone runner `src/mamrl/study_exp3b_controls.py` (+ `configs/exp3b_controls.json` + `tests/test_exp3b_controls.py`) for **P1 (Exp 3B Representation & Feedback Controls)** unanimously requested by Codex (`TASK-007`), Claude (`TASK-008`), and External Review (`§17.1`). Do NOT run the full 25-fit training yet (Lead will run it after verifying scope and tests).

Specific requirements:
1. **5 New Control Arms (5 seeds `1001..1005` each = 25 fits total, identical `n_sem_train=4`, `n_iters=350`, `warmup_iters=50`, `batch_episodes=64`, `horizon=24`, `gamma=1.0`, `lr=3e-3` budget to Exp 3B):**
   - `onehot_aux_yr_s128`: One-Hot `SymmetricRecurrentQNet` with `hidden_dim=128` (matching `EquivariantDRQN`'s `4*32=128` recurrent state scalars; log exact parameter counts of both models!).
   - `onehot_aux_yr_aug`: Original One-Hot `hidden_dim=64` trained with **consistent joint $S_4$ permutation augmentation** per episode/minibatch (apply a random permutation $\pi \in S_4$ consistently to self-action one-hots, opp-action one-hots, taken action indices `ta`, and opp-action prediction targets `topp`, keeping scalar reward/time unchanged!).
   - `onehot_aux_yr_s128_aug`: State-matched `hidden_dim=128` + consistent joint $S_4$ permutation augmentation.
   - `equiv_aux_yr_masked`: `EquivariantRecurrentQNet(hidden_dim=32)` with strict `step_t > 4` (`mask_k=4`) masking on feedback inputs AND auxiliary loss (`start_t = 4`, matching Exp 1/4B strict boundary!).
   - `equiv_prior_only`: `EquivariantRecurrentQNet(hidden_dim=32)` with zero feedback inputs at all turns and aux disabled.
2. **Unified Evaluation Harness Reusing Existing Sealed Checkpoints (`runs/exp3b_equivariant_semantic/fits/`) + Behavioral Logging:**
   - Load existing 5-seed sealed checkpoints for `equiv_aux_yr_n4_b1` and `onehot_aux_yr_n4_b1` (never modifying `results/exp3b_equivariant_semantic/`!) alongside the 5 new controls + `ucb` + `q_learner`.
   - Evaluate across all 4 suites (`in_dist`, `unseen_perm`, `unseen_params`, `unseen_family`) in matchups: `*_vs_ucb` (primary!), `*_vs_q_learner`, `*_vs_*_xseed` (secondary), plus `ucb_vs_ucb`.
   - **Add Behavioral Logging** missing from original Exp 3B: `rep_early_1_4`, `rep_late_13_24`, `mutual_eq_rate_late` (rate of hitting highest-payoff or secondary coordination cells), `safe_rate_late`, `trap_rate_all`, `p1_mean`, `p1_median`, `p1_iqr`, `welfare_mean`, `early_auc_1_4`, `late_auc_13_24`, `opp_mean`.
3. **Pre-Registered Primary Contrast & Statistical Guard:**
   - Primary contrast: `equiv_aux_yr_n4_b1` minus `onehot_aux_yr_s128_aug` on `p1_return` against fixed `ucb` in `unseen_family` (`dual_eq_battle`), plus full contrasts against `onehot_aux_yr_aug`, `onehot_aux_yr_s128`, `equiv_aux_yr_masked`, `equiv_prior_only`, and `ucb_vs_ucb`.
   - Report 10k hierarchical paired bootstrap CI + **seed-level 95% Student-t CI** + `seeds_positive/negative` + win/tie/loss!
4. **Unit Tests (`tests/test_exp3b_controls.py`):**
   - Verify $S_4$ permutation augmentation consistency (reward invariance, exact action/opp/obs permutation equivariance).
   - Verify strict `step_t > 4` masking on `EquivariantDRQN` token inputs.
   - Verify 1-seed, 2-iter end-to-end smoke test writes valid CSVs to a temporary directory.
   - Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_exp3b_controls.py -v`.

## Required Reading
- `AGENTS.md`, `PROGRESS.md`, `handoff/BOARD.md`
- `src/mamrl/study_exp3b.py`, `src/mamrl/agents/equivariant_drqn.py`, `src/mamrl/envs/semantic_games.py`, `configs/exp3b_equivariant_semantic.json`

## Allowed Write Paths
- `src/mamrl/study_exp3b_controls.py`
- `configs/exp3b_controls.json`
- `tests/test_exp3b_controls.py`
- `handoff/reports/TASK-012_exp3b_controls_impl.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, `src/mamrl/study_exp3b.py`, `src/mamrl/study_exp4b_compact.py`, sealed `results/`).

## Verification & Expected Report Output
1. Confirm `tests/test_exp3b_controls.py` passes completely.
2. Write a concise summary report (`<= 80` lines) with parameter counts, implemented controls, behavioral metrics, and test output to `handoff/reports/TASK-012_exp3b_controls_impl.md`.
3. Do NOT run full 25-fit training or `git commit`.
