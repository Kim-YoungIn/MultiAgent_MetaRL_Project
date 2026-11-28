# Task Brief: `TASK-021` — Zero-Retrain Forensic Audit Bundle (External Review `8266bae` #2, #3, #4, #5)

- **Task ID:** `TASK-021`
- **Assigned Agent:** `Codex CLI`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`
- **Priority:** `HIGH`

## Objective
Implement a strictly **zero-retrain** forensic audit runner (`src/mamrl/study_forensic_audit.py`, `configs/forensic_audit.json`, `tests/test_forensic_audit.py`) that loads ONLY existing verified checkpoints from `runs/` (ZERO retraining!) and directly resolves the 4 highest-priority mechanistic gaps raised in `handoff/reviews/external_MAMRL_2026-11-28_8266bae.md` (§5.4, §7.2, §17.2, §23.1–23.2, §27.1–27.2, §29 #2–#5):

### Audit A — `Exp 3B dual_eq_battle` Self-Play Reversal Forensics (Review #5, `N=10` seeds `1001..1010`)
- Inspect & load verified 10-seed checkpoints from `runs/exp3b_d031_n10/fits/` (match exact filenames in `runs/exp3b_d031_n10/fits/`, checking `receipt.json` `checkpoint_sha256` where present) for `equiv_aux_yr_n4_b1` (or the exact `N=10` headline equiv arm name — inspect `configs/exp3b_d031_n10.json` and `runs/exp3b_d031_n10/fits/`!) and `onehot_aux_yr_s128_aug`.
- Evaluate on `unseen_family` (`dual_eq_battle`, `T=24`, 8 held-out permutations, exact paired protocol from `study_exp3b_d031_n10.py`) across 5 matchups:
  `equiv_vs_self_xseed`, `onehot_s128_aug_vs_self_xseed`, `equiv_vs_ucb`, `onehot_s128_aug_vs_ucb`, `ucb_vs_ucb`.
- Using ground-truth semantic roles of `dual_eq_battle` strictly for **post-hoc auditing** (`0=Safe +0.2`, `1=HighEq +1.1`, `2=LowEq +0.8`, `3=Trap -0.9/-1.1` mapped via each game's permutation), record per-matchup:
  - `welfare_mean`, `welfare_median`, `focal_mean`, `opp_mean`, `t_ci_low`, `t_ci_high`,
  - `high_eq_rate_early` (turns `1..8`), `high_eq_rate_late` (turns `9..24`),
  - `low_eq_rate_early`, `low_eq_rate_late`,
  - `mutual_safe_rate_early`, `mutual_safe_rate_late`,
  - `miscoord_rate_early`, `miscoord_rate_late` (neither mutual high/low eq nor safe nor trap — i.e., asymmetric role mismatch!),
  - `trap_any_rate_early`, `trap_any_rate_late` (at least one player plays Trap role `3`),
  - `eq_switch_rate` (fraction of consecutive turns `t -> t+1` where pair changes joint-equilibrium state after first reaching any mutual eq `{HighEq, LowEq}`),
  - `time_to_first_mutual_eq` (mean among reached episodes) and `never_reached_eq_rate` (right-censored fraction),
  - `turn1_same_role_rate` and `turn1_high_eq_rate` (direct symmetry-collision diagnostic!).
- Also export turn-by-turn curves (`turn 1..24`: `mean_welfare`, `high_eq_rate`, `low_eq_rate`, `miscoord_rate`, `trap_any_rate`) and paired contrasts (`equiv_vs_self_xseed − onehot_s128_aug_vs_self_xseed`, `equiv_vs_ucb − onehot_s128_aug_vs_ucb`, `equiv_vs_self_xseed − ucb_vs_ucb`) with 10k hierarchical bootstrap + Student-t 95% CI + `k/10` sign counts.

### Audit B — `Exp 6` Same-Checkpoint Early-Mask + Prior-vs-Adaptation Turn Curves (Review #2 & #4, `N=5` seeds `1001..1005`)
- Load verified 5-seed checkpoints:
  1. Fixed-opponent single-family (`runs/exp6_ordinal/fits/6a_<family>_<arm>_seed<S>/`): `trust_ladder` (`F1`) & `stag_escalation` (`F3`), arms `drqn_aux_yr`, `drqn_vanilla`, plus reference separately-trained `drqn_aux_yr_masked` & `drqn_prior_only`.
  2. Matched online-learner (`runs/exp6c_matched/fits/exp6c_<family>_<arm>_seed<S>/`): `trust_ladder` (`F1`) & `stag_escalation` (`F3`) evaluated against **unseen `Expected SARSA`** (using the exact evaluator from `study_exp6c_matched.py`!), arms `mt_drqn_aux_yr`, `mt_drqn_vanilla`, plus reference separately-trained `mt_drqn_aux_yr_masked` & `mt_drqn_prior_only`.
- On each `Full` checkpoint (`drqn_aux_yr`, `drqn_vanilla`, `mt_drqn_aux_yr`, `mt_drqn_vanilla`), run **3 SAME-CHECKPOINT deployment modes** on paired CRN episodes (`T=48`, `n_eval_episodes=512`):
  - `full`: normal full public feedback,
  - `eval_mask_early_k8`: **same checkpoint**, masking opponent action & focal reward for `t <= 8` (`mask_k=8`), revealing from `t > 8` onward (strictly matching `PublicEncoder(..., variant='masked', mask_k=8)`),
  - `eval_reset_mem`: **same checkpoint**, resetting GRU hidden state to `None` every turn.
- Compute paired contrasts: `full − eval_mask_early_k8`, `full − eval_reset_mem`, `full − separately_trained_masked`, `full − separately_trained_prior_only`, AND `eval_mask_early_k8 − separately_trained_masked` (directly separating online early-feedback dependence from training-time policy change!), with 10k bootstrap + Student-t 95% CI + `k/5` sign counts + Oracle VoI realization ratio $\eta = (J - J_{\text{blind}}^*) / (J_{\text{Bayes}}^* - J_{\text{blind}}^*)$ for fixed-opponent `F1`/`F3`.
- Export turn-by-turn reward & cumulative return curves (`turn 1..48`) for `full`, `eval_mask_early_k8`, `eval_reset_mem`, `separately_trained_masked`, and `separately_trained_prior_only` across `F1_fixed`, `F3_fixed`, `F1_unseen_sarsa`, `F3_unseen_sarsa`.

### Audit C — `U4 (d ∈ {0.0, 0.3, 0.6})` Post-Wrong-Exploit Recovery & Disjoint-Split GRU Linear Probe (Review #3, `N=5` seeds `1001..1005`)
- Load verified 5-seed checkpoints from `runs/p3_u4_r3/fits/`: `R3_drqn_aux_yr` (clean-trained, seeds `1001..1005`) and `U4_noise_mt_drqn_aux_yr` (or inspect exact dir names in `runs/p3_u4_r3/fits/`!).
- Evaluate at `d ∈ {0.0, 0.3, 0.6}` under both `full` and `eval_mask_r_only` (`n_eval_episodes=512`, `T=24`, exact symmetric channel from `study_p3_u4_r3.py`), measuring:
  - `mean_return`, `median`, `wrong_exploit_rate` (fraction of turns with `r == -2.0`), `episodes_with_wrong_exploit_rate`,
  - `post_wrong_switch_rate` (given `r_t == -2.0` and `t < T-1`, fraction where `a_{t+1} != a_t` — switching immediately after a `-2.0` error!),
  - `post_wrong_to_probe_or_safe_rate` (given `r_t == -2.0` and `t < T-1`, fraction where `a_{t+1} in {S, P, P0, P1}`),
  - `post_wrong_recovery_latency` (turns after first `-2.0` until first `+1.0` match or safe `S`, mean over recovered episodes + `post_wrong_recovery_rate`),
  - `post_wrong_remaining_return` (sum of rewards strictly after first `-2.0` turn, averaged over episodes with a `-2.0`).
- **Disjoint-Split GRU Linear Probe (Diagnostic Only):** For each seed and `d ∈ {0.0, 0.3, 0.6}` (`full` mode), collect 256 train + 256 strictly disjoint test episodes (different RNG seeds); at turns `t ∈ {4, 8, 16}`, fit a simple L2-regularized closed-form ridge classifier (pure NumPy, zero sklearn dependency!) on GRU hidden state `h_t` predicting:
  1. true hidden type `theta ∈ {0,1,2,3}` (`probe_theta_acc_t4`, `t8`, `t16`; chance `0.25`),
  2. binary corruption indicator `was_prev_y_corrupted ∈ {0, 1}` at `d ∈ {0.3, 0.6}` (`probe_corrupt_bal_acc_t4`, `t8`, `t16`; balanced accuracy across corrupted vs uncorrupted samples, chance `0.50`).
- Export paired contrasts (`noise_mt − clean` on `post_wrong_switch_rate`, `post_wrong_remaining_return`, `probe_theta_acc_t8`, and `noise_mt full − eval_mask_r_only` on `post_wrong_switch_rate` at `d=0.6`!).

## Output Contract
- CLI: `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m mamrl.study_forensic_audit --config configs/forensic_audit.json`
- Outputs under `results/forensic_audit/` (`manifest.json`, `summary.json`, and compact CSVs in `results/forensic_audit/tables/`):
  - `exp3b_dual_eq_forensics.csv`, `exp3b_dual_eq_contrasts.csv`, `exp3b_dual_eq_turns.csv`
  - `exp6_same_ckpt_mask_methods.csv`, `exp6_same_ckpt_mask_contrasts.csv`, `exp6_turn_curves.csv`
  - `u4_recovery_and_probe.csv`, `u4_recovery_contrasts.csv`
- All writes strictly atomic (`tmp -> replace`).

## Allowed Write Paths
- `src/mamrl/study_forensic_audit.py`
- `configs/forensic_audit.json`
- `tests/test_forensic_audit.py`
- `handoff/reports/TASK-021_forensic_audit_impl.md`

## Validation & Deliverable
- Write unit tests in `tests/test_forensic_audit.py` covering: (1) `dual_eq_battle` role/equilibrium/switch/miscoord classification exactness on synthetic trajectories, (2) `eval_mask_early_k8` strict `t <= 8` masking boundary + zero-retrain weight invariance, (3) `post_wrong_switch_rate` & disjoint ridge linear probe math on synthetic separable vs random features, (4) tiny synthetic end-to-end smoke producing all 8 CSVs into a temp dir.
- Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_forensic_audit.py -v` and confirm ALL PASS.
- Do **NOT** write to `results/` inside this worker task; the Lead Agent will run the production zero-retrain audit after reviewing your code and tests. Write a concise report (<= 120 lines) to `handoff/reports/TASK-021_forensic_audit_impl.md`.
