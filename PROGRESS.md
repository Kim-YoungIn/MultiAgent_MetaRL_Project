# Progress Snapshot — 2026-11-28 (Post-P3, U4, U2-Matched, Exp 3B N=10 & D-031)

## Status & Deadlines
- **Goal:** Unbiased empirical study of how meta-learning affects exploration & fast adaptation in multi-agent repeated games.
- **Deadlines:** 2026-12-17 (5-min video + 3 quiz questions) · 2026-12-20 (5-page NeurIPS report + <5 MB code zip + slides).
- **Stage:** **Internal-Loop & External-Review Reinforcement 100% Complete (13 sealed studies, 83/83 unit tests).** Next major phase: **`U3` rigorous bilevel / higher-order (double) meta-gradient**.

## Verified Evidence Map (5-Stage Causal Funnel, N=5–10 Seeds)
- **Stage 1 (Availability — Gate-0, Exp 5A-v2):** Exact rational Gate-0 across `R0/R1/R3`, `Stage-Lock`, and `Ordinal F1/F2/F3`; PBVI `d=0.6` (`VoI >= +7.20`); Diag 1D (`70 iters = 215,040`) confirms `structural_model_mb` unlocks Tier 3 (`84.87` mean / `120.63` median, `95%` confirm).
- **Stage 2 & 4 (Acquisition & Utilization — Exp 1, 4B-P2, 6A, P3+R3 N=10):**
  - **`P3` & `R3 N=10` (`results/p3_u4_r3/`):** Exact `691.2k` `rl2_ppo_691k` collapses `10/10` seeds to `all-S (+4.80)` (`-12.36` vs `drqn_aux_yr`, `0/10` `SUPPORTED_NEG`), closing budget-asymmetry caveat. At `N=10`, `drqn_aux_yr (17.16)` beats `drqn_vanilla (14.20)` with **BOTH boot & Student-t 95% CI > 0 (`+2.96`, `t-CI [+0.42, +5.50]`, `SUPPORTED_POS`)** and beats `masked` (`+2.29`, `9/10`, `t-CI [+1.21, +3.38]`).
  - **`Stage-Lock` (`P2`) & `6A`:** Bug-fixed `Stage-Lock` hits `78.5–81.9` (`5/5`, `aux_yr − masked = +15.03`); zero-probe `F1` hits `23.95` (`71.5%` Bayes-Opt, `+14.35` over blind, reset drops `-14.98`).
- **Stage 3 (Representation — Exp 3B N=10 + Full D-031, 6B-U1):**
  - **`Exp 3B N=10` (`results/exp3b_d031_n10/`):** `EquivariantDRQN (14.3k)` beats `onehot_s128_aug (55.3k, 3.9× params + S4 aug)`, `masked`, `prior_only`, `ucb_vs_ucb`, `q_vs_q` on **`10/10` seeds vs UCB across all 4 suites** (`unseen_family` `+5.27` focal `t-CI [+4.52, +6.02]` / `+11.04` welfare). **Honest symmetry-breaking reversal:** on `unseen_family × self_xseed`, `equiv (14.42)` loses to `onehot_s128_aug (25.87, -11.45, 1/10, SUPPORTED_NEG)` & `ucb_vs_ucb (22.66, -8.25, 1/10)`.
  - **Full `D-031` Factorial:** Cleanly separates **distribution alignment** (`pairA − pairB`: `+18.12` vs UCB / `+26.80` `self_xseed`, `5/5`), **pure matched-exposure diversity** (`n4_b2 − avg(pairA_b1, pairB_b1)`: **positive on ALL 4 suites & both opponents**, `+4.38..+10.47` welfare, `SUPPORTED_POS`), and **narrow-pair overfitting** (`pairA b2−b1 = -4.20` on `unseen_params`, `0/5`).
  - **`6B (U1)`:** Mixing `F1+F2+F3` causes `34.6%` cross-family gradient conflict; 1st-order local cosine/dyn gates fail (`gate_js=0.0035`, `uniform` beats `dyn_gate` by `+9.93/+9.57`).
- **Stage 5 (Generalization & Robustness — U4 Noise-Matched, U2 Online-Learner Matched):**
  - **`U4` (`results/p3_u4_r3/`):** Noise-matched training (`d ∈ {0.0, 0.3}`) keeps clean parity (`-0.065`, `RESOLVED_NULL`), gains `+12.46` at `d=0.3` and **`+20.53` on held-out `d=0.6` (`-15.46 → +5.07`, beating `shifted_bayes_ref` by `+2.36`, `5/5`)**. Causal `eval_mask_r_only` crashes `noise_mt` by **`-19.17` (`5/5`)** vs `+0.65` on clean-trained — direct proof of learned reward cross-checking!
  - **`U2` (`results/exp6c_matched/`):** Matched online-learner training beats `fixed_dp_fallback` (`+9.23` F1 / `+15.82` F3, `5/5`), `arm_ucb` avg (`+14.39` F1 / `+4.60` F3, `5/5`), and transfers to **unseen `Expected SARSA`** (`+32.50/+11.44` F1, `+14.54/+16.19` F3 vs `fixed_dp`/`arm_ucb`, `5/5`); honest caveats: `F3` symmetric `arm_ucb×arm_ucb` co-escalates (`114.80` vs `57.60`), `F1` vs `arm_ucb` `masked` (`39.64`) > `aux_yr` (`18.80`), and F1 SARSA has 4 actions vs Q's 2.

## Next Actionable Step
1. Commit consolidated internal-loop & External Review reinforcement milestone (`P3`, `U4`, `R3 N=10`, `U2 Matched+SARSA`, `Exp 3B N=10 + D-031`; check `< 5 MB` zip), then design & launch **`U3` (rigorous bilevel / higher-order double meta-gradient)**.
