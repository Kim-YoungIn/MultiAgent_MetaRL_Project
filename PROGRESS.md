# Progress Snapshot — 2026-11-28 (Post-U3-A Rigorous Bilevel Auxiliary Discovery)

## Status & Deadlines
- **Goal:** Unbiased empirical study of how meta-learning affects exploration & fast adaptation in multi-agent repeated games.
- **Deadlines:** 2026-12-17 (5-min video + 3 quiz questions) · 2026-12-20 (5-page NeurIPS report + <5 MB code zip + slides).
- **Stage:** **14 Sealed Studies Complete (89/89 unit tests PASS).** `U3-A` (true higher-order bilevel auxiliary discovery) COMPLETE; next: commit `U3-A` & launch **`U3-B` (2nd-order MAML vs FOMAML vs In-Context DRQN)**.

## Verified Evidence Map (5-Stage Causal Funnel, N=5–10 Seeds)
- **Stage 1 (Availability — Gate-0, Exp 5A-v2):** Exact rational Gate-0 across `R0/R1/R3`, `Stage-Lock`, and `Ordinal F1/F2/F3`; PBVI `d=0.6` (`VoI >= +7.20`); Diag 1D confirms `structural_model_mb` unlocks Tier 3 (`84.87` mean / `120.63` median).
- **Stage 2 & 4 (Acquisition & Utilization — Exp 1, 4B-P2, 6A, P3+R3 N=10):** Exact `691.2k` `rl2_ppo_691k` collapses `10/10` (`-12.36` vs `drqn_aux_yr`); `R3 N=10` resolves `aux_yr − vanilla` (`+2.96`, `t-CI [+0.42, +5.50]`). Bug-fixed `Stage-Lock` hits `78.5–81.9` (`aux_yr − masked = +15.03`); zero-probe `F1` hits `23.95` (`71.5%` Bayes-Opt).
- **Stage 3 (Representation — Exp 3B N=10 + D-031, 6B, `U3-A` Bilevel):**
  - **`Exp 3B N=10` + `D-031`:** `EquivariantDRQN` beats all baselines `10/10` vs UCB across all 4 suites, with an honest symmetry-breaking reversal on `unseen_family × self_xseed` (`-11.45` vs `onehot_s128_aug`, `1/10`). Full `D-031` separates alignment (`+18.12/+26.80`), pure matched-exposure diversity (`+4.38..+10.47` across ALL 4 suites), and narrow-pair overfitting (`-4.20`).
  - **`U3-A` True Higher-Order Bilevel (`results/u3_bilevel_aux/`, float64 FD verified `<= 4.41e-6`, active HVP `1.63e-4`):**
    - **`R3+Distractor`:** `bilevel_global_m1` (`15.63`, `5/5` `rule_id=1.0`, **`w_y=94.8%`**, **`noise=2.55%`**) beats 1st-order `drqn_aux_discovery` (`+3.14`, **both boot & t-CI `[+0.26, +6.01]` > 0**, `4/5+1t`) and `aux_yr` (`+2.46`).
    - **`Exp 6B (F1+F2+F3)`:** `bilevel_global_m1` cuts noise `26.9% → 9.42%`; `bilevel_dyn_m1` cuts noise `23.7% → 12.67%`, lifts cross-family specialization **`13×`** (`gate_js 0.0035 → 0.0449/0.0469`, up-weighting `pred_opp_action` on F2 vs `pred_partner_shift` on F1/F3), beats 1st-order `dyn_gate` on F1 (`+7.59/+9.43`, `SUPPORTED_POS`), and matches `uniform` on `avg_3fam` (`28.70` vs `29.33`, `INCONCLUSIVE`).
    - **Critical Pathology of `M=2` HVP & Outer TD Mismatch:** Adding 2nd-order HVP (`bilevel_global_m2`) halves `outer_grad_snr` (`0.175→0.100` R3, `0.095→0.062` 6B), re-inflates noise weights (`44.9%` R3 / `24.5%` 6B), and hurts F2 (`-8.22/-11.01`, `SUPPORTED_NEG`). `val_td_return_corr = +0.71..+0.86` directly exposes off-policy moving-target TD scale mismatch with long-horizon return.
- **Stage 5 (Generalization — U4 Noise-Matched, U2 Matched+SARSA):** `U4` recovers `+20.53` at held-out `d=0.6` (`-15.46→+5.07`); causal `eval_mask_r_only` drops `-19.17` (`5/5`), proving learned reward cross-checking. `U2` matched learners beat `fixed_dp`/`arm_ucb` and transfer to unseen `Expected SARSA` (`5/5` on F1 & F3).

## Next Actionable Step
1. Commit `U3-A` (`results/u3_bilevel_aux/`), inspect `handoff/reviews/external_MAMRL_2026-11-28_8266bae.md` if desired, and proceed to **Track 2 (`U3-B`: 2nd-order MAML vs FOMAML vs In-Context DRQN)**.
