# Progress Snapshot — 2026-11-28 (All 16 Sealed Studies Complete — Ready for Freeze & Paper/Video)

## Status & Deadlines
- **Goal:** Unbiased empirical study of how meta-learning affects exploration & fast adaptation in multi-agent repeated games.
- **Deadlines:** 2026-12-17 (5-min video + 3 quiz questions) · 2026-12-20 (5-page NeurIPS report + <5 MB code zip + slides).
- **Stage:** **Experimental Program Complete (16 sealed studies, 108/108 unit tests PASS).** Ready to commit `Forensic Audit` + `U3-B`, freeze results, and begin figures / 5-page NeurIPS report / 5-min video.

## Verified Evidence Map (5-Stage Causal Funnel + Higher-Order Meta-Gradients)
- **Stage 1 (Availability — Gate-0, Exp 5A-v2):** Exact rational Gate-0 across `R0/R1/R3`, `Stage-Lock`, `Ordinal F1/F2/F3`; PBVI `d=0.6` (`VoI >= +7.20`); Diag 1D confirms `structural_model_mb` unlocks Tier 3 (`84.87` mean / `120.63` median).
- **Stage 2 & 4 (Acquisition & Utilization — Exp 1, 4B-P2, 6A, P3+R3 N=10, Forensic Audit B):** Exact `691.2k` `rl2_ppo_691k` collapses `10/10` (`-12.36`); `R3 N=10` resolves `aux_yr − vanilla` (`+2.96`, `t-CI [+0.42, +5.50]`). Bug-fixed `Stage-Lock` hits `78.5–81.9` (`aux_yr − masked = +15.03`). **Forensic Audit B (`results/forensic_audit/`):** same-checkpoint `eval_mask_early_k8` crashes `F1_fixed` (`-17.39`, `5/5`, `η: +60.1%→-12.7%`) and `F1_sarsa` (`-2.36`, `5/5`; reset `-43.56`), yet **improves `F3`** on the exact same checkpoint (`F3_sarsa vanilla`: `41.46→55.10`, `+13.64`, `5/5`, `t-CI [+6.84, +20.45]`) — direct causal proof of strategic-ignorance anti-overreaction!
- **Stage 3 (Representation — Exp 3B N=10 + D-031, Forensic Audit A, 6B, `U3-A`):**
  - **`Exp 3B` + Forensic Audit A:** `EquivariantDRQN` wins `10/10` vs UCB across all 4 suites, with `self_xseed` reversal (`-11.45` on `dual_eq_battle`, `1/10`) now **mechanistically proven**: exact `25.5%` turn-1 symmetry collision (vs `40.0%` OneHot focal bias) drives `73.1%` early miscoordination (vs `24.4%`), `9.00`-turn eq latency (vs `3.32`), and `31.5%` late miscoordination (vs `7.8%`). Full `D-031` separates alignment (`+18.12/+26.80`), pure diversity (`+4.38..+10.47` all 4 suites), and narrow overfitting (`-4.20`).
  - **`U3-A` Bilevel Aux (`results/u3_bilevel_aux/`, FD `<= 4.41e-6`):** `M=1` beats 1st-order cosine on `R3` (`+3.14`, `t-CI [+0.26, +6.01]`, `w_y=94.8%`, `noise=2.55%`), cuts `6B` noise `23.7%→12.7%`, lifts family `gate_js` `13×` (`0.0035→0.0469`), and beats 1st-order `dyn_gate` on `F1` (`+7.59/+9.43`); `M=2` HVP halves `outer_grad_snr` and leaks noise due to moving-target TD scale mismatch (`val_td_return_corr = +0.71..+0.86`).
- **Stage 5 (Generalization & Weight Adaptation — U4 + Forensic Audit C, U2, `U3-B` MAML):**
  - **`U4` + Audit C:** Noise-matched training recovers `+20.53` at held-out `d=0.6`, lifting `post_wrong_switch_rate` `7.6%→33.7%` (`+26.0%p`, `5/5`); masking `r_t` destroys switching (`33.7%→3.0%`, `5/5`); disjoint GRU linear probe reaches `74.3%` vs `54.8%` at `t=16`. `U2` matched learners transfer to unseen SARSA (`5/5` F1/F3).
  - **`U3-B` 2nd-Order MAML vs In-Context (`results/u3b_maml_vs_incontext/`, FD `5.00e-10`):** On `semantic_fewshot`, `maml2` shows classic steep adaptation (`+1.19` `unseen_perm` / `+0.91` `unseen_family` — `4×–9.5×` steeper than `fomaml`/`online_ft`, winning `5/5` seeds at `K=8` on `unseen_family`, `INCONCLUSIVE` by CI), yet **cannot substitute for structural equivariance** (`4.41` vs `Equiv 15.19` / `UCB 17.21`); on `R3` (`240` outer steps), all neural methods collapse to safe `+4.80`.

## Next Actionable Step
1. Commit `Forensic Audit` + `U3-B`, confirm final `< 5 MB` archive, and begin **Phase 3: Publication Figures, 5-Page NeurIPS Report & 5-Min Video/Quiz Prep** (deadlines: Dec 17 / Dec 20).
