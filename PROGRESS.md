# Progress Snapshot — 2026-11-29 (17 Sealed Studies Complete — `forced_bridge` Sealed)

## Status & Deadlines
- **Goal:** Joint empirical inquiry with `memory-MARL` teammate: *What must Meta-RL learn to adapt to unseen tasks, and when does prior knowledge help vs hinder new experience?*
- **Deadlines:** 2026-12-17 (5-min video + 3 quiz questions) · 2026-12-20 (5-page NeurIPS report + <5 MB code zip + slides).
- **Stage:** **17 Sealed Studies Complete (116/116 unit tests PASS).** Zero-retrain `study_forced_bridge` sealed; proceeding to Candidate 2 (`Equivariant + 2nd-Order MAML`) and remaining external-review reinforcements.

## Verified Evidence Map (5-Level Framework: L1 Habits → L2 Calibration → L3 Gating → L4 Relational Structure → L5 Meta-Optimization)
- **L1 & L3 (Suppression Paradox & Forced-Observation Bridge — `forensic_audit`, `forced_bridge`):**
  - **Forced Oracle Probe (`results/forced_bridge/`):** Even when exact Bayes probing (`k4_rule_id=100%`) is injected turns 1–4, `rl2_ppo_691k` stays `100%` stuck on safe `S` (`post_k4_match=0.0%`, `10/10` — exact twin of `memory-MARL`'s `0.35%` Forced Discovery!); `drqn_vanilla` stays at `77.0%` (`-0.08`), proving `Aux(y,r)` (`97.5%`) improves internal utilization, not just exploration.
  - **Suppression Paradox:** Same-checkpoint `eval_mask_early_k8` crashes `F1` (`-17.39`, `5/5`) yet **boosts `F3×SARSA vanilla` `+13.64` (`41.46→55.10`, `5/5`)** — direct multi-agent twin of `memory-MARL`'s `Memory OFF (11.5%→58.7%)`.
- **L2 (Channel Calibration & Non-Stationary Partners — `U4`, `U2`, `Audit C`):** `U4` recovers `+20.53` at held-out `d=0.6`, lifting post-wrong-exploit switch rate `7.6%→33.7%` (`r`-masking destroys it to `3.0%`, `-30.7%p`, `5/5`; GRU probe `74.3%`). `U2` matched learners transfer `5/5` to unseen SARSA on F1 & F3.
- **L4 (Relational Structure, Symmetry Breaking & Continuous Similarity $\lambda$ — `Exp 3B`, `forced_bridge`):**
  - `EquivariantDRQN` beats `3.9×` augmented `OneHot` `10/10` vs UCB across all 4 suites. On `dual_eq_battle` `self_xseed`: (a) **1 single `forced_turn1_high_eq_cue`** lifts `Equiv×Equiv` **`14.42→48.64` (`+34.23`, `10/10`, median `52.80` = 100% theoretical max!)**; (b) **`independent_partner_labels`** collapses `OneHot×OneHot` (`25.87→6.93`, `-18.94`, `0/10`) while lifting `Equiv×Equiv` (`14.42→22.55`, `+8.13`, `9/10`), **reversing ranking back to `Equiv +15.62` (`10/10`, `t-CI [+11.67, +19.57]`)**!
  - **Continuous $\lambda$-Sweep (`stag_to_chicken`):** Exact Nash transition at `λ=12/43..8/17`; narrow `pairA` beats `n4` before transition (`20.14 vs 12.12`) then collapses after (`6.88`), while `equiv_n4` surges to `33.38` (`+26.50` vs `pairA`, `+20.77` vs `onehot`, `5/5`).
- **L5 (2nd-Order Bilevel & MAML — `U3-A`, `U3-B`, float64 FD `<= 4.41e-6 / 5.00e-10`):** `U3-A M=1` beats 1st-order cosine on `R3` (`+3.14`, `w_y=94.8%`) & lifts `6B` family `gate_js` `13×`, while `M=2` HVP halves `outer_grad_snr` (`val_td_return_corr = +0.71..+0.86`). `U3-B MAML2` achieves `4–9.5×` steeper $K$-shot slope (`5/5` at `K=8` `unseen_family`) yet cannot substitute for L4 equivariance (`4.41` vs `15.19`).

## Next Actionable Step
1. Implement and seal Candidate 2 (`Equivariant + 2nd-Order MAML` + Equivariance mechanism ablation) and zero-retrain review reinforcements (Layer 2 cross-utilization matrix, F1/F3 turn trajectories, unified VoI $\eta$, same-replay Exp 4 check).
