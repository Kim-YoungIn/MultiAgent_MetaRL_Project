# Progress Snapshot — 2026-11-29 (19 Sealed Studies Complete — Candidate 2 & Review Reinforcements Sealed)

## Status & Deadlines
- **Goal:** Joint empirical inquiry with `memory-MARL` teammate: *What must Meta-RL learn to adapt to unseen tasks, and when does prior knowledge help vs hinder new experience?*
- **Deadlines:** 2026-12-17 (5-min video + 3 quiz questions) · 2026-12-20 (5-page NeurIPS report + <5 MB code zip + slides).
- **Stage:** **19 Sealed Studies Complete (`study_equiv_maml_ablation` + `study_review_reinforcements` sealed; full test suite verified).** Ready to commit and align with teammate (`memory-MARL`).

## Verified Evidence Map (3-Dim Framework: Functional · Representational · Computational)
- **Functional — Acquisition, Utilization & Layer 2 Swap (`forensic_audit`, `forced_bridge`, `review_reinforcements`):**
  - **Layer 2 `R3` 5×5 Swap (`N=10`):** Holding `oracle_dp` collector fixed, `aux_yr` beats `vanilla` by **`+3.16` (`t-CI [+0.15,+6.17]`)** vs only `+0.47` collector difference — **`~87%` of `Aux(y,r)` gain is utilization/representation**, while `rl2_ppo_691k` stays `0.0%` match across ALL collectors (`gap=14.52`).
  - **Layer 2 `Exp 6A F3` 4×4 Swap (`N=5`):** Giving `aux_yr` an 8-turn `masked`/`prior_only` opening lifts `aux_yr` to **`27.88/27.94` (highest in matrix!)**, showing early feedback hurts `F3` via both opening collection and exploitation.
  - **Same-Replay `Exp 4` (`215,040` transitions, identical SHA-256 buffer 5/5 seeds):** `410–454` Tier-3 events & `8/8` covered in every buffer; `StructuralPlanner` extracts **`114.42`** (3/5 exact `120.625`) vs offline `drqn_vanilla/aux_yr` **`12.80` (5/5)**.
- **Functional — Calibration & Prior vs Adaptation (`U4`, `U2`, `review_reinforcements`):** `U4` lifts post-wrong-exploit switch `7.6%→33.7%` (`r`-mask `-30.7%p`). `F1×SARSA` is `94.0%` prior-achievable (`60.16/63.99`) yet `memory_lift=+43.50`, whereas `F3×SARSA` shows genuine `adapt_lift=+9.67/+20.30` (`aux_yr`/`masked`).
- **Representational — 2×2 Dissection & Symmetry Breaking (`Exp 3B`, `forced_bridge`, `equiv_maml_ablation`):**
  - **2×2 Dissection (`460.8k` transitions, `N=5`):** **Factored Per-Action Slot Memory (`slot_unshared_pool_aug − onehot_s128_aug`)** drives the bulk of generalization (`+1.50/+1.71/+2.53/+5.90` vs UCB, **`5/5` `SUPPORTED_POS` on all 4 suites**)! Exact weight-sharing (`equiv_shared_pool`) adds `+1.19/+1.15` (`5/5`) on `in_dist`/`unseen_perm` at `4×` fewer params (`14.3k vs 57.2k`), **but creates a `-10.07` `dual_eq_battle` self-play trap** (`19.39` vs `slot_unshared_pool_aug` **`29.46`, `90.2%` mutual eq, `5/5`**!).
  - **`forced_bridge`:** 1-turn `HighEq` cue lifts `Equiv×Equiv` `14.42→48.64` (`10/10`); `independent_partner_labels` collapses `OneHot` `25.87→6.93` and flips ranking to `Equiv +15.62` (`10/10`); `stag_to_chicken` Nash transition (`λ=12/43..8/17`) collapses `pairA` (`6.88`) while `equiv_n4` surges (`33.38`).
- **Computational — 2nd-Order Bilevel & MAML × Equivariance (`U3-A`, `U3-B`, `equiv_maml_ablation`):**
  - **Candidate 2 (`Equiv-MAML2`, float64 FD `3.60e-10`):** Exact $S_4$ parameter sharing **prevents inner-loop SGD from breaking self-play symmetry** (`equiv_maml2` flat `12.88→12.85`, `-0.03`), whereas **`onehot_maml2` breaks symmetry in ONE shot (`9.19→25.99→26.58`, `+17.39`, `0/5` `SUPPORTED_NEG` for `equiv_maml2 − onehot_maml2`)**!

## Next Actionable Step
1. Commit `study_equiv_maml_ablation` + `study_review_reinforcements` (verify `<5 MB` zip), share updated `JOINT_TEAM_RESEARCH_BRIEFING.md` with teammate (`memory-MARL`), and enter joint NeurIPS report / figure / slide production.
