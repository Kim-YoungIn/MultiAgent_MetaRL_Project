# TASK-027 — Independent Unbiased Results Audit of Stage 1 (`equiv_untie_maml`)

- **Task ID:** `TASK-027`
- **Assigned Role:** `results_analyst`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/reports/TASK-027_equiv_untie_analysis.md`

## Read-Only Reference Paths
- `AGENTS.md`, `handoff/BOARD.md`
- `results/equiv_untie_maml/tables/ablation_private_label_methods.csv`
- `results/equiv_untie_maml/tables/ablation_private_label_contrasts.csv`
- `results/equiv_untie_maml/tables/untie_maml_vs_ucb_methods.csv`
- `results/equiv_untie_maml/tables/untie_maml_vs_ucb_contrasts.csv`
- `results/equiv_untie_maml/tables/untie_maml_selfplay_methods.csv`
- `results/equiv_untie_maml/tables/untie_maml_selfplay_contrasts.csv`

## Objective

Independently audit all 6 sealed CSV tables in `results/equiv_untie_maml/tables/` with strict unbiased scientific integrity (`AGENTS.md` §3):
1. Summarize **Part A** (4 sealed 2x2 mechanism-ablation models under `baseline_shared_labels`, `independent_partner_labels`, and `forced_turn1_high_eq_cue`), flagging exact mean, median, sign counts, `t-CI`, and verdicts.
2. Summarize **Part B** (`equiv_untie_maml2`, `equiv_untie_head_maml2`, `equiv_maml2`, `slot_unshared_maml2`, `onehot_maml2`, `ucb_vs_ucb`) across:
   - `vs_ucb` (`unseen_perm`, `unseen_params`, `unseen_family` × `K ∈ {0,1,4,8}`),
   - `self_xseed` under `baseline_shared_labels` vs `independent_partner_labels` (`K ∈ {0,1,4,8}`) and `forced_turn1_high_eq_cue` (`K=0`),
   - mechanism metrics (`slot_gru_divergence`, `slot_head_divergence`, `param_delta_l2`, `support_action_coverage`).
3. Explicitly separate **what is statistically supported**, **what is directional/INCONCLUSIVE**, and **where `equiv_untie_maml2` / `equiv_untie_head_maml2` fail or degrade** (e.g., `K=4,8` under `independent_partner_labels`, gap vs `onehot_maml2` under shared labels, gap vs `ucb_vs_ucb`, cyclic cross-seed descriptive CI caveat).
4. State a disciplined, non-overclaimed 3-bullet scientific conclusion suitable for a NeurIPS report.

Keep `handoff/reports/TASK-027_equiv_untie_analysis.md` concise (`<= 120` lines).
