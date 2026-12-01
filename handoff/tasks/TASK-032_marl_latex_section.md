# TASK-032 — Publication-Ready Multi-Agent LaTeX Section, Figures, BibTeX & Verification

- **Task ID:** `TASK-032`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/marl_section/section.tex`
- `handoff/marl_section/references_ma.bib`
- `handoff/marl_section/reference_map_ma.md`
- `handoff/marl_section/figures/fig_exploration_utilization.pdf`
- `handoff/marl_section/figures/fig_symmetry_untie.pdf`
- `scripts/plot_marl_section.py`
- `tests/test_marl_section.py`
- `handoff/reports/TASK-032_marl_section_delivery.md`

## Objective
Produce a **publication-ready, self-contained Multi-Agent Meta-RL LaTeX section** (NOT a rough draft) that slots directly beside the teammate's completed 2-page single-agent section (`handoff/peer_concurrent/section.tex`, `handoff/peer_concurrent/reference_map.md`, `handoff/peer_concurrent/outcomes.pdf`) inside a 5-page NeurIPS 2023 team report.

## Required Inputs to Inspect (Read-Only)
- Teammate's finished style/format reference: `handoff/peer_concurrent/section.tex` and `handoff/peer_concurrent/reference_map.md`
- Team bibliography: `docs/REFERENCES.md` (`R01–R48`)
- Compact evidence context: `handoff/context_pack_slim.md`, `handoff/reports/TASK-030_ccs_followup_analysis.md`, `handoff/reports/TASK-031_refined_research_narrative.md`
- Exact sealed CSV tables under `results/`:
  - `results/legacy_summary/oracle.csv` (and `docs/PRIOR_FINDINGS.md`)
  - `results/p3_u4_r3/tables/p3_r3_n5_n10_methods.csv` & `u4_noise_matched_contrasts.csv`
  - `results/review_reinforcements/tables/layer2_r3_matrix.csv`, `layer2_r3_decomposition.csv`, `unified_voi_eta_table.csv`, `exp4_same_replay_audit.csv`
  - `results/forensic_audit/tables/exp6_same_ckpt_mask_contrasts.csv`
  - `results/u3_bilevel_aux/tables/r3_bilevel_methods.csv` & `exp6b_bilevel_contrasts.csv`
  - `results/ccs_utilization/tables/ccs_r3_methods.csv` & `ccs_exp4_methods.csv`
  - `results/ccs_followup/tables/r3_n10_methods.csv`, `r3_n10_contrasts.csv`, `f1_audit_summary.csv`, `f1_audit_by_type.csv`, `f1_audit_contrasts.csv`
  - `results/exp3b_d031_n10/tables/d031_factorial_contrasts.csv`
  - `results/forced_bridge/tables/similarity_lambda_sweep.csv` & `exp3b_forced_symmetry_methods.csv`
  - `results/equiv_maml_ablation/tables/equiv_mechanism_ablation_methods.csv` & `equiv_mechanism_ablation_contrasts.csv`
  - `results/equiv_untie_maml/tables/ablation_private_label_methods.csv`, `ablation_private_label_contrasts.csv`, `untie_maml_vs_ucb_methods.csv`, `untie_maml_vs_ucb_contrasts.csv`, `untie_maml_selfplay_methods.csv`

## Strict Requirements

### 1. `handoff/marl_section/section.tex` (English, NeurIPS 2023 Style, ~2.0–2.2 Pages)
- **Exact Style Match to `handoff/peer_concurrent/section.tex`:**
  - Dry, lucid, human-authored NeurIPS empirical-analysis prose (~850–1,050 words of body prose + 1 compact `booktabs` Table + 2 three-panel PDF Figures).
  - Use `\section{...}` (with `\label{sec:multi-agent}`), `\paragraph{...}` headings, `booktabs` (`\toprule`, `\midrule`, `\bottomrule`), `\citep{ma_...}` citations, `\( ... \)` inline math.
  - **ZERO internal tracking/code jargon:** NEVER write `Exp 1`, `Exp 2`, `Exp 3B`, `Exp 4`, `Exp 6A`, `D-031`, `U1`, `U2`, `U3-A`, `U4`, `P1`, `P2`, `P3`, `Stage 1`, `Stage 2`, `Layer 2`, `Gate 0`, `TASK-`, `SUPPORTED_POS`, `SUPPORTED_NEG`, `RESOLVED_NULL`, `INCONCLUSIVE` in `section.tex`. Express every concept and statistical outcome in plain scientific English (e.g., "exact dynamic programming", "fixed-prefix cross-evaluation", "95% training-seed t-interval", "inconclusive across seeds").
  - **ZERO AI meta-commentary or hype:** Do not congratulate ourselves for being "honest", "unbiased", or "transparent". State findings, confidence intervals, nulls, and limitations matter-of-factly, just like `handoff/peer_concurrent/section.tex`.
  - **ZERO bullet lists** in `section.tex` — flowing paragraphs only.
- **Exact Scientific Structure (5–6 tight `\paragraph{...}` blocks):**
  1. `\paragraph{Multi-agent repeated games and active-probing controls.}` Briefly diagnose why naive repeated-game meta-exploration misleads (legacy 96-turn panels: `+0.45` mean vs `-0.14` median, losing to UCB, only `6/96` pairs require changing the opening move, `+0.37` counterpart shaping) and introduce the matched delayed-response regimes (`R0`, `R1`, `R3`), multi-barrier credit-assignment task, ordinal games (`trust_ladder`, `stag_escalation`), and symmetric 4-action games.
  2. `\paragraph{Active probing versus experience utilization.}` Present Table 1 and Figure 1(a,b): on `R3` (`N=10`), off-policy `DRQN+Aux(y,r)` realizes `96.8%` of Bayes-optimal VoI (`17.16` vs `17.58`; UCB `-7.30`), and pure-reward `DRQN` still probes `100%` on turn 1, whereas on-policy `RL^2`-PPO collapses to the safe floor (`4.80`, `0%` match). Holding an optimal 4-turn prefix fixed, `Aux(y,r)` beats vanilla by `+3.16` (95% t-CI `[0.15, 6.17]`) vs `+0.47` collector difference (~`87%` of the gain in this cross-evaluation is utilization). On the 3-tier multi-barrier benchmark with identical SHA-256 offline buffers, a non-privileged structural planner reaches `114.4` (`95%` Tier-3 unlock) vs offline DRQN `12.8` (`0%`). Conversely, masking the first 8 turns on the same frozen checkpoint against a learning SARSA partner in `stag_escalation` raises return from `41.46` to `55.10` (`+13.64`, 5/5 seeds).
  3. `\paragraph{Beyond hand-crafted auxiliary targets and costly-probe pruning.}` Pair our two attempts to replace hand-picked `(y, r)` prediction: (a) bilevel meta-gradient auxiliary gating (1-step improves over 1st-order cosine by `+3.14` and sharpens conflicting-family gating `13\times`, while 2-step HVP halves outer-gradient SNR under moving TD targets), and (b) zero-extra-parameter context-sensitivity losses (`CCS-DiffTD`, `CCS-MI`), which fail to beat vanilla at `N=10` (`CCS-MI` reverses to `13.84` vs `14.07` and trails `Aux(y,r) 17.15` beyond `\delta=0.3`; `CCS-Both 15.75` lowers seed SD `2.19` vs `3.86` yet remains inconclusive vs vanilla and below `Aux(y,r)`), with zero effect on PPO (`4.80`) or identical-buffer multi-barrier (`12.80`). Show Figure 1(c) on `trust_ladder`: `CCS-DiffTD` and `Aux(y,r)` prune the highest-cost probe (`x=3` played `0.0%` vs `11.1%` vanilla / `14.7%` `CCS-MI`), offsetting abandoned high-threshold cooperators (`t=3`, `0%` unlock) with savings on non-cooperative partners (`t=4`) so mean return stays flat (`~26.1`) while pooled median (`17.15 -> 6.30`) and partner return (`57.7 -> 38.4`) drop; restoring partner state at turn 8 preserves the counterpart gap (`-16.05 -> -15.61`, seed-level CIs inconclusive at `N=5`), pointing to policy-level pruning rather than early state shaping.
  4. `\paragraph{Task diversity, factored slots, and private-label conventions.}` Summarize exposure-matched 4-family vs 2-family diversity (`+2.73..+3.27` vs UCB; `+3.47..+5.07` self-play), stronger sensitivity to distribution match (`+9.56/+13.59`), and the continuous Stag-Hunt-to-Chicken interpolation (Figure 2a, inversion after the Nash transition: `33.38` vs `6.88` self-play welfare). Present the 2x2 architecture dissection: factored per-action slot memory with relational pooling drives unseen-family transfer (`+5.90` over state-matched augmented one-hot), whereas strict `S_4` weight sharing lowers shared-label self-play (`19.39` vs `29.46`) while cutting parameters `4\times`. Under independent private partner labels (Figure 2b), both one-hot (`25.87 -> 6.93`, 10/10) and unshared factored slots (`29.46 -> 16.67`, `-12.79`, 0/5 vs shared) collapse, exposing residual index conventions, whereas strict equivariance leads (`22.41`–`26.46`, reaching `52.80/52.80` with a 1-turn cue).
  5. `\paragraph{Inner-loop symmetry breaking and adaptation boundaries.}` Present `Equiv-Untie MAML2` (Figure 2c): strict equivariance locks 2nd-order MAML in self-play (`13.32 -> 13.25`). Untying per-slot or head weights only during inner-loop SGD (zero extra outer parameters, float64 FD `< 1e-7`) breaks stagnation vs UCB (`+1.74` at `K=1`, `+2.74` at `K=4` on unseen parameters; `+2.00` at `K=8` on unseen families, 5/5) and breaks shared-label self-play symmetry (`Equiv-Untie-Head`: `11.60 -> 20.08`, `+5.73` vs strict equivariant at `K=8`, matching `4\times`-larger unshared MAML), though all MAML variants trail UCB-vs-UCB and degrade at `K=4,8` under non-stationary private-label self-play (`1.20/1.43`, `7.85/4.84`). Close with concise calibration/non-stationarity limits (noisy observations `d=0.6`: noise-matched recovery `+20.53` mediated by the reward channel `-30.7` pp when ablated; learning SARSA partners: `94.0%` prior-achievable in `trust_ladder` vs within-episode adaptation `+9.67/+20.30` in `stag_escalation`), directly linking to the single-agent findings in Section `\ref{sec:single-agent}`.

### 2. Publication-Grade Vector Figures (`scripts/plot_marl_section.py`)
- Run with `MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/plot_marl_section.py`.
- Match the visual aesthetic of `handoff/peer_concurrent/outcomes.pdf` (clean 3-panel horizontal layout, sans-serif, top/right spines hidden, subtle horizontal gridlines, muted publication palette `#C44E34`, `#2E6B9E`, `#6E747B`, `#2F855A`, zero overlapping text, each PDF `< 80 KB`).
- Read **exclusively from sealed CSVs in `results/`** (zero hardcoded data arrays for plotted values!).
- Generate:
  1. `handoff/marl_section/figures/fig_exploration_utilization.pdf` — (a) `R3` `N=10` native vs oracle-prefix continuation returns (with Bayes-optimal ceiling), (b) VoI realization `\eta` across benchmarks including identical-replay multi-barrier gap, (c) `trust_ladder` continuous vs partner-restored mean, pooled median, partner return, and `x=3` probe rate.
  2. `handoff/marl_section/figures/fig_symmetry_untie.pdf` — (a) Stag-Hunt-to-Chicken `\lambda`-sweep self-play welfare across the Nash transition, (b) shared vs independent private-label self-play across the 2x2 architecture ablation (`OneHot-aug`, `Unshared-Slot`, `Equiv-Pool`, `Equiv-NoPool`), (c) `Equiv-Untie MAML2` `K`-shot adaptation (`K=0,1,4,8`) on shared-label self-play (with private-label `K=1` vs `K=4,8` comparison clearly shown).
- Note figure paths in `section.tex` as `multi_agent/figures/fig_exploration_utilization.pdf` OR `handoff/marl_section/figures/...`? Use clean relative path `handoff/marl_section/figures/fig_exploration_utilization.pdf` (and document clearly in `TASK-032_marl_section_delivery.md` that paths can be adjusted upon final merge, just like teammate's `single_agent/report/figures/...`).

### 3. `references_ma.bib` & `reference_map_ma.md`
- `handoff/marl_section/references_ma.bib`: verified BibTeX entries using unique `ma_` keys (e.g., `ma_duan2016`, `ma_veeriah2019`, `ma_kirsch2022`, `ma_hu2020`, `ma_finn2017`, `ma_hausknecht2015`, `ma_mao2023`, `ma_kaba2023`, `ma_foerster2018`, etc.) matching `docs/REFERENCES.md` (`R01–R48`) exactly (zero fabricated venues/years/authors!).
- `handoff/marl_section/reference_map_ma.md`: mirrors `handoff/peer_concurrent/reference_map.md` mapping every `ma_` key back to `R01–R48`.

### 4. Automated Verification (`tests/test_marl_section.py`)
Write unit tests verifying:
1. Running `scripts/plot_marl_section.py` succeeds and produces both non-empty PDF files (`< 100 KB` each).
2. Every `\includegraphics` path in `section.tex` exists on disk.
3. Every `\citep{...}` / `\cite{...}` key in `section.tex` starts with `ma_` and is defined in `references_ma.bib`, and every entry in `references_ma.bib` is cited in `section.tex`.
4. Zero banned internal jargon tokens (`Exp 1`, `Exp 2`, `Exp 3B`, `Exp 4`, `Exp 6`, `D-031`, `U1`, `U2`, `U3-A`, `U4`, `P1`, `P2`, `P3`, `Stage 1`, `Stage 2`, `Layer 2`, `Gate 0`, `TASK-`, `SUPPORTED_POS`, `SUPPORTED_NEG`, `RESOLVED_NULL`) appear in `section.tex`.
5. Balanced LaTeX environments (`\begin{...}` / `\end{...}`), balanced braces, and key numbers in `section.tex` match the sealed CSVs in `results/`.

## Validation & Delivery
- Run `MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/plot_marl_section.py` and `PYTHONPATH=src .venv/bin/python -m unittest tests/test_marl_section.py tests/test_codex_collab.py -v`.
- Write a concise summary (`<= 80` lines) to `handoff/reports/TASK-032_marl_section_delivery.md`. Do NOT run `git commit`.
