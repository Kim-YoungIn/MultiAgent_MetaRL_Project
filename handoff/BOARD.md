# Multi-Agent Collaboration Board (Lead-Owned)

- **Default Lead Agent:** `Antigravity-Gemini` (`GEMINI.md`) — sole writer of `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, sealed `results/`, git commits/merges/pushes.
- **Antigravity-Claude Collaborator:** `CLAUDE.md` — active roles `claude_architect`, `claude_analyst` *(writing roles deferred until teammate sync)*.
- **Codex CLI Collaborators:** `.codex/agents/{research_critic, results_analyst, validator, experiment_worker}.toml` (Tier 1 `gpt-6.1-terra/medium`, Tier 2 `gpt-6.1-sol/medium`).
- **Token Rule:** Read `handoff/context_pack_slim.md` (~24 KB) + `handoff/reports/JOINT_TEAM_RESEARCH_BRIEFING.md` + compact `results/*/tables/*.csv` first; skip `runs/` & full `summary.json`; keep reports `<= 120` lines.

## Active Task Queue

| Task ID | Agent | Role | Status | Brief | Allowed Write Paths | Expected Report |
|---|---|---|---|---|---|---|
| *(empty)* | — | — | — | — | — | — |

## Completed & Sealed Task Archive (`TASK-001`–`TASK-033`, all `REVIEWED`)

| Milestone Phase | Tasks | Sealed Outputs (in `results/` & git history) |
|---|---|---|
| Core Audit & Roundtables | `TASK-001`–`TASK-008` | `core_v3_sealed`, `exp2a`, `exp2b`, `exp3a`, `exp3b_equivariant_semantic`, `exp4_multibarrier` audits & design reviews |
| Diagnostic Fixes & Ordinal Games | `TASK-009`–`TASK-015` | `exp5a_gate0_and_surprise`, `exp4b_compact_multibarrier` (TD fix), `exp3b_controls`, `gate0_ordinal_games.json`, `exp6_ordinal` |
| 10-Seed, Matched Online & D-031 | `TASK-016`–`TASK-018` | `p3_u4_r3` (R3 N=10, PPO 691k, U4), `exp6c_matched` (U2 SARSA), `exp3b_d031_n10` |
| Higher-Order Bilevel, Forensics & MAML | `TASK-019`–`TASK-022` | `u3_bilevel_aux` (FD `<= 4.41e-6`), `forensic_audit`, `u3b_maml_vs_incontext` (FD `5.00e-10`) |
| Cross-Project Bridges & Reinforcements | `TASK-023`–`TASK-025` | `forced_bridge`, `equiv_maml_ablation` (FD `3.60e-10`, 2×2 dissection), `review_reinforcements` (Layer 2, trajectories, VoI $\eta$, Exp 4 same-replay) |
| Stage 1 Novel Algorithm (`Equiv-Untie MAML2`) | `TASK-026`–`TASK-027` | `equiv_untie_maml` (Part A private-label 2×2 audit + Part B `equiv_untie_maml2` / `equiv_untie_head_maml2` / `slot_unshared_maml2`, float64 FD `<1e-7`, Opponent-Restored CRN) |
| Stage 2 CCS Utilization & Follow-up | `TASK-028`–`TASK-031` | `ccs_utilization` + `ccs_followup` (`R3 N=10`, `Exp 4` null, `Exp 6A F1` audit) + refined exploration narrative (`TASK-031`) |
| Multi-Agent LaTeX Section & Integration Proposal | `TASK-032`–`TASK-033` | `handoff/marl_section/` (`section.tex`, `references_ma.bib`, `reference_map_ma.md`, 2 vector PDFs), `scripts/plot_marl_section.py`, `tests/test_marl_section.py` (`150/150`) + non-binding teammate integration proposal (`TASK-033`) |

## Lead-Owned Protected Paths (Never Modified by Collaborators)
- `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`
- All sealed directories under `results/`

## Quick Dispatch Commands
```bash
.venv/bin/python scripts/pack_context.py --slim
.venv/bin/python scripts/codex_handoff.py status
.venv/bin/python scripts/codex_handoff.py run --id TASK-XXX --model gpt-6.1-sol --effort medium
.venv/bin/python scripts/codex_handoff.py check-scope --id TASK-XXX
```
