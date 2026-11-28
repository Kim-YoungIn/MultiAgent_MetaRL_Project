# Multi-Agent Collaboration Board (Lead-Owned)

- **Default Lead Agent:** `Antigravity-Gemini` (`GEMINI.md`) — sole writer of `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, sealed `results/`, git commits/merges/pushes.
- **Antigravity-Claude Collaborator:** `CLAUDE.md` — active roles `claude_architect`, `claude_analyst` *(writing roles deferred)*; automated via `agy` CLI (`codex_handoff.py run --id TASK-XXX --model <claude-model>`) or Antigravity `/swarm`.
- **Codex CLI Collaborators:** `.codex/agents/{research_critic, results_analyst, validator, experiment_worker}.toml` (Tier 1 `gpt-6.1-terra/medium`, Tier 2 `gpt-6.1-sol/high --ephemeral`).
- **Token Rule:** Read `handoff/context_pack_slim.md` (~12 KB) + `handoff/reports/INTERIM_SYNTHESIS_EXP1_TO_4.md` + compact `results/*/tables/*.csv` first; skip `runs/` & full `summary.json`; keep reports `<= 120` lines.

## Active Task Queue

| Task ID | Agent | Role | Status | Brief | Allowed Write Paths | Expected Report |
|---|---|---|---|---|---|---|
| `TASK-001` | Codex CLI | `research_critic` | `REVIEWED` | `handoff/tasks/TASK-001_exp1_2a_2b_audit.md` | `handoff/reviews/20261127_exp1_2a_2b_audit.md` | `handoff/reviews/20261127_exp1_2a_2b_audit.md` |
| `TASK-002` | Codex CLI | `validator` | `REVIEWED` | `handoff/tasks/TASK-002_contract_audit.md` | `handoff/reports/TASK-002_contract_audit_report.md` | `handoff/reports/TASK-002_contract_audit_report.md` |
| `TASK-003` | Codex CLI | `results_analyst` | `REVIEWED` | `handoff/tasks/TASK-003_legacy_bridge_and_insights.md` | `handoff/reports/TASK-003_legacy_bridge_and_insights.md` | `handoff/reports/TASK-003_legacy_bridge_and_insights.md` |
| `TASK-004` | Codex CLI | `research_critic` | `REVIEWED` | `handoff/tasks/TASK-004_exp3_4_interim_audit.md` | `handoff/reviews/20261127_exp3_4_interim_audit.md` | `handoff/reviews/20261127_exp3_4_interim_audit.md` |
| `TASK-005` | Codex CLI | `validator` | `REVIEWED` | `handoff/tasks/TASK-005_exp3_4_contract_audit.md` | `handoff/reports/TASK-005_exp3_4_contract_audit.md` | `handoff/reports/TASK-005_exp3_4_contract_audit.md` |
| `TASK-006` | Antigravity-Claude | `claude_analyst` | `REVIEWED` | `handoff/tasks/TASK-006_claude_interim_design_review.md` | `handoff/reports/TASK-006_claude_interim_design_review.md` | `handoff/reports/TASK-006_claude_interim_design_review.md` |
| `TASK-007` | Codex CLI | `research_critic` | `REVIEWED` | `handoff/tasks/TASK-007_codex_project_discussion.md` | `handoff/reviews/20261128_codex_project_discussion.md` | `handoff/reviews/20261128_codex_project_discussion.md` |
| `TASK-008` | Antigravity-Claude | `claude_analyst` | `REVIEWED` | `handoff/tasks/TASK-008_claude_project_discussion.md` | `handoff/reports/TASK-008_claude_project_discussion.md` | `handoff/reports/TASK-008_claude_project_discussion.md` |
| `TASK-009` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-009_exp5a_fixes_and_memory_ablation.md` | `src/mamrl/study_diagnostics_v3.py`, `results/exp5a_gate0_and_surprise/`, `handoff/reports/TASK-009_exp5a_fixes_and_memory_ablation.md` | `handoff/reports/TASK-009_exp5a_fixes_and_memory_ablation.md` |
| `TASK-010` | Antigravity-Claude | `claude_architect` | `REVIEWED` | `handoff/tasks/TASK-010_exp4b_behavioral_metrics.md` | `src/mamrl/study_exp4b_compact.py`, `tests/test_stage_lock.py`, `handoff/reports/TASK-010_exp4b_behavioral_metrics.md` | `handoff/reports/TASK-010_exp4b_behavioral_metrics.md` |
| `TASK-011` | Antigravity-Claude | `claude_analyst` | `REVIEWED` | `handoff/tasks/TASK-011_math_games_and_oracle_blueprint.md` | `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md` | `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md` |
| `TASK-012` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-012_exp3b_controls_impl.md` | `src/mamrl/study_exp3b_controls.py`, `configs/exp3b_controls.json`, `tests/test_exp3b_controls.py`, `handoff/reports/TASK-012_exp3b_controls_impl.md` | `handoff/reports/TASK-012_exp3b_controls_impl.md` |
| `TASK-013` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-013_ordinal_games_gate0.md` | `src/mamrl/envs/ordinal_games.py`, `src/mamrl/eval/automaton_dp.py`, `tests/test_ordinal_games.py`, `results/gate0_ordinal_games.json`, `handoff/reports/TASK-013_ordinal_games_gate0.md` | `handoff/reports/TASK-013_ordinal_games_gate0.md` |
| `TASK-014` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-014_exp6_ordinal_impl.md` | `src/mamrl/study_exp6_ordinal.py`, `configs/exp6_ordinal.json`, `tests/test_exp6_ordinal.py`, `handoff/reports/TASK-014_exp6_ordinal_impl.md` | `handoff/reports/TASK-014_exp6_ordinal_impl.md` |
| `TASK-015` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-015_complete_exp6_ordinal_runner.md` | `src/mamrl/study_exp6_ordinal.py`, `configs/exp6_ordinal.json`, `tests/test_exp6_ordinal.py`, `handoff/reports/TASK-015_complete_exp6_ordinal_runner.md` | `handoff/reports/TASK-015_complete_exp6_ordinal_runner.md` |
| `TASK-016` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-016_p3_u4_r3_impl.md` | `src/mamrl/study_p3_u4_r3.py`, `configs/p3_u4_r3.json`, `tests/test_p3_u4_r3.py`, `handoff/reports/TASK-016_p3_u4_r3_impl.md` | `handoff/reports/TASK-016_p3_u4_r3_impl.md` |
| `TASK-017` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-017_exp6c_u2_matched_impl.md` | `src/mamrl/study_exp6c_matched.py`, `configs/exp6c_matched.json`, `tests/test_exp6c_matched.py`, `handoff/reports/TASK-017_exp6c_u2_matched_impl.md` | `handoff/reports/TASK-017_exp6c_u2_matched_impl.md` |
| `TASK-018` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-018_exp3b_d031_n10_impl.md` | `src/mamrl/study_exp3b_d031_n10.py`, `configs/exp3b_d031_n10.json`, `tests/test_exp3b_d031_n10.py`, `handoff/reports/TASK-018_exp3b_d031_n10_impl.md` | `handoff/reports/TASK-018_exp3b_d031_n10_impl.md` |
| `TASK-019` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-019_u3_bilevel_aux_impl.md` | `src/mamrl/study_u3_bilevel_aux.py`, `configs/u3_bilevel_aux.json`, `tests/test_u3_bilevel_aux.py`, `handoff/reports/TASK-019_u3_bilevel_aux_impl.md` | `handoff/reports/TASK-019_u3_bilevel_aux_impl.md` |
| `TASK-020` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-020_complete_u3_bilevel_runner.md` | `src/mamrl/study_u3_bilevel_aux.py`, `configs/u3_bilevel_aux.json`, `tests/test_u3_bilevel_aux.py`, `handoff/reports/TASK-020_complete_u3_bilevel_runner.md` | `handoff/reports/TASK-020_complete_u3_bilevel_runner.md` |
| `TASK-021` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-021_forensic_audit_impl.md` | `src/mamrl/study_forensic_audit.py`, `configs/forensic_audit.json`, `tests/test_forensic_audit.py`, `handoff/reports/TASK-021_forensic_audit_impl.md` | `handoff/reports/TASK-021_forensic_audit_impl.md` |
| `TASK-022` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-022_u3b_maml_impl.md` | `src/mamrl/study_u3b_maml_vs_incontext.py`, `configs/u3b_maml_vs_incontext.json`, `tests/test_u3b_maml_vs_incontext.py`, `handoff/reports/TASK-022_u3b_maml_impl.md` | `handoff/reports/TASK-022_u3b_maml_impl.md` |
| `TASK-023` | Codex CLI | `experiment_worker` | `REVIEWED` | `handoff/tasks/TASK-023_forced_bridge_impl.md` | `src/mamrl/study_forced_bridge.py`, `configs/forced_bridge.json`, `tests/test_forced_bridge.py`, `handoff/reports/TASK-023_forced_bridge_impl.md` | `handoff/reports/TASK-023_forced_bridge_impl.md` |

## Lead-Owned Protected Paths (Never Modified by Collaborators)
- `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`
- Sealed evidence: `results/core_v3_sealed/`, `results/exp2a_online_opp/`, `results/exp2b_symmetric_ma/`, `results/exp3a_reliability_sweep/`, `results/exp3b_equivariant_semantic/`, `results/exp4_multibarrier_aux_discovery/`, `results/gate0_exact_dp.json`

## Quick Dispatch Commands
```bash
.venv/bin/python scripts/pack_context.py --slim
.venv/bin/python scripts/codex_handoff.py status
.venv/bin/python scripts/codex_handoff.py run --id TASK-004
.venv/bin/python scripts/codex_handoff.py run --id TASK-006   # defaults to claude-opus-5-5-high (analyst) / claude-sonnet-5-5-high (architect)
.venv/bin/python scripts/codex_handoff.py prompt --id TASK-006
.venv/bin/python scripts/codex_handoff.py check-scope --id TASK-006
```
