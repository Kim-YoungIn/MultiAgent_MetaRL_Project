# TASK-011: Blueprint for Mathematically Structured Game Families + Pre-Built Exact Oracles (Step 2)

- **Task ID:** `TASK-011`
- **Assigned Role:** `claude_analyst` (`CLAUDE.md`)
- **Status:** `OPEN`
- **Dispatched By:** Lead Agent (`Antigravity-Gemini`)

## Objective
Design the concrete mathematical & algorithmic blueprint for **Step 2** of our v3.2 roadmap (`docs/SPEC.md` §8), incorporating both the user's Environment Design Principle and the external review (`handoff/reviews/external_MAMRL_2026-11-27_28.md` §17.2–17.3, §19):
- **Core Rule:** **NO 1-to-1 action-per-attribute enumeration** (never list dedicated buttons like `X00..X11` or `T3_000..T3_111`).
- **Core Goal:** Construct reusable, game-theoretically grounded repeated-game families over compact shared action spaces (`|A| = 4..6`, long horizon `T = 48`) paired with **pre-built exact mathematical Oracles / Bayes-Optimal DP**, cleanly bridging into our remaining unexplored items (`U1`, `U2`, `U3`, `U4`).

Specifically deliver:
1. **Unified Mathematical Game Benchmark Blueprint (2–3 Game Families + Exact Oracles):**
   - Specify exact payoff/transition equations over a compact shared action space (`|A| = 4` or `5`) where **active costly probing** (`VoI > 0` AND strictly non-myopic opening/switching) emerges from **strategic game mechanics** (e.g., multi-stage trust/delegation with hidden partner type/reciprocity threshold, repeated asymmetric coordination with costly signaling, or stateful public-goods/stag-hunt progression) — NOT dedicated `PROBE` buttons or 1-to-1 action-per-type lists!
   - Prove tractability of the **exact Gate-0 Oracle (Bayes-Optimal DP)** for fixed-rule reference AND how online learning opponents (`U2`: Q-learning / Expected SARSA / UCB) break fixed structural planners cleanly!
2. **Clean Formulation of `U1` (Multi-Family × Context-Conditioned Dynamic Aux Discovery):**
   - Explicitly resolve External Review `§17.2`'s crucial caveat: since RL² freezes weights $\phi$ at test time, formalize precisely how a **context-conditioned meta-training gate $w_i(h_t)$** (vs global gate $w_i$) reduces multi-family gradient interference in the shared GRU during training, what richer public candidate targets (`U3`: e.g. `pred_opp_action`, `pred_self_reward`, `pred_opp_reward`, `pred_2step_return`, plus noise distractors) should be included, and pre-registered falsification criteria!
3. **Pragmatic Execution Schedule (Fitting Dec 17 / Dec 20 Deadlines):**
   - Given `P1` (Exp 3B 25-fit controls), `P2` (Exp 4B bug-fixed re-seal), `P3` (`rl2_ppo` 691k), and `U1–U4`, propose a realistic, high-impact sequencing into the **5-Stage Causal Narrative** (`Information Availability → Acquisition → Representation → Utilization → Structural Generalization`) without over-scoping.

## Required Reading (Token-Efficient)
- `AGENTS.md`, `CLAUDE.md`, `PROGRESS.md`, `docs/SPEC.md` (§8)
- `handoff/reports/20261128_THREE_AGENT_ROUNDTABLE.md`
- Targeted sections of `handoff/reviews/external_MAMRL_2026-11-27_28.md` (§16–§19, lines 2190–2342)

## Allowed Write Paths
- `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md`

## Forbidden Paths
- All other files (`AGENTS.md`, `docs/SPEC.md`, `PROGRESS.md`, `handoff/BOARD.md`, `src/`, `configs/`, `tests/`, `results/`).

## Verification & Expected Report Output
1. Return ONLY the complete, concise markdown blueprint (`<= 120` lines) directly as your final message (saved automatically to `handoff/reports/TASK-011_math_games_and_oracle_blueprint.md`).
2. Do NOT call write_file or edit_file.
