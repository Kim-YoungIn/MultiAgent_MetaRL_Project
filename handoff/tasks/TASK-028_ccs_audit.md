# TASK-028 — Independent Code, Math & Fairness Audit of Stage 2 (`study_ccs_utilization`)

- **Task ID:** `TASK-028`
- **Assigned Role:** `validator`
- **Status:** `READY`

## Allowed Write Paths
- `handoff/reviews/TASK-028_ccs_audit.md`

## Read-Only Reference Paths
- `AGENTS.md`, `handoff/BOARD.md`
- `src/mamrl/study_ccs_utilization.py`
- `configs/ccs_utilization.json`
- `tests/test_ccs_utilization.py`
- `src/mamrl/study_review_reinforcements.py`
- `src/mamrl/agents/drqn_rl2.py`
- `src/mamrl/agents/ppo_rl2.py`

## Objective

Perform a strict pre-production audit of `study_ccs_utilization.py` (Track 1 `R3` DRQN+PPO, Track 2 `Exp 4` identical SHA-256 offline replay, Track 3 `Exp 6A` F1 vs F3 two-sided control):
1. **Math & Unprivileged Integrity:** Verify `ccs_difftd_loss` (exact shift invariance to context-blind `c_t(a)`, stop-gradient targets, zero task-ID/oracle leakage) and `ccs_mi_value` (zero for IWL collapsed AND uniform random policies, numerical stability, gradient flow).
2. **Track Fairness & Contract Parity:** Verify matched transition budgets (`691.2k` on R3, `215,040` identical immutable SHA-256 buffer on Exp 4, `460.8k` on Exp 6A), zero extra parameters across vanilla vs CCS methods, and proper CRN evaluation.
3. **Subtle Bugs / Confounds:** Check for any subtle bug in `train_r3_drqn_ccs`, `train_r3_ppo_ccs`, `train_exp4_offline_ccs`, `train_exp6_ccs`, or Layer 2 `oracle_dp` evaluation (e.g., `OrdinalPolicy` encoder/variant matching, PPO deterministic vs stochastic eval, metric computation, or MI collapse/explosion risks).
4. **Deliverable (`<= 100` lines):** Verdict (`PASS` / `PASS_WITH_FIXES` / `BLOCK`), `MUST-FIX` items with exact file:line, and `RECOMMENDED` notes.
