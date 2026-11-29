# TASK-026 Audit Report (Codex CLI `validator`, `gpt-6.1-sol/medium`, Archived by Lead)

- **Verdict:** `BLOCK` -> **Adopted & Fixed by Lead Agent prior to Part B production**

## MUST-FIX Items (All Fixed in `study_equiv_untie_maml.py` + `test_equiv_untie_maml.py`)
1. **Checkpoint contracts unenforced (`_load_part_a_ablation`, `_load_maml_model`):**
   - Enforced full receipt/payload config equality, seed match, training hyperparameters, transition budget (`184,320`), and mandatory `target_state_dict` (no silent fallback to online weights). Added rejection tests.
2. **Queries retained UCB learning state across query episodes:**
   - Restored deep-copied post-support `players` snapshot before every query episode (isolated CRN Opponent-Restored queries; UCB state/elapsed/RNG no longer leaks across the 16 query episodes). Added restoration regression test.
3. **Gate 0 & Cue framing:**
   - Explicitly recorded in `manifest.json` that semantic games test representation/symmetry-breaking (not active-probing Gate 0 claims) and `forced_turn1_high_eq_cue` is a privileged diagnostic intervention.

## Verification Notes Confirmed by Codex
- **Math:** Differentiable cloning preserves shared-initialization gradients; `full` unties GRU+heads, `head` keeps GRU strictly tied; 2nd-order differentiation passes through all smooth-clipped inner steps; projected-FOMAML independent check matched with max abs diff `0.0`.
- **Coordinates:** Private-label derangement matches `study_forced_bridge.py`; actor inputs match stored `x` in all three conditions; public `a/y` stay local/raw with zero payoff leakage.
- **Tests:** All 6 initial unit/FD tests passed independently under Codex.
