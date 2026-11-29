# TASK-026 — Independent Code, Math & Fairness Audit of Stage 1 (`study_equiv_untie_maml`)

- **Assigned Agent:** Codex CLI (`validator` / `research_critic`)
- **Priority:** High (Pre-production gate before launching `N=5` `Equiv-Untie MAML2` training)
- **Allowed Write Paths:**
  - `handoff/reviews/TASK-026_equiv_untie_audit.md`
- **Read-Only Reference Paths:**
  - `AGENTS.md`, `handoff/BOARD.md`, `docs/REFERENCES.md`
  - `src/mamrl/study_equiv_untie_maml.py`
  - `configs/equiv_untie_maml.json`
  - `tests/test_equiv_untie_maml.py`
  - `src/mamrl/study_equiv_maml_ablation.py`
  - `src/mamrl/study_forced_bridge.py`
  - `src/mamrl/study_u3b_maml_vs_incontext.py`

## Objective

Perform a strict, unbiased pre-production audit of `study_equiv_untie_maml.py` (Part A zero-retrain private-label audit of the 4 sealed 2x2 mechanism-ablation models + Part B `Equiv-Untie MAML2` / `Equiv-Untie-Head MAML2` / `SlotUnshared-MAML2` vs sealed `Equiv-MAML2` / `OneHot-MAML2`).

## Required Checks

1. **Mathematical & Gradient Integrity:**
   - Verify `untie_equiv_params`, `expand_fast_for_slot_call`, `adapt_untie_parameters`, and `untie_maml_meta_step` for both `mode='full'` and `mode='head'`.
   - Check whether `second_order=True` truly differentiates through all untied inner SGD steps back to `shared_params`, and whether `second_order=False` matches projected FOMAML cleanly.
   - Check inner gradient-norm clipping and effective per-slot step size fairness relative to `equiv_maml2` and `slot_unshared_maml2` (flag any 1/4 gradient split or norm-scaling confounds).
2. **Coordinate-Frame & Zero-Leakage Audit (`independent_partner_labels`):**
   - Trace `collect_pair_condition` line-by-line for `baseline_shared_labels`, `independent_partner_labels`, and `forced_turn1_high_eq_cue`.
   - Confirm zero privileged payoff/role leakage into `x, a, y, r` for both players, exact consistency between `o1_view`/`o2_view` and stored `batches[0]`/`batches[1]`, and exact match with `study_forced_bridge.py`'s derangement protocol.
   - Check `Player` state handling across support episodes and query episodes (especially UCB vs neural hidden resets, CRN RNG isolation, and `eval_models` replacement).
3. **Contract & Budget Fairness vs Sealed Checkpoints:**
   - Verify `configs/equiv_untie_maml.json` matches sealed `equiv_maml2` / `onehot_maml2` (`184,320` offline transitions, same `seeds`, `horizon`, `inner_steps`, `inner_lr`, `outer_lr`, `gamma`, `lambda_y`, `lambda_r`, `tau`) and that `_load_part_a_ablation` / `_load_maml_model` enforce receipt/config integrity strictly.
4. **Experimental Design & Pre-Registered Scientific Critique:**
   - Identify any missing control, subtle bias, or potential confound (e.g., `K=0` tie-breaking in `equiv_untie_maml2` during support collection, or whether `eval_adapt_eps=0.10` is sufficient/too small to break symmetry in 1 shot).
   - Run `PYTHONPATH=src .venv/bin/python -m unittest tests/test_equiv_untie_maml.py -v` if not already verified, or inspect test coverage gaps.

## Deliverable Format (`<= 120` lines)

Write `handoff/reviews/TASK-026_equiv_untie_audit.md` with:
- **Verdict:** `PASS` / `PASS_WITH_FIXES` / `BLOCK`
- **MUST-FIX** items (with exact file:line references)
- **RECOMMENDED / OPTIONAL** items (controls, diagnostics, or caveats)
- **Verification Notes** (math/coordinate/contract summary)
