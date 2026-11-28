# TASK-010 Report — Exp 4B Stage-Lock Behavioral Decomposition + Seed t-CI

- **Agent:** Antigravity-Claude (`claude_architect`) · **Status:** READY FOR LEAD REVIEW (proposal until adopted)
- **Touched files:** `src/mamrl/study_exp4b_compact.py`, `tests/test_stage_lock.py`, this report. No governance/`results/` edits, no commit, no full training.
- **Tests:** `unittest tests/test_stage_lock.py` → **11/11 OK** (5 pre-existing + 6 new). Tiny end-to-end smoke (3 seeds, 3 iters, scratch dir only) wrote all new columns to `stage_lock_methods.csv` / `*_contrasts.csv`.

## 1. What changed (code)
- `compute_stage_lock_behavior(acts, ys, rfs)` — one **policy-agnostic public-trajectory auditor** (reads only public `(a, y, rf)`; never `env.keys`). Tracks the exact neutral posterior over `k_stage` as a 4-bit mask from public `(q, y)` (reset on public barrier crossing).
- `_sl_eval_outputs(...)` — single shared output builder now used by **both** `_eval_stage_lock_model` and `_eval_stage_lock_baseline` (all 4 baseline branches: `bayes_optimal`, `structural_model_sl`, `arm_ucb`, `greedy`). Both evaluators now log per-step `y`/`rf` (added `ys_hist`, `rf_hist`; the `_y`→`y` rename is local to the stage-lock evaluators).
- `_agg_behavior` / `SL_BEHAVIOR_KEYS` — seed-level NaN-aware aggregation (episode mean → seed mean; **`-1.0` only if undefined in every seed**) → 13 new columns in `stage_lock_methods.csv`.
- `seed_t_ci95()` + `_verdict_with_floor_guard` — adds `seed_t_ci95_lo/hi` (exact t critical, df = n_seeds−1, table df 1..29 verified vs numeric t-CDF to 5e-8; normal 1.959964 if n_seeds > 30; NaN if n_seeds < 2) next to bootstrap CI and `seeds_positive/negative`. Applies to **both** R3 and Stage-Lock contrast CSVs.

## 2. Exact metric definitions
Stage *reached* ⇔ ≥1 turn taken in it; entry turn `t_e(0)=0`, `t_e(s+1)=t_cross+1`. **Probe credit:** a `P` at turn `t` probes the key of the stage it *lands in*; a crossing `P` is credited to the **entered** stage at offset 0 (next `y = 1+k_stage` reveals the new key). Per-episode value is **NaN when undefined** (never a fake `-1` inside averages).

| Metric | Definition |
|---|---|
| `p_before_exploit_rate` (+`_s0`) | Among reached stages with ≥1 exploit-arm turn: fraction whose credited probe is ≤ first `A0..A3`. `_s0` = stage 0 only |
| `repeat_trial_discovery_rate` | Among stages with a hit (`rf>0.25`): fraction whose first hit had **no** credited probe at/before it (brute-force arm repeat) |
| `time_to_first_probe` | 0-based turn offset from `t_e` of credited probe; mean over probed stages |
| `time_to_id` | Completed turns since `t_e` when the exact posterior first becomes a singleton |
| `time_to_unlock` | 0-based turn offset from `t_e` of the first hit; mean over unlocked stages |
| `post_unlock_dwell` | Stages 0/1: turns between first hit and crossing `P` (0 = cross next turn); **censored at horizon** if never crossed |
| `wrong_exploit_rate` | Among exploit turns with a **singleton posterior at decision time**: fraction playing arm ≠ identified key. Intentional first-entry confirmation (arm == key, `q≠a` ⇒ unavoidable miss) is excluded by construction |
| `miss_rate_total` | All exploit turns with `rf<0` (reported alongside, per brief option "report both") |
| `re_explore_latency` / `n_unintended_miss` | Unintended miss = exploit miss with **non-singleton** pre-decision posterior; latency = turns to next `P` (events with no later `P` dropped); count reported separately |
| `rep_explore` / `rep_exploit` | Action-repeat rate (`a_t==a_{t-1}`, `t≥1`) at turns with non-singleton / singleton pre-decision posterior |

## 3. Verification (exact, deterministic)
- **`bayes_optimal`** (64 balanced key tuples, T=48): `p_before_exploit_rate=1.0`, `repeat_trial_discovery_rate=0.0`, `post_unlock_dwell=0.0`, `time_to_first_probe=0.0`, `wrong_exploit_rate=0.0`, `n_unintended_miss=0`, `reach_stage2_unlock=1.0`; **`time_to_id = 4/3`, `time_to_unlock = 7/3`** on every episode; `miss_rate_total = 3/42` (only the 3 intentional confirmation arms). Optimal trajectory is `P,S,Ak,Ak | P,S,Ak,Ak | P,S,Ak…` — the `S` is a *wait for the reveal* (decision at turn `t` cannot use `y_t`), so ID needs 2/1/1 completed turns for stages 0/1/2.
- **`arm_ucb`, `greedy`** (n_eval=64, seed 0): never unlock (`reach_stage0_unlock=0`) so unlock-conditioned metrics are undefined (`-1` aggregated); `miss_rate_total=1.0`; `p_before_exploit_rate = 0.156 / 0.115` (vs 1.0); `wrong_exploit_rate = 0.761 / 0.795` (they keep replaying arms already ruled out); `rep_exploit = 0.54 / 0.96`.
- **Scripted brute-force trajectory** (`A0 A0 A1 A1 A2 A2 A2 | P | A3 A2`, keys `(2,0,0)`) validates each metric by hand: `p_before_s0=0`, overall `0.5`, `repeat_trial=1.0`, `time_to_unlock=5`, `time_to_id=3.5`, `post_unlock_dwell=1`, `wrong_exploit=0.5`, `miss_rate_total=7/9`, `n_unintended_miss=6`, `re_explore_latency=5`, `rep_explore=0.5`, `rep_exploit=1/3`.
- **Safe-only policy:** all conditional metrics NaN (guards against silent zero-filling). **Schema parity** neural vs baseline evaluators asserted (shape `(64,)` per key). **t-CI** checked vs hand value (df=4 → 2.776445), normal fallback (n=31), `n<2` NaN, and verdict-column presence/sign on synthetic seeds.

## 4. Caveats for Lead (read before re-seal)
1. **Crossing-credit makes `p_before_exploit_rate` trivially 1 for stages ≥1** (crossing *is* a probe). The discriminating signal is `p_before_exploit_rate_s0` + `repeat_trial_discovery_rate`; report those in the paper table, not only the pooled rate.
2. `time_to_first_probe` averages only over probed stages, so a brute-force policy that never probes stage 0 but crosses can show `0.0` — read it jointly with `_s0` and `repeat_trial_discovery_rate`.
3. `post_unlock_dwell` is horizon-censored (a never-crossing policy gets a large value); `re_explore_latency` drops misses with no later `P` (conditional on re-probing; pair with `n_unintended_miss`).
4. Behavioral metrics are **descriptive diagnostics, not causal**: they audit trajectories; a neural policy matching `bayes_optimal` here still needs the neutral-exploiter prefix-swap (AGENTS §3) for exploration-vs-exploitation attribution.
5. New columns land only in `stage_lock_methods.csv` (not in summary-level R3 rows); `summary.json` embeds them via `stage_lock_methods`. Eval adds ~O(T) vectorized work per fit — negligible vs training.
6. Existing sealed `results/exp4b_*` CSVs are unchanged; the new columns appear only after the Lead's P2 re-seal. Smoke outputs were written to scratch only (no `runs/`/`results/` pollution).

## 5. Suggested Lead actions
- Verify scope: `.venv/bin/python scripts/codex_handoff.py check-scope --id TASK-010`.
- Re-seal with the 10-worker run; add `p_before_exploit_rate_s0`, `repeat_trial_discovery_rate`, `wrong_exploit_rate`, `time_to_id`/`time_to_unlock` and `seed_t_ci95_*` to the P2 interpretation table (pre-register: "genuine probing" ⇔ `_s0 > 0.5` **and** `repeat_trial_discovery_rate < 0.5`).
