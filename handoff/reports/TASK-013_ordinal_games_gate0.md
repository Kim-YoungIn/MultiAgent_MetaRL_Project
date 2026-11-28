# TASK-013 — ordinal games Gate 0

Status: implementation and exact results proposed for Lead review. Uniform priors; all fractions are exact. No training was run.

| Family | T | Bayes | Greedy | Best blind | Clairvoyant | VoI | Positive types | Optimal / greedy opening | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| F1 | 4 | 4/5 | 4/5 | 4/5 | 159/80 | 0 | 0/8 | 0 / 0 | 0 |
| F1 | 8 | 47/20 | 8/5 | 8/5 | 101/20 | 3/4 | 3/8 | 2 / 0 | 17/40 |
| F1 | 16 | 329/40 | 16/5 | 16/5 | 229/20 | 201/40 | 5/8 | 3 / 0 | 9/16 |
| F1 | 48 | 67/2 | 48/5 | 48/5 | 741/20 | 239/10 | 6/8 | 1 / 0 | 3/5 |
| F2 | 4 | 74/15 | 2 | 24/5 | 28/5 | 2/15 | 2/6 | 2 / 0 | 13/5 |
| F2 | 8 | 167/15 | 18/5 | 152/15 | 12 | 1 | 3/6 | 2 / 0 | 26/5 |
| F2 | 16 | 71/3 | 34/5 | 104/5 | 124/5 | 43/15 | 3/6 | 2 / 0 | 158/15 |
| F2 | 48 | 369/5 | 98/5 | 952/15 | 76 | 31/3 | 3/6 | 2 / 0 | 478/15 |
| F3 | 4 | 4/5 | 4/5 | 4/5 | 11/10 | 0 | 0/12 | 0 / 0 | 0 |
| F3 | 8 | 44/15 | 8/5 | 11/5 | 247/60 | 11/15 | 5/12 | 1 / 0 | 7/12 |
| F3 | 16 | 10 | 16/5 | 31/5 | 781/60 | 19/5 | 7/12 | 1 / 0 | 4/5 |
| F3 | 48 | 1499/30 | 48/5 | 111/5 | 109/2 | 833/30 | 9/12 | 1 / 0 | 11/10 |

Margin is the Bayes value difference between the best opening and the greedy opening, followed by optimal continuation. Strictly changing the greedy opening is required exactly when this margin is positive. Positive types count types whose realized return under the selected Bayes policy exceeds that under the selected optimal blind sequence; both break ties toward the lowest action. These counts are policy-dependent, not intrinsic per-type VoI.

| T=48 continuous − restored | Reset after 4 turns | Reset after 8 turns |
|---|---:|---:|
| F1 | 7/10 | 11/10 |
| F2 | -3/10 | -1/10 |
| F3 | 58/15 | 179/30 |

The restored planner anticipates a state reset before the next turn and retains its posterior. This is an optimized deployment contrast, not an additive causal partition of information and shaping; resetting can benefit grim partners. F1 and F3 at T=4 have zero VoI, so they do not pass a positive-VoI gate at that horizon. The selected blind sequence and Bayes per-type comparison may depend on tie-breaking.

`results/gate0_ordinal_games.json` records all exact fractions, type gains, node counts, configuration, and git HEAD. The tree was already dirty; the commit therefore does not identify all working-tree content. The environment supports overridden partner actions and snapshots, with partner automata still transitioning on focal actions when an override is supplied.

Validation: the requested focused unittest command passed all 5 tests, including DP-policy rollouts over all types at T=48, separate arbitrary-action rollouts, override/snapshot behavior, opening progression, VoI, and reset ordering. Full unittest discovery was started but did not complete: the concurrently present `test_exp3b_controls.ControlsTest.test_smoke` reported an error and discovery was interrupted during the existing multi-barrier test; no full-suite pass is claimed. `check-scope` reported 24 pre-existing out-of-scope changes and exited 2, while identifying zero in-scope changes at the start. Other workers continued changing the shared tree; their files were not altered by this task.

Limitations: the DP shares the built-in family interface rather than accepting arbitrary external transition/reward callbacks; adapting it for a new family currently requires adding it to `FAMILIES` and the transition functions. The partner override supplies actions but does not implement an online learner's internal state; a caller must manage that state separately.
