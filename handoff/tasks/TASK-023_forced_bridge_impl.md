# Task Brief: `TASK-023` — Zero-Retrain Cross-Project Bridge Study (Forced Discovery, Symmetry Breaking, Independent Labels & Continuous Similarity $\lambda$-Sweep)

- **Task ID:** `TASK-023`
- **Assigned Agent:** `Codex CLI`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`
- **Priority:** `HIGH`

## Objective
Implement a strictly **zero-retrain** diagnostic study (`src/mamrl/study_forced_bridge.py`, `configs/forced_bridge.json`, `tests/test_forced_bridge.py`) loading ONLY existing verified checkpoints from `runs/` (`runs/exp3b_d031_n10/fits/` and `runs/p3_u4_r3/fits/`, checking `receipt.json` `checkpoint_sha256` + frozen-weight invariance before/after evaluation!) to test THREE sharp cross-project hypotheses connecting `memory-MARL` and `MultiAgent_MetaRL`:

### Part A — `Exp 3B dual_eq_battle` Self-Play Forced Cue, Stochastic Tie-Break & Independent-Label Cross-Play (`N=10` seeds `1001..1010`)
- Load verified 10-seed checkpoints `equiv_aux_yr_n4_b1` and `onehot_aux_yr_s128_aug` from `runs/exp3b_d031_n10/fits/` (exact loader & cyclic next-seed self-play pairing from `study_forensic_audit.py` / `study_exp3b_d031_n10.py`).
- Evaluate `dual_eq_battle` (`T=24`, 8 held-out test permutations, `n_eval_episodes=512`, paired CRN) for `equiv_vs_self_xseed` and `onehot_s128_aug_vs_self_xseed` across **4 conditions**:
  1. `baseline_shared_labels`: exact baseline (both players share the same action-label permutation $\pi_1 = \pi_2$, greedy actions).
  2. `forced_turn1_high_eq_cue` (**Diagnostic Forced-Discovery Analogue**): on **Turn 1 ONLY (`t=0`)**, force BOTH players to play the ground-truth `HighEq (+1.1)` action for that game's permutation, feeding the resulting public observation `(a_1, y_1, r_1)` into each policy's GRU normally; from **Turn 2..24 (`t >= 1`)**, BOTH frozen policies act completely freely!
  3. `stochastic_turn1_tiebreak` (**Unprivileged Symmetry Breaking — zero privileged info!**): on **Turns 1–2 (`t in {0, 1}`)** ONLY, each player takes a uniform random action with probability `eps=0.25` (otherwise greedy); from Turn 3..24 purely greedy!
  4. `independent_partner_labels` (**Direct Test of Label-Bias Cheat**): Player 1 observes the game under permutation $\pi_1$, while Player 2 observes the **exact same underlying `dual_eq_battle` payoff matrix** under an **independent permutation $\pi_2 \ne \pi_1$** (specifically, cyclic shift or derangement from the 8 held-out test permutations so Player 1's index `i` maps to a DIFFERENT role for Player 2: exact physical payoff $R_1(\text{role}_1(a_1), \text{role}_2(a_2))$, and each player receives the partner's action expressed in its OWN label convention or raw partner action index! WAIT — be crystal clear & exact about observation mapping:
     - In a real 2-player game where Player 1 and Player 2 have independent private action numbering $(\pi_1, \pi_2)$, if Player 2 plays its action index $a_2$, Player 1 observes $a_2$ as a raw opponent symbol (since Player 1 does NOT know $\pi_2$!) — OR wait: in `EquivariantDRQN`, `EquivariantDRQN` assumes *shared action semantics* between `prev_self_action` and `prev_opp_action` (its per-action slot `j` receives `one_hot(prev_self)==j` AND `one_hot(prev_opp)==j`!).
     - **CRITICAL MATHEMATICAL CHECK!** Look at `EquivariantDRQN` in `src/mamrl/study_exp3b_equivariant.py` before implementing `independent_partner_labels`! Verify whether `EquivariantDRQN` is equivariant to *simultaneous* permutation $(g(a_1), g(a_2))$ (shared labels) vs *independent* permutation $(g_1(a_1), g_2(a_2))$!
     - If `EquivariantDRQN` is equivariant to simultaneous $(g(a_1), g(a_2))$ (diagonal $S_4$ action), then for `independent_partner_labels` we should ALSO test **`relabeled_partner_asymmetric_obs` vs `shared_obs_asymmetric_seed`** — specifically:
       - If Player 2's action space is relabeled by $\pi_2$ AND each player sees opponent's action in the **shared physical action index** (so both agree on which physical button was pressed, while Player 2's internal index is permuted by $\pi_2$, meaning `onehot` sees different index numbers than Player 1, whereas `equiv` is invariant to its own relabeling!) — THAT cleanly tests whether `onehot`'s `25.87` relies on **Player 1 and Player 2 sharing the exact same internal action-index numbering**!
       - Verify in a unit test that under this exact independent internal relabeling, `EquivariantDRQN`'s physical action trajectory is **100% mathematically identical** to `baseline_shared_labels` (`diff == 0.0`), while `OneHot` changes because it breaks the shared-index Schelling cheat!
- Report: `welfare_mean`, `welfare_median`, `focal_mean`, `opp_mean`, `t_ci_low`, `t_ci_high`, `high_eq_rate_early`, `high_eq_rate_late`, `low_eq_rate_late`, `miscoord_rate_early`, `miscoord_rate_late`, `eq_switch_rate`, `time_to_first_mutual_eq`, `turn1_same_role_rate`.
- Paired contrasts: for each method, `forced_turn1_high_eq_cue - baseline`, `stochastic_turn1_tiebreak - baseline`, `independent_partner_labels - baseline`, AND `equiv - onehot` inside each of the 4 conditions!
- Output CSVs: `results/forced_bridge/tables/exp3b_forced_symmetry_methods.csv` & `exp3b_forced_symmetry_contrasts.csv`.

### Part B — `R3` Forced Oracle Probe Utilization Audit (Direct Analogue of `memory-MARL`'s Forced Discovery!)
- Load verified checkpoints from `runs/p3_u4_r3/fits/`:
  - Clean `N=10` (`1001..1010`): `R3_rl2_ppo_691k`, `R3_drqn_vanilla`, `R3_drqn_aux_yr` at `d=0.0`.
  - Noise `N=5` (`1001..1005`): `R3_drqn_aux_yr` (clean) and `R3_noise_mt_drqn_aux_yr` (noise-matched) at `d ∈ {0.0, 0.3, 0.6}`.
- Compare **2 strictly paired CRN conditions** (`T=24`, `n_eval_episodes=512`, balanced `theta`):
  - `free_rollout`: frozen policy acts freely turns 1..24.
  - `forced_oracle_probe_k4`: on **Turns 1..4 (`t in {0, 1, 2, 3}`)** ONLY, force the exact Bayes-optimal adaptive probe sequence from `ExactDelayedDP('R3')` (at `d=0.0`, this guarantees `100%` exact Bayes identification of $\theta$ by turn 4!), feeding every real public observation `(prev_a, obs_y, r)` into the agent's GRU hidden state; from **Turn 5..24 (`t >= 4`)**, release the frozen policy completely freely!
  - *(Note explicitly in manifest/summary that `forced_oracle_probe_k4` is a **diagnostic Forced-Observation Utilization Probe** parallel to `memory-MARL`'s Forced Discovery, and carries OOD-prefix caveats for policies whose training trajectories rarely visited probe states, e.g., `rl2_ppo`.)*
- Measure: `total_return`, `post_k4_return` (sum of rewards turns 5..24; Bayes optimal max after K=4 id is ~`19.0–20.0`), `post_k4_match_rate` (fraction of turns 5..24 choosing exact matching $X_\theta$), `post_k4_safe_rate` (fraction choosing `S`), `post_k4_wrong_exploit_rate` (fraction receiving `-2.0`), `k4_rule_id_rate` (Layer-1 exact Bayes rule ID rate at K=4 — verifying `1.0` at `d=0.0`!).
- Paired contrasts: `forced_oracle_probe_k4 - free_rollout` for every `(method, d)` with 10k bootstrap + Student-t 95% CI + `k/N` sign counts!
- Output CSVs: `results/forced_bridge/tables/r3_forced_probe_methods.csv` & `r3_forced_probe_contrasts.csv`.

### Part C — Continuous Payoff-Similarity $\lambda$-Sweep (`λ ∈ {0.0, 0.25, 0.50, 0.75, 1.0}`, ZERO Retraining!)
- Interpolate canonical 4×4 symmetric payoff matrices from `src/mamrl/envs/semantic_games.py`:
  $$M(\lambda) = (1 - \lambda) M_{\text{stag\_hunt}} + \lambda M_{\text{target}}$$
  for TWO trajectories across all 8 held-out test permutations:
  1. `stag_to_dual_eq`: `stag_hunt` $\to$ `dual_eq_battle` (coordination $\to$ dual symmetric equilibria)
  2. `stag_to_chicken`: `stag_hunt` $\to$ `chicken_anticoord` (symmetric coordination $\to$ anti-coordination Nash phase transition!)
- At each $\lambda$, compute exact game-theoretic structural metrics:
  - `payoff_cosine_to_stag`: cosine similarity between flattened $M(\lambda)$ and $M_{\text{stag\_hunt}}$
  - `pure_ne_overlap_with_stag`: Jaccard overlap of the set of pure-strategy Nash equilibria of $M(\lambda)$ vs $M_{\text{stag\_hunt}}$ (cleanly pinpointing the Nash phase transition $\lambda^*$!)
  - `best_response_agreement_with_stag`: fraction of opponent actions $a_2 \in \{0,1,2,3\}$ whose best-response set $\arg\max_{a_1} M(\lambda)[a_1, a_2]$ intersects $\arg\max_{a_1} M_{\text{stag}}[a_1, a_2]$!
- Evaluate 4 methods (`N=5` seeds `1001..1005`, matching `pairA`/`pairB`'s 5-seed budget, against `UCB` partner AND `self_xseed`!):
  - `equiv_n2_pairA_b1` (trained ONLY on `stag_hunt + dilemma_tempt` — so `λ=0` is in-dist, `λ=1` is strictly unseen for BOTH trajectories!),
  - `equiv_aux_yr_n4_b1` (4-family equivariant),
  - `onehot_aux_yr_s128_aug` (4-family state-matched + $S_4$-augmented one-hot),
  - `ucb_vs_ucb` (online reference).
- Output CSV: `results/forced_bridge/tables/similarity_lambda_sweep.csv` (plus `similarity_lambda_contrasts.csv` comparing `equiv_n4 - onehot_s128_aug` and `equiv_n4 - equiv_n2_pairA` at each $\lambda$!).

## Output & Integrity Contract
- CLI: `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m mamrl.study_forced_bridge --config configs/forced_bridge.json`
- Strictly zero retraining; verify all loaded checkpoint SHA-256 hashes & frozen weights before/after evaluation; atomic `tmp -> replace` writes; refuse silent overwrite if `results_dir` already populated.
- Outputs under `results/forced_bridge/` (`manifest.json`, `summary.json`, and 6 CSVs in `results/forced_bridge/tables/`).

## Allowed Write Paths
- `src/mamrl/study_forced_bridge.py`
- `configs/forced_bridge.json`
- `tests/test_forced_bridge.py`
- `handoff/reports/TASK-023_forced_bridge_impl.md`

## Validation & Deliverable
- Unit tests in `tests/test_forced_bridge.py` covering:
  1. `independent_partner_labels`: prove mathematically that `EquivariantDRQN` produces **identical** physical actions/welfare vs `baseline_shared_labels`, while `OneHot` does not!
  2. `forced_turn1_high_eq_cue` forces ONLY Turn 1 and releases policies on Turn 2..24; `stochastic_turn1_tiebreak` uses zero privileged info.
  3. `forced_oracle_probe_k4` achieves exact `k4_rule_id_rate == 1.0` at `d=0.0` on `R3` and releases policies cleanly on Turn 5..24 (and verifies PPO/DRQN weights unchanged!).
  4. `similarity_lambda_sweep` exact Nash equilibrium & best-response overlap math on `stag_hunt`, `dual_eq_battle`, and `chicken_anticoord`.
  5. Tiny synthetic end-to-end smoke writing all 6 CSVs + `manifest.json` + `summary.json` into a temp dir.
- Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_forced_bridge.py -v` and confirm ALL PASS.
- Do **NOT** write to `results/` inside this worker task; deliver report (<= 120 lines) to `handoff/reports/TASK-023_forced_bridge_impl.md`.
