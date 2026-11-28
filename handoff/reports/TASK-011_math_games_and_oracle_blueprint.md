# TASK-011: Blueprint for Ordinal Commitment Games, Exact Oracles, U1 Formulation and Schedule

- **Role:** Antigravity-Claude `claude_analyst` · **Status:** PROPOSAL (Lead adoption required) · **Date:** 2026-11-28
- **Scope:** read-only analysis. I computed the Gate-0 numbers below with a throwaway float DP (≈80 LOC, run via stdin, not committed). Before anything is adopted they must be reproduced in `src/mamrl/eval/` with rational arithmetic.

## 0. Design core: a single ordinal action space shared by all families
- **Shared action space** `A = {0,1,2,3}` = commitment level `x` (invest / contribute / propose tier). Partner reply `y ∈ {0..3}` (F1 uses `{0,1}`).
- **No probe button and no button per type.** Each action is an exploit action and an information test at the same time. Every type is a finite-state reactive automaton `(s₀, out_θ(s), δ_θ(s,x))`. Information comes from **monotone predicates over the ordinal level** (`x ≥ τ`, `x = ℓ+1 ≤ C`), plus hidden persistence/patience dimensions that have no matching action.
- **Timing** (same as the existing delayed-response convention): `y_t = out_θ(s_t)` is played at the same time as `x_t`, the reward is `r(x_t, y_t)`, then `s_{t+1} = δ_θ(s_t, x_t)`. The agent sees `y_t` only after it acts.
- **Ordinal caveat:** levels are *not* `S₄`-exchangeable, so Exp 3B's equivariant package does not apply directly. Use state-matched One-Hot GRU (whatever P1 settles on). An optional stage-5 test with permuted labels should be pre-registered as an expected negative.

## 1. Three game families (exact equations)
**F1 Trust Ladder** (asymmetric delegation; hidden reciprocity threshold plus trust-building streak)
- Type `θ = (τ, L)`, `τ ∈ {1,2,3,∞}` (∞ = exploiter, prior 1/4), `L ∈ {1,2}`, uniform over 8 types.
- Partner state `n` = run of consecutive `x ≥ τ`, capped at `L`. `δ: n' = min(L, n+1)·1[x≥τ]`. `out: y = 1[τ<∞ ∧ n ≥ L]`.
- `r_F = 0.2·1[x=0] − 0.5·x·1[x>0] + 2.0·y`. Counterpart: `r_O = 1.5·x_{t−1} − 1.2·y`.
- **Why probing is non-myopic:** a return comes `L` turns after a costly streak, so a myopic agent never invests. Over-investing wastes `0.5(x−τ)` per turn, so the agent has to search for the *minimal* sufficient level. Dropping below `τ` resets the streak, so searching downward is risky.

**F2 Grim Public Goods** (reputation; the safe-looking action is the irreversible one)
- Types: `match` (`y=x_{t−1}`), `gen` (`y=min(3,x_{t−1}+1)`), `grim1`, `grim2` (`y=3` while every past `x ≥ τ`, otherwise 0 forever), `free` (`y=0`), `sucker` (`y=2`). Uniform prior.
- Every type opens with `y₁ = 1`, so there is no passive information at t=1.
- `r_F = −0.2x + 0.8y`. Counterpart is symmetric: `r_O = −0.2y + 0.8x`.
- **Mechanic:** greedy `x=0` triggers grim permanently. Information has to be gathered *from above*: high opening, then a cautious descent that trades discriminating match/gen/grim against the risk of breaking grim.

**F3 Stag-Hunt Escalation** (multi-stage barrier; the Stage-Lock successor without a `P` button)
- Type `θ = (C, m)`, ceiling `C ∈ {0..3}`, patience `m ∈ {1,2,3}`, 12 types uniform. Partner state `(ℓ, k)` with `y = ℓ`.
- Transitions:
  - Leading (`x = ℓ+1 ≤ C`) for `m` consecutive turns promotes `ℓ → ℓ+1`.
  - `x < ℓ` demotes `ℓ → x`.
  - Anything else resets `k`.
- `r_F = u_x` if `x ≤ y`, else `−0.4x`, with `u = (0.2, 0.8, 1.6, 2.6)`.
- **Mechanic:** leading is costly signalling that both reveals `C` (information) and moves the partner up (shaping). The optimal depth depends on the horizon.

## 2. Gate-0 prototype results (exact expectimax over consistent type sets, T = 48)
| Family | Bayes-Opt | Greedy (Bayes-myopic) | Best blind open-loop | Clairvoyant | **VoI** (Bayes − blind) | Types with VoI > 0 | Opening Bayes / greedy | Belief nodes |
|---|---|---|---|---|---|---|---|---|
| F1 | **33.50** | 9.60 | 9.60 | 37.05 | **+23.90** | 6/8 | `1` / `0` ✔ | 5,856 |
| F2 | **73.80** | 19.60 | 63.47 | 76.00 | **+10.33** | 3/6 | `2` / `0` ✔ | 1,878 |
| F3 | **49.97** | 9.60 | 22.20 | 54.50 | **+27.77** | 9/12 | `1` / `0` ✔ | 4,521 |

- **The best opening changes with the horizon, which is the "information requirement scales with T" control:**
  - F1 opens `0 → 2 → 3 → 1` at `T = 4 / 8 / 16 / 48`: none, then a descending search, then an ascending search.
  - F3 opens `0 → 1`. VoI is exactly 0 at `T=4` in both F1 and F3.
- **Shaping vs. information, measured exactly.** Shaping value = `V_cont − V_restored(K)`, where `V_restored(K)` is a planner that knows the partner state will be reset at turn K and keeps its posterior:

  | Family | K=4 | K=8 | Reading |
  |---|---|---|---|
  | F1 | +0.70 | +1.10 | mostly information |
  | F2 | −0.30 | −0.10 | the reset un-breaks grim |
  | F3 | +3.87 | +5.97 | mostly shaping |

  So the three families deliberately span the information-vs-shaping axis, which is the decomposition AGENTS.md requires.
- **Honest weak spot:** in F2 a blind policy is already strong (63.47). F2 mainly tests catastrophe avoidance; its information value is only about 14% of Bayes-Opt.
- **Tractability proof sketch.** Fixed-rule types are deterministic automata, so the belief equals the set of consistent `(type, internal-state)` pairs.
  - The node count is at most `T · |Θ| · Π_θ|S_θ|` restricted to reachable pairs: F1 has `|S|≤3`, F2 has `≤5`, F3 has `≤12`.
  - All 12 Gate-0 sweeps (`T ∈ {4,8,16,48}` × F1–F3) finished in about 2 s in pure Python.
  - Rational `Fraction` arithmetic would be the same algorithm, at most about 50× slower. That is fine.
- **Proposed module:** one generic `AutomatonBayesDP(types, init, out, step, reward, T)` in `src/mamrl/eval/`. It also serves as the structure-informed planner `structural_model_og`, labelled "model class known" per the roundtable.

## 3. U2: online learning partners that break fixed structural planners
- **Learners:**
  - **F1:** tabular Q-learner choosing `y ∈ {keep, return}`. State `σ = min(x_{t−1}, 3)`, reward `r_O + β·x_t` (reciprocity preference `β` hidden).
  - **F3:** Q-learner or Expected SARSA over levels, trained on the transposed stag-hunt payoff. Patience `m` then *emerges* from the learning rate `α`.
  - **Arm-UCB partner** for both.
  - Hidden learner parameters: `α ∈ {0.1, 0.3, 0.5}`, `Q₀` grid, `β ∈ {0, 0.5}`.
- **Why fixed planners break (falsifiable before any training):**
  - Under a learner, the likelihood of the observed sequence `P(y_{1:t} | θ_fixed)` hits 0 for *every* fixed type. The consistent set empties at a support-collapse turn `t_∅`, after which the structure-informed DP has no valid posterior.
  - An ε-smoothed version would instead commit to the wrong maximum-likelihood type.
  - **U2 Gate-0b (simulation only, minutes):** declare U2 testable only if `P(t_∅ ≤ 16) ≥ 0.5` *and* the learner-clairvoyant value exceeds the fixed-DP planner's realised return by `≥ 10%`.
- **Oracle under learners:**
  - A greedy learner with quantized Q (grid 1/8, clipped) is still a finite deterministic automaton, so the same DP stays exact for a single known type. That gives a clairvoyant upper bound.
  - The Bayes value over learner types should be reported as a bracket `[PBVI or MCTS lower bound, clairvoyant upper bound]`, like Exp 5A Diag 1A. Do **not** call it "exact" for T=48.
- **Cheapest first step:** cross existing fixed-partner checkpoints with the learner partners at eval time only (zero training cost). Compare Continuous vs Restored and report counterpart return.

## 4. U1: multi-family training with a context-conditioned auxiliary gate
**The §17.2 caveat.** RL² weights `φ` are frozen at test time, and the auxiliary heads and gate sit outside the policy path. So a gate can only matter **through the representation `φ` learned during meta-training**. It must not be framed as test-time objective selection.

- **Global gate:**
  `∇_φ ℒ = Σ_f Σ_t [∇ℓ^RL_{f,t} + Σ_i w_i ∇ℓ^i_{f,t}]`
  One `w_i` has to compromise between families: an auxiliary loss can help F1 (`cos(∇ℓ^i, ∇ℓ^RL) > 0`) and hurt F2.
- **Context gate:**
  `w_{i,t} = softmax_i(g_ψ(sg[h_t]))`
  `h_t` identifies the family *in context* after a few turns, with no privileged label. This gives a per-family, per-stage weighting of the *training* gradient and reduces the cross-family conflict term `Σ_{f≠f'} ⟨g_f, g_{f'}⟩⁻`.
- **Training ψ (cheap version):** regress `g_ψ` onto per-timestep targets
  `w*_{i,t} ∝ relu(cos(∇_{h_t} ℓ^i_t, ∇_{h_t} ℓ^RL_t))`
  These are **activation-space** gradients, computed per sample, so no per-sample parameter gradients are needed. This replaces the current global cosine heuristic.
- **U3 bilevel version (pilot only, one family pair):**
  `φ' = φ − α∇_φ Σ_i w_i(h)ℓ^i`, then `ψ ← ψ − β∇_ψ ℓ^TD_val(φ')`.
- **Test-time diagnostic only:** log `w(h_t)` at evaluation as a readout of which prediction the network treats as relevant. Prediction for F3: weight shifts from `pred_opp_action` toward `pred_self_reward` once the ceiling is identified.
- **Auxiliary candidates (all public):**
  - `pred_opp_action ŷ_{t+1}`
  - `pred_self_reward r̂_t`
  - `pred_opp_reward r̂^O_t` — **needs a Lead decision:** only include it if counterpart payoff is part of the public observation for *all* methods.
  - `pred_2step_return r_t + r_{t+1}`
  - `pred_partner_shift 1[y_{t+1} ≠ y_t]`
  - Two dimension-matched **distractors:** i.i.d. Bernoulli noise, and `y` shuffled across the batch.
- **Arms** (train on F1+F2+F3 with constants re-drawn ±25%; test on held-out constants and `T=64`):
  - `vanilla`, `aux_yr`, `uniform`, `global_gate`, `dyn_gate`
  - controls: `masked`, `prior_only`
  - privileged diagnostic ceiling: `family_oracle_gate`
- **Pre-registered criteria.** Primary endpoint: Bayes-normalised return `ρ = (R − R_greedy)/(R_Bayes − R_greedy)`, averaged over families.
  - **Precondition:** at least 10% of cross-family gradient pairs conflict under `uniform`. Otherwise U1 is `NOT_TESTABLE`.
  - **Positive:** `dyn − global ≥ +0.05ρ`, seed t-CI excludes 0, at least 4/5 seeds, **and** family-averaged gates differ (JS ≥ 0.05). Without the gate difference, a return gain cannot be attributed to per-family selection.
  - **Null/negative:** CI includes 0, or `dyn ≤ global`. That would be consistent with the `INCONCLUSIVE` auxiliary result in Exp 3B; report it as "context conditioning unnecessary".
  - **Harm-avoidance:** distractor weight ≤ 10% in both gates. Report mean, median, win-rate, early AUC and counterpart return for every arm.

## 5. Schedule (pre-freeze about Dec 8; deadlines Dec 17 / Dec 20)
| Window | Work | Fits | 5-stage slot |
|---|---|---|---|
| Nov 28–30 | **P2** re-seal plus behavioural metrics (TASK-010) · **P1** launch (25 fits) · implement F1–F3 env and `AutomatonBayesDP` · rational Gate-0 report | 25 + re-seal | 1 Availability |
| Dec 1–3 | **Exp 6A** single-family (F1, F3; F2 if compute allows): `vanilla / aux_yr / masked / prior_only` plus UCB, greedy, random, memory-reset, oracle · **P3** `rl2_ppo` 691k in background (or scope out RL² claims) | 40–60 + 5 | 2 Acquisition · 4 Utilization |
| Dec 3–6 | **U1** (5 arms × 5 seeds, plus controls if time) · **U2** eval-only on Exp 6A checkpoints plus Gate-0b | 25 | 3 Representation · 5 Generalization |
| Dec 7–8 | Freeze: seed t-intervals, `k/N`, median/IQR, seal | — | — |
| Dec 9–20 | Report figures (funnel), video + quiz by Dec 17, report + zip (≤ 5 MB) by Dec 20 | — | — |

- **Cut order if behind:**
  1. U3 bilevel → pilot only
  2. U4 matched-noise training → scope out (keep Exp 3A/5A as the stage-5 evidence)
  3. F2 → keep only as a Gate-0 and eval family
  4. U2 matched-learner training → eval-only stays
  5. U1 `family_oracle_gate`
- **Never cut:** P1, P2, the F1/F3 Gate-0 tables, Exp 6A `vanilla / aux_yr / masked / prior_only`.
- **Main risk:** whether DRQN reaches F1's ascending-search optimum at T=48 is unknown. If Exp 6A shows a 0% stage-2 reach (like Exp 4), report it as a stage-2 acquisition failure under certified VoI. That is a valid negative result, not a reason to retune the environment.
