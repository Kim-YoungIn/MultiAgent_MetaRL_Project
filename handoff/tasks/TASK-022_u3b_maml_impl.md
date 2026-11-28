# Task Brief: `TASK-022` — Track 2 (`U3-B`): Exact 2nd-Order MAML vs 1st-Order FOMAML vs Online-FT vs Frozen In-Context DRQN

- **Task ID:** `TASK-022`
- **Assigned Agent:** `Codex CLI`
- **Assigned Role:** `experiment_worker`
- **Status:** `READY`
- **Priority:** `HIGH`

## Objective
Implement a mathematically rigorous, unit-tested study (`src/mamrl/study_u3b_maml_vs_incontext.py`, `configs/u3b_maml_vs_incontext.json`, `tests/test_u3b_maml_vs_incontext.py`) comparing **test-time weight-adaptation Meta-RL (exact 2nd-order double-gradient MAML & 1st-order FOMAML)** against **naive test-time fine-tuning (`online_ft`)** and **frozen in-context Meta-RL (`incontext_frozen`)** under **matched architecture, matched training transitions, and matched $K$-shot test-time interactions** on TWO OOD-shift benchmarks (reusing existing Gate-0-verified environments with ZERO new environment modules):

### Track 2A — `R3` Observation-Reliability Shift (`r3_noise_shift`, `T=24`, 5 seeds `1001..1005`)
- **Task Distribution:** Each task $\mathcal{T}_d$ is `R3` (`VectorizedDelayedResponseEnv`, `T=24`, 8 actions, 4 symbols) under symmetric symbol-flip observation noise rate $d$ (exact channel from `study_p3_u4_r3.py`, uncorrupted reward $r_t$!).
  - **Meta-Training Tasks:** $d \in \{0.0, 0.15, 0.30, 0.45\}$ (uniformly sampled per task).
  - **Evaluation Tasks:** In-distribution $d \in \{0.0, 0.30\}$ and **strictly held-out OOD** $d \in \{0.60, 0.75\}$!
- **Shared Architecture (strictly unprivileged public obs, identical across all 4 neural methods):**
  - `GRU(obs_dim=15, hidden_dim=64)` + `q_head(64 -> 8)` + `pred_y(64+8 -> 4)` + `pred_r(64+8 -> 1)` (same public encoder as `study_p3_u4_r3.py`: prev self action one-hot 8, prev opp symbol one-hot 4, prev self reward / 2.0, `is_start`, `t/T`).
- **4 Matched Neural Paradigms (EXACT same total environment transitions per seed!):**
  1. `incontext_frozen`: Standard multi-task `DRQN + Aux(y, r)` trained across `d ∈ {0.0, 0.15, 0.30, 0.45}`. At test time, weights stay **frozen** for all $K \in \{0, 1, 2, 4, 8\}$ (only GRU hidden state $h_t$ resets each episode).
  2. `online_ft`: Uses the **EXACT SAME pretrained checkpoint** as `incontext_frozen` (`K=0` identical!), and at test time runs the exact same $M_{\text{eval}}$-step inner weight adaptation (`TD + Aux(y, r)`) on the $K$ collected live support episodes!
  3. `fomaml_drqn`: Optimization-based Meta-RL trained with episodic support/query task splits ($\mathcal{D}_{\text{sup}}(\mathcal{T}_d) \to \theta'(\mathcal{T}_d) \to \mathcal{D}_{\text{qry}}(\mathcal{T}_d)$) using **1st-order detached** inner steps (`create_graph=False` — drops 2nd-order Hessian term!).
  4. `maml2_drqn`: Identical to `fomaml_drqn` in EVERY respect (same tasks, episodes, inner loss `TD + Aux(y, r)`, inner step size $\alpha_{\text{in}}$, inner steps $M_{\text{in}}=2$, outer Adam optimizer, transition budget) EXCEPT differentiating **through all $M_{\text{in}}=2$ inner steps with `create_graph=True`** (exact 2nd-order Hessian-vector products via `torch.func.functional_call` on CPU!).
- **Unprivileged Non-Neural References:** `prior_only` (`+4.80` safe floor) and `arm_ucb` (online arm-independent UCB evaluated across $K$-shot + query!).

### Track 2B — `Exp 3B` Unseen Permutation & Unseen Game Family Few-Shot Adaptation (`semantic_fewshot`, `T=24`, 5 seeds `1001..1005`)
- **Task Distribution:** `src/mamrl/envs/semantic_games.py` (`build_semantic_bank(n_sem_train=4)`), playing against online `UCB` partner (exact opponent from `study_exp3b_controls.py`).
  - **Meta-Training Tasks:** Each task $\mathcal{T}_g$ is a single `(family, perm)` game from `in_dist` (4 training families × 16 training perms = 64 distinct tasks).
  - **Evaluation Tasks (Strictly Held-Out):** `unseen_perm` (4 families × 8 held-out perms) and **`unseen_family`** (`dual_eq_battle` × 8 held-out perms — brand-new 5th game family!).
- **Shared Architecture:** Standard `OneHot-GRU(obs_dim=11, hidden_dim=64)` + `q_head(64 -> 4)` + `pred_y(64+4 -> 4)` + `pred_r(64+4 -> 1)` (NO built-in $S_4$ equivariance — intentionally testing whether test-time weight adaptation via 2nd-order MAML rescues non-equivariant agents on unseen permutations and unseen families!).
- **Same 4 Matched Neural Paradigms (`incontext_frozen`, `online_ft`, `fomaml_drqn`, `maml2_drqn`)** + `ucb_vs_ucb` baseline!

## Mandatory Mathematical & Engineering Requirements
1. **Exact 2nd-Order MAML Core (`maml_meta_step`):**
   - Run strictly on CPU (`torch.set_num_threads(1)` per worker, `mp.get_context("spawn")`) so `nn.GRU` double-backward is exact and deterministic.
   - Inner adaptation objective on support batch $\mathcal{D}_{\text{sup}}$ (strictly unprivileged public trajectory data, Double-DQN targets computed under `torch.no_grad()` from frozen `target_net` + detached online Q):
     $$\mathcal{L}_{\text{inner}}(\theta; \mathcal{D}_{\text{sup}}) = \mathcal{L}_{\text{TD}}(\theta; \mathcal{D}_{\text{sup}}) + \lambda_{\text{y}} \mathcal{L}_{y}(\theta; \mathcal{D}_{\text{sup}}) + \lambda_{\text{r}} \mathcal{L}_{r}(\theta; \mathcal{D}_{\text{sup}})$$
   - Perform $M_{\text{in}} \ge 1$ differentiable inner SGD steps (`inner_steps=2` default) via `torch.func.functional_call`:
     - `grads = torch.autograd.grad(loss_in, tuple(fast.values()), create_graph=second_order, allow_unused=True)`
     - Smooth differentiable global-norm clipping (`max_inner_grad_norm=5.0`) so `create_graph=True` stays exact and finite-difference-verifiable!
     - `fast = {k: p - inner_lr * g * clip_coef ...}` (for `second_order=False` FOMAML: detach `fast` before evaluating query loss or use `create_graph=False` and standard FOMAML gradient `autograd.grad(L_qry(fast_detached), fast_detached)` mapped back to `theta`! Verify carefully: in FOMAML, $\nabla_\theta^{\text{FO}} = \nabla_{\theta'} \mathcal{L}_{\text{qry}}(\theta')$, whereas in exact 2nd-order MAML, $\nabla_\theta^{\text{MAML2}} = \nabla_{\theta'} \mathcal{L}_{\text{qry}}(\theta') \cdot \frac{\partial \theta'}{\partial \theta}$! Make sure `fomaml` computes the true FOMAML outer gradient `d L_qry / d theta'` rather than zero!).
   - Outer query loss on strictly disjoint query episodes $\mathcal{D}_{\text{qry}}$ from the **same task $\mathcal{T}_i$** (`same_task`, disjoint episodes!):
     $$\mathcal{L}_{\text{outer}}(\theta) = \frac{1}{B_{\text{tasks}}} \sum_{i=1}^{B_{\text{tasks}}} \mathcal{L}_{\text{inner}}\big(\theta'_i(\theta); \mathcal{D}_{\text{qry}}(\mathcal{T}_i)\big)$$
   - Average meta-gradients across a meta-batch of $B_{\text{tasks}}$ tasks (`meta_batch_tasks=4` per outer step), apply `Adam(lr=outer_lr)` with `clip_grad_norm_(..., 5.0)` and Polyak target update `tau=0.05`!
2. **Exact Transition Budget Parity (Critical Fairness Rule!):**
   - `incontext_frozen` / `online_ft`, `fomaml_drqn`, and `maml2_drqn` MUST consume the **EXACT same total number of offline training environment transitions** per seed (asserted in unit tests AND logged in `receipt.json`!):
     - Example clean budget (fast on 5 CPU workers, ~10–15 min total for all 30 fits = 2 tracks × 3 trained models × 5 seeds; note `online_ft` reuses `incontext_frozen`'s verified checkpoint!):
       - Track 2A (`r3_noise_shift`): `240` iterations × `4` tasks/iter × `(8 support + 8 query = 16 episodes/task)` × `24` turns = **`368,640` transitions** (with warmup/eps-decay replay per task for `incontext_frozen` AND task-conditioned replay pools for `fomaml`/`maml2` so off-policy exploration coverage is equally strong for all 3!).
       - Track 2B (`semantic_fewshot`): `200` iterations × `4` tasks/iter × `(8 support + 8 query = 16 episodes/task)` × `24` turns = **`307,200` transitions**.
     - **Important off-policy MAML design detail:** In RL, collecting fresh on-policy episodes with an untrained Q-network has weak exploration early on! Using **per-task circular replay buffers** (collecting `support+query` episodes with $\varepsilon$-greedy decay into task $i$'s buffer, then sampling disjoint support (`K_sup=8`) and query (`K_qry=8`) minibatches from task $i$'s buffer for each inner/outer meta-step!) gives BOTH `incontext_frozen` AND `fomaml`/`maml2` identical exploration data AND low-variance off-policy TD/Aux gradients!
3. **Honest $K$-Shot Test-Time Evaluation Protocol (`K ∈ {0, 1, 2, 4, 8}`):**
   - For each evaluation task (paired CRN seeds across all methods!):
     1. Collect $K$ live online support episodes sequentially with the current policy (for `K > 0`, using a small evaluation exploration floor `eval_adapt_eps=0.10` during support collection OR greedy — test `eval_adapt_eps=0.10` on support episodes so weight-adapting methods actually see informative trajectories, and **include the actual support episode rewards in `cumulative_cost_inclusive_return`!**).
     2. Adapt a fresh copy of model weights $\theta \to \theta'_K$ via $M_{\text{eval}}$ (`2` or `4`, matching `inner_lr`) inner gradient steps on the $K$ support episodes (`incontext_frozen` skips this step and keeps $\theta$ frozen!).
     3. Evaluate adapted policy greedily (`eps=0.0`) on `E_query` (`16` query episodes per task instance × `16` task instances = `256` paired query episodes per `(seed, condition)`!).
   - Report BOTH:
     - **`query_mean_return` / `query_median`** (post-adaptation performance after $K$ support episodes),
     - **`cumulative_avg_return`** (mean per-episode return over ALL $K$ support + $E_{\text{query}}$ query episodes, strictly including adaptation cost!),
     - **`adapt_gain_k_minus_0`** (`query_return(K) − query_return(0)`),
     - **`support_mean_return`**, **`opp_return`**, **`param_delta_l2`** (`||theta'_K - theta||_2`), **`hessian_grad_diff_norm`** (logged periodically during `maml2` training: `||grad_maml2 - grad_fomaml||_2 / (||grad_maml2||_2 + 1e-8)` proving 2nd-order term stays active throughout training!).
4. **Output Contract (`results/u3b_maml_vs_incontext/`):**
   - Compact CSVs under `results/u3b_maml_vs_incontext/tables/`:
     - `r3_maml_methods.csv` (per `noise_d ∈ {0.0, 0.30, 0.60, 0.75}` × `K ∈ {0, 1, 2, 4, 8}` × `method`)
     - `r3_maml_contrasts.csv` (paired contrasts at `K=0, 4, 8`: `maml2 − fomaml`, `maml2 − online_ft`, `maml2 − incontext_frozen`, `online_ft − incontext_frozen`, `fomaml − incontext_frozen`, with 10k bootstrap + Student-t 95% CI + `k/5` sign counts + 4-way verdict)
     - `semantic_maml_methods.csv` (per `suite ∈ {unseen_perm, unseen_family}` × `K ∈ {0, 1, 2, 4, 8}` × `method`)
     - `semantic_maml_contrasts.csv` (same paired contrasts!)
   - Plus `manifest.json`, `summary.json`, atomic checkpoints/receipts/curves in `runs/u3b_maml_vs_incontext/`, SHA-256 atomic resume, `mp.get_context("spawn")`.
5. **Mandatory Unit Tests (`tests/test_u3b_maml_vs_incontext.py`):**
   - **Test 1 (Float64 Finite-Difference Exactness of 2nd-Order MAML `M=2`):** Verify `maml_meta_step(..., second_order=True, inner_steps=2)` analytical gradient $\nabla_\theta \mathcal{L}_{\text{outer}}$ matches central finite difference (`eps=1e-6` in `float64`) with **`rel_err < 1e-5`** on `nn.GRU` model!
   - **Test 2 (2nd-Order MAML vs FOMAML Non-Zero Difference):** Explicitly assert `||grad_maml2 - grad_fomaml||_2 > 1e-6` AND assert `fomaml` gradient is non-zero and equals `autograd.grad(L_qry(fast_detached), fast_detached)`!
   - **Test 3 (Exact Transition Budget Parity & Support/Query Disjointness):** Verify `incontext_frozen`, `fomaml_drqn`, `maml2_drqn` consume identical offline transitions, `sup_idx ∩ qry_idx = ∅`, and `online_ft` at `K=0` equals `incontext_frozen` identically!
   - **Test 4 (Tiny End-to-End Smoke + Atomic Resume + All 4 CSVs):** Run full `run_study()` on a tiny temp config (2 seeds, tiny iters/episodes), verify all 4 CSVs + required columns (`t_ci_low`, `t_ci_high`, `verdict`, `cumulative_avg_return`, `param_delta_l2`, `hessian_grad_diff_norm`), and re-run to verify SHA-256 atomic resume skips retraining!

## Allowed Write Paths
- `src/mamrl/study_u3b_maml_vs_incontext.py`
- `configs/u3b_maml_vs_incontext.json`
- `tests/test_u3b_maml_vs_incontext.py`
- `handoff/reports/TASK-022_u3b_maml_impl.md`

## Validation & Deliverable
- Run `CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m unittest tests/test_u3b_maml_vs_incontext.py -v` and confirm ALL tests PASS.
- Do **NOT** launch the full 5-seed production study inside this worker task; include a timed single-iteration throughput estimate in `handoff/reports/TASK-022_u3b_maml_impl.md` (<= 120 lines).
