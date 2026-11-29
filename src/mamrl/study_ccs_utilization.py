"""Stage 2 study: Counterfactual Context-Sensitivity (CCS) for IWL shortcut suppression.

Tests two zero-extra-parameter, zero-auxiliary-label, environment-agnostic losses:
  1. `ccs_difftd_loss` (Cross-Episode Same-Action Differential TD):
     Cancels context-blind constant averages (IWL shortcuts) by matching pairwise
     Q-value differences (Q(h_i, a) - Q(h_j, a)) to target differences (G_i - G_j)
     across distinct episodes choosing the same action a.
  2. `ccs_mi_loss` (Batch Context-Action Mutual Information):
     Maximizes I(A_t; H_t) = H(mean_i p_{i,t}) - mean_i H(p_{i,t}), which is zero
     for BOTH collapsed constant IWL policies and uniform random policies, and
     positive only when distinct histories induce distinct confident actions.

Evaluated across three complementary tracks (N=5 seeds):
  - Track 1 (R3 active probing + Layer 2 oracle_dp prefix utilization, 691.2k budget):
    DRQN (vanilla, ccs_difftd, ccs_mi, ccs_both, aux_yr) + PPO (vanilla, ccs_mi).
  - Track 2 (Exp 4 Multi-Barrier identical SHA-256 offline replay, 215,040 transitions):
    offline DRQN (vanilla, aux_yr, ccs_difftd, ccs_difftd_aux) + StructuralPlanner.
  - Track 3 (Exp 6A F1 trust_ladder vs F3 stag_escalation two-sided safety control):
    DRQN (vanilla, ccs_difftd, ccs_mi, aux_yr) — tests whether context sensitivity
    helps F1 (beneficial feedback) while potentially hurting F3 (noisy early feedback).

Strictly unprivileged: zero task specs, hidden types, or oracle labels enter any
trained policy or CCS loss.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from mamrl import study_exp4_multibarrier as mb
from mamrl import study_exp6_ordinal as ordinal
from mamrl import study_review_reinforcements as rev
from mamrl.agents.baselines_v3 import BayesOptimalPolicyV3, NeuralRL2PolicyV3
from mamrl.agents.drqn_rl2 import (
    NeuralDRQNPolicyV3, RecurrentQNet, compute_aux_losses)
from mamrl.agents.ppo_rl2 import (
    N_ACTIONS, N_OPP_SYMBOLS, OBS_DIM, RecurrentActorCritic, _compute_gae,
    encode_obs_batch)
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv
from mamrl.envs.ordinal_games import VectorizedOrdinalGameEnv
from mamrl.study_p3_u4_r3 import student_t_ci
from mamrl.study_reliability_sweep import _atomic_write_json, _git_commit, _write_csv
from mamrl.study_u3b_maml_vs_incontext import _atomic_torch, _digest, _fingerprint

R3_DRQN_METHODS = (
    'r3_drqn_vanilla',
    'r3_drqn_ccs_difftd',
    'r3_drqn_ccs_mi',
    'r3_drqn_ccs_both',
    'r3_drqn_aux_yr',
)
R3_PPO_METHODS = ('r3_ppo_vanilla', 'r3_ppo_ccs_mi')
R3_ALL_METHODS = R3_DRQN_METHODS + R3_PPO_METHODS
R3_CONTRASTS = (
    ('r3_drqn_ccs_difftd', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_mi', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_both', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_difftd', 'r3_drqn_aux_yr'),
    ('r3_drqn_ccs_both', 'r3_drqn_aux_yr'),
    ('r3_ppo_ccs_mi', 'r3_ppo_vanilla'),
)

EXP4_METHODS = (
    'exp4_offline_vanilla',
    'exp4_offline_aux_yr',
    'exp4_offline_ccs_difftd',
    'exp4_offline_ccs_difftd_aux',
    'exp4_structural_planner',
)
EXP4_CONTRASTS = (
    ('exp4_offline_ccs_difftd', 'exp4_offline_vanilla'),
    ('exp4_offline_ccs_difftd', 'exp4_offline_aux_yr'),
    ('exp4_offline_ccs_difftd_aux', 'exp4_offline_aux_yr'),
    ('exp4_offline_ccs_difftd_aux', 'exp4_offline_vanilla'),
)

EXP6_METHODS = ('exp6_vanilla', 'exp6_ccs_difftd', 'exp6_ccs_mi', 'exp6_aux_yr')
EXP6_CONTRASTS = (
    ('exp6_ccs_difftd', 'exp6_vanilla'),
    ('exp6_ccs_mi', 'exp6_vanilla'),
    ('exp6_ccs_difftd', 'exp6_aux_yr'),
    ('exp6_ccs_mi', 'exp6_aux_yr'),
)


def ccs_difftd_loss(
    q_sa: torch.Tensor,
    targets: torch.Tensor,
    actions: torch.Tensor,
    *,
    outcome_weight: float = 1.0,
    start_t: int = 0,
) -> torch.Tensor:
    """Cross-episode same-action differential TD loss.

    Exactly invariant to context-blind action-dependent shifts q_{i,t} -> q_{i,t} + c_t(a_{i,t}).
    Uses strictly public chosen Q values, stop-gradient TD targets, and public actions.
    """
    if outcome_weight < 0.0:
        raise ValueError('outcome_weight must be nonnegative')
    b, t_len = q_sa.shape
    if b < 2 or start_t >= t_len:
        return q_sa.sum() * 0.0

    # (T', B) for clean vectorized pairwise comparison within each turn
    q_t = q_sa[:, start_t:].transpose(0, 1)
    g_t = targets[:, start_t:].detach().transpose(0, 1)
    a_t = actions[:, start_t:].transpose(0, 1)

    eye = torch.eye(b, dtype=torch.bool, device=q_sa.device)
    same_act = (a_t.unsqueeze(2) == a_t.unsqueeze(1)) & (~eye.unsqueeze(0))
    dq = q_t.unsqueeze(2) - q_t.unsqueeze(1)
    dg = g_t.unsqueeze(2) - g_t.unsqueeze(1)
    weights = (1.0 + outcome_weight * dg.abs()) * same_act.to(q_sa.dtype)
    denom = weights.sum()
    if float(denom.detach().item()) <= 0.0:
        return q_sa.sum() * 0.0
    pair_err = F.smooth_l1_loss(dq, dg, reduction='none')
    return (weights * pair_err).sum() / denom


def ccs_mi_value(
    logits_or_q: torch.Tensor,
    *,
    temperature: float = 1.0,
    start_t: int = 0,
) -> torch.Tensor:
    """Batch empirical mutual information I(A_t; H_t) = H(mean_i p_{i,t}) - mean_i H(p_{i,t}).

    Zero for both constant IWL policies and uniform random policies; strictly positive
    only when distinct episode histories induce distinct confident action distributions.
    """
    if temperature <= 0.0:
        raise ValueError('temperature must be positive')
    b, t_len, _ = logits_or_q.shape
    if b < 2 or start_t >= t_len:
        return logits_or_q.sum() * 0.0
    scaled = logits_or_q[:, start_t:, :] / float(temperature)
    log_p = F.log_softmax(scaled, dim=-1)
    p = log_p.exp()
    h_cond = -(p * log_p).sum(dim=-1).mean(dim=0)  # (T',)
    p_bar = p.mean(dim=0).clamp_min(1e-12)         # (T', A)
    h_marg = -(p_bar * p_bar.log()).sum(dim=-1)    # (T',)
    return (h_marg - h_cond).clamp_min(0.0).mean()


def marginal_action_entropy_np(actions: np.ndarray, n_actions: int, start_t: int = 0) -> float:
    """Discrete marginal action entropy H(A_t) after start_t across episodes (nats).

    Note: this measures marginal action diversity H(A_t), NOT conditional mutual
    information I(A_t; H_t) (which equals H(A_t) only for deterministic policies).
    """
    sub = actions[:, start_t:]
    if sub.size == 0:
        return 0.0
    entropies = []
    for t in range(sub.shape[1]):
        counts = np.bincount(sub[:, t], minlength=n_actions).astype(np.float64)
        probs = counts / max(1.0, counts.sum())
        nz = probs[probs > 0.0]
        entropies.append(float(-(nz * np.log(nz)).sum()))
    return float(np.mean(entropies))


def _paired_contrast(left_seed_eps: np.ndarray, right_seed_eps: np.ndarray, cfg: dict) -> dict:
    """Paired seed-then-episode hierarchical bootstrap + Student-t CI over training seeds."""
    diffs = np.asarray(left_seed_eps, dtype=np.float64) - np.asarray(right_seed_eps, dtype=np.float64)
    seed_means = diffs.mean(axis=1)
    t_info = student_t_ci(seed_means)
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    n_s, n_e = diffs.shape
    boot = np.empty(cfg['n_bootstrap'], dtype=np.float64)
    for b in range(cfg['n_bootstrap']):
        s_idx = rng.integers(0, n_s, size=n_s)
        e_idx = rng.integers(0, n_e, size=(n_s, n_e))
        boot[b] = diffs[s_idx[:, None], e_idx].mean()
    lo_b, hi_b = np.percentile(boot, [2.5, 97.5])
    lo = min(float(lo_b), t_info['t_ci_low'])
    hi = max(float(hi_b), t_info['t_ci_high'])
    delta = float(cfg['delta_return'])
    verdict = (
        'SUPPORTED_POS' if lo > delta else
        'SUPPORTED_NEG' if hi < -delta else
        'RESOLVED_NULL' if (lo >= -delta and hi <= delta) else
        'INCONCLUSIVE'
    )
    pos = int((seed_means > 1e-12).sum())
    neg = int((seed_means < -1e-12).sum())
    tie = int(len(seed_means) - pos - neg)
    return dict(
        mean_difference=float(seed_means.mean()),
        bootstrap_ci_low=float(lo_b),
        bootstrap_ci_high=float(hi_b),
        **t_info,
        positive_seeds=pos, negative_seeds=neg, tie_seeds=tie,
        sign_count=f'{pos}/{len(seed_means)}',
        verdict=verdict,
        independent_unit='training_seed',
    )


# ---------------------------------------------------------------------------
# Track 1: R3 DRQN (vanilla / ccs_difftd / ccs_mi / ccs_both / aux_yr) & PPO
# ---------------------------------------------------------------------------

def train_r3_drqn_ccs(rcfg: dict, method: str, seed: int) -> tuple[RecurrentQNet, list[dict], int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    qnet = RecurrentQNet(OBS_DIM, rcfg['hidden_dim'], N_ACTIONS)
    tnet = RecurrentQNet(OBS_DIM, rcfg['hidden_dim'], N_ACTIONS)
    tnet.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=rcfg['drqn_lr'])

    b = int(rcfg['drqn_batch_episodes'])
    t_len = int(rcfg['horizon'])
    k_mask = int(rcfg['mask_k'])
    env = VectorizedDelayedResponseEnv('R3', batch_size=b, horizon=t_len, seed=seed + 17)
    rng = np.random.default_rng(seed + 31)

    cap = int(rcfg['drqn_replay_capacity'])
    buf_obs = np.zeros((cap, t_len, OBS_DIM), dtype=np.float32)
    buf_act = np.zeros((cap, t_len), dtype=np.int64)
    buf_y = np.zeros((cap, t_len), dtype=np.int64)
    buf_rew = np.zeros((cap, t_len), dtype=np.float32)
    ptr, size, total_transitions = 0, 0, 0
    curve = []

    use_aux = method == 'r3_drqn_aux_yr'
    use_diff = method in ('r3_drqn_ccs_difftd', 'r3_drqn_ccs_both')
    use_mi = method in ('r3_drqn_ccs_mi', 'r3_drqn_ccs_both')

    n_iters = int(rcfg['drqn_iters'])
    warmup = int(rcfg['drqn_warmup_iters'])
    for it in range(1, n_iters + 1):
        eps = 1.0 if it <= warmup else max(0.05, 0.90 * (1.0 - float(it - warmup) / max(1.0, 0.8 * (n_iters - warmup))))
        obs = env.reset()
        h = torch.zeros((1, b, rcfg['hidden_dim']), dtype=torch.float32)
        ep_o = np.zeros((b, t_len, OBS_DIM), dtype=np.float32)
        ep_a = np.zeros((b, t_len), dtype=np.int64)
        ep_y = np.zeros((b, t_len), dtype=np.int64)
        ep_r = np.zeros((b, t_len), dtype=np.float32)

        qnet.eval()
        with torch.no_grad():
            for t in range(t_len):
                x_np = encode_obs_batch(obs, horizon=t_len, step_t=t, variant='rl2', mask_k=k_mask)
                ep_o[:, t] = x_np
                qv, h = qnet.step(torch.from_numpy(x_np).unsqueeze(1), h)
                greedy = qv.argmax(dim=-1).numpy()
                rand_a = rng.integers(0, N_ACTIONS, size=b)
                act = np.where(rng.random(b) < eps, rand_a, greedy).astype(np.int64)
                obs, rf, _ro, y_sym = env.step(act)
                ep_a[:, t] = act
                ep_y[:, t] = y_sym
                ep_r[:, t] = rf.astype(np.float32)

        total_transitions += b * t_len
        for i in range(b):
            buf_obs[ptr] = ep_o[i]
            buf_act[ptr] = ep_a[i]
            buf_y[ptr] = ep_y[i]
            buf_rew[ptr] = ep_r[i]
            ptr = (ptr + 1) % cap
            size = min(cap, size + 1)

        qnet.train()
        mb_n = min(int(rcfg['drqn_minibatch']), size)
        td_vals, ccs_vals, mi_vals = [], [], []
        for _ in range(int(rcfg['drqn_grad_steps'])):
            idx = rng.integers(0, size, size=mb_n)
            ox = torch.from_numpy(buf_obs[idx])
            ax = torch.from_numpy(buf_act[idx])
            yx = torch.from_numpy(buf_y[idx])
            rx = torch.from_numpy(buf_rew[idx])

            q_all, hs = qnet(ox)
            q_sa = q_all.gather(-1, ax.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                next_a = q_all[:, 1:, :].argmax(dim=-1, keepdim=True)
                tq, _ = tnet(ox)
                next_q = tq[:, 1:, :].gather(-1, next_a).squeeze(-1)
                tgt = rx.clone()
                tgt[:, :-1] += float(rcfg['drqn_gamma']) * next_q

            td_loss = F.mse_loss(q_sa, tgt)
            loss = td_loss
            diff_val, mi_val = 0.0, 0.0
            if use_aux:
                y_l, r_l = compute_aux_losses(qnet, hs, ax, yx, rx, variant='rl2', aux_mode='yr', mask_k=k_mask)
                loss = loss + float(rcfg['drqn_aux_y_weight']) * y_l + float(rcfg['drqn_aux_r_weight']) * r_l
            if use_diff:
                dl = ccs_difftd_loss(q_sa, tgt, ax, outcome_weight=float(rcfg['outcome_weight']), start_t=0)
                loss = loss + float(rcfg['lambda_diff']) * dl
                diff_val = float(dl.item())
            if use_mi:
                mv = ccs_mi_value(q_all, temperature=float(rcfg['mi_temp_drqn']), start_t=k_mask)
                loss = loss - float(rcfg['lambda_mi_drqn']) * mv
                mi_val = float(mv.item())

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(qnet.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                tau = float(rcfg['drqn_polyak_tau'])
                for p, tp in zip(qnet.parameters(), tnet.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)
            td_vals.append(float(td_loss.item()))
            ccs_vals.append(diff_val)
            mi_vals.append(mi_val)

        if it == 1 or it == n_iters or (it % 30 == 0):
            curve.append(dict(
                update=float(it), transitions=float(total_transitions), eps=float(eps),
                mean_return=float(ep_r.sum(axis=1).mean()), td_loss=float(np.mean(td_vals)),
                ccs_difftd_loss=float(np.mean(ccs_vals)), ccs_mi=float(np.mean(mi_vals)),
            ))

    qnet.eval()
    return qnet, curve, total_transitions


def train_r3_ppo_ccs(rcfg: dict, method: str, seed: int) -> tuple[RecurrentActorCritic, list[dict], int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RecurrentActorCritic(OBS_DIM, rcfg['hidden_dim'], N_ACTIONS)
    opt = torch.optim.Adam(model.parameters(), lr=float(rcfg['ppo_lr']))

    b = int(rcfg['ppo_batch_episodes'])
    t_len = int(rcfg['horizon'])
    k_mask = int(rcfg['mask_k'])
    steps_per_upd = b * t_len
    total_req = int(rcfg['ppo_total_transitions'])
    if total_req <= 0 or total_req % steps_per_upd != 0:
        raise ValueError(f'ppo_total_transitions ({total_req}) must be a positive multiple of {steps_per_upd}')
    n_updates = total_req // steps_per_upd
    env = VectorizedDelayedResponseEnv('R3', batch_size=b, horizon=t_len, seed=seed + 17)
    use_mi = method == 'r3_ppo_ccs_mi'
    curve, total_transitions = [], 0

    for upd in range(1, n_updates + 1):
        obs = env.reset()
        obs_buf = np.zeros((b, t_len, OBS_DIM), dtype=np.float32)
        act_buf = np.zeros((b, t_len), dtype=np.int64)
        logp_buf = np.zeros((b, t_len), dtype=np.float32)
        val_buf = np.zeros((b, t_len), dtype=np.float32)
        rew_buf = np.zeros((b, t_len), dtype=np.float32)
        h = torch.zeros((1, b, rcfg['hidden_dim']), dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            for t in range(t_len):
                x_np = encode_obs_batch(obs, horizon=t_len, step_t=t, variant='rl2', mask_k=k_mask)
                obs_buf[:, t] = x_np
                logits, vals, h = model.step(torch.from_numpy(x_np).unsqueeze(1), h)
                dist = Categorical(logits=logits)
                acts = dist.sample()
                act_buf[:, t] = acts.numpy()
                logp_buf[:, t] = dist.log_prob(acts).numpy()
                val_buf[:, t] = vals.numpy()
                obs, rf, _ro, _y = env.step(act_buf[:, t])
                rew_buf[:, t] = rf.astype(np.float32)

        total_transitions += steps_per_upd
        adv_np, ret_np = _compute_gae(rew_buf, val_buf, float(rcfg['ppo_gamma']), float(rcfg['ppo_gae_lambda']))
        adv_norm = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

        obs_t = torch.from_numpy(obs_buf)
        act_t = torch.from_numpy(act_buf)
        old_logp_t = torch.from_numpy(logp_buf)
        adv_t = torch.from_numpy(adv_norm)
        ret_t = torch.from_numpy(ret_np)

        model.train()
        perm_rng = np.random.default_rng(seed + upd * 997)
        mb_size = max(1, b // int(rcfg['ppo_minibatches']))
        frac = float(upd - 1) / max(1.0, float(n_updates - 1))
        cur_ent = float(rcfg['ppo_entropy_coef']) + frac * (float(rcfg['ppo_entropy_coef_end']) - float(rcfg['ppo_entropy_coef']))
        mi_vals = []
        for _ in range(int(rcfg['ppo_epochs'])):
            perm = perm_rng.permutation(b)
            for start in range(0, b, mb_size):
                idx = perm[start:start + mb_size]
                logits, vals, _ = model.forward_sequence(obs_t[idx])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[idx])
                ent = dist.entropy().mean()
                ratio = torch.exp(new_logp - old_logp_t[idx])
                s1 = ratio * adv_t[idx]
                s2 = torch.clamp(ratio, 1.0 - float(rcfg['ppo_clip_eps']), 1.0 + float(rcfg['ppo_clip_eps'])) * adv_t[idx]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = 0.5 * ((vals - ret_t[idx]) ** 2).mean()
                loss = p_loss + float(rcfg['ppo_value_coef']) * v_loss - cur_ent * ent
                if use_mi:
                    mv = ccs_mi_value(logits, temperature=1.0, start_t=k_mask)
                    loss = loss - float(rcfg['lambda_mi_ppo']) * mv
                    mi_vals.append(float(mv.item()))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(rcfg['ppo_max_grad_norm']))
                opt.step()

        if upd == 1 or upd == n_updates or (upd % 20 == 0):
            curve.append(dict(
                update=float(upd), transitions=float(total_transitions),
                mean_return=float(rew_buf.sum(axis=1).mean()),
                ccs_mi=float(np.mean(mi_vals)) if mi_vals else 0.0,
            ))

    model.eval()
    return model, curve, total_transitions


def _fit_and_eval_r3(job: tuple[dict, str, int, dict]) -> dict:
    cfg, method, seed, prov = job
    torch.set_num_threads(1)
    rcfg = cfg['r3']
    folder = Path(cfg['output_dir']) / 'track1_r3' / f'{method}_seed{seed}'
    ckpt, rcpt = folder / 'checkpoint.pt', folder / 'receipt.json'
    contract = _fingerprint(dict(config=rcfg, method=method, seed=seed, prov=prov))
    is_ppo = method in R3_PPO_METHODS

    if rcpt.exists():
        saved = json.loads(rcpt.read_text())
        if saved['contract_sha256'] != contract or saved['checkpoint_sha256'] != _digest(ckpt):
            raise ValueError(f'R3 integrity mismatch: {folder}')
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        net = RecurrentActorCritic(OBS_DIM, rcfg['hidden_dim'], N_ACTIONS) if is_ppo else RecurrentQNet(OBS_DIM, rcfg['hidden_dim'], N_ACTIONS)
        net.load_state_dict(payload['state_dict'])
        net.eval()
        transitions = saved['transitions']
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if is_ppo:
            net, curve, transitions = train_r3_ppo_ccs(rcfg, method, seed)
        else:
            net, curve, transitions = train_r3_drqn_ccs(rcfg, method, seed)
        _atomic_torch(ckpt, dict(state_dict=net.state_dict(), config=rcfg, seed=seed, method=method))
        _write_csv(folder / 'train_curve.csv', curve)
        _atomic_write_json(rcpt, dict(
            contract_sha256=contract, checkpoint_sha256=_digest(ckpt),
            seed=seed, method=method, transitions=transitions, git_commit=prov['git_commit'],
        ))

    # Evaluate native rollout + Layer 2 oracle_dp prefix utilization
    h, k = int(rcfg['horizon']), int(rcfg['mask_k'])
    n_eval = int(cfg['n_eval_episodes'])
    policy = (
        NeuralRL2PolicyV3(net, variant='rl2', horizon=h, deterministic=False)
        if is_ppo else NeuralDRQNPolicyV3(net, name=method, variant='rl2', horizon=h, mask_k=k)
    )
    oracle = BayesOptimalPolicyV3('R3', h)
    env_seed = int(cfg['eval_seed_base']) + seed

    env_nat = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    nat = rev.rollout(env_nat, policy, exploiter=None, k=0, seed=env_seed + 13)
    env_orc = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    orc_to_pol = rev.rollout(env_orc, oracle, exploiter=policy, k=k, seed=env_seed + 13)
    env_ref = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    orc_to_orc = rev.rollout(env_ref, oracle, exploiter=oracle, k=k, seed=env_seed + 13)

    nat_tot = nat['rewards'].sum(axis=1)
    post_pol = orc_to_pol['rewards'][:, k:].sum(axis=1)
    post_orc = orc_to_orc['rewards'][:, k:].sum(axis=1)
    return dict(
        track='r3', method=method, seed=seed, transitions=transitions,
        native_returns=nat_tot.tolist(),
        oracle_post_k_returns=post_pol.tolist(),
        oracle_continuation_gaps=(post_orc - post_pol).tolist(),
        native_mean=float(nat_tot.mean()), native_median=float(np.median(nat_tot)),
        native_early_auc=float(nat['rewards'][:, :k].mean()),
        native_counterpart=float(nat['opp'].sum(axis=1).mean()),
        native_post_k_match=float((nat['rewards'][:, k:] > 0.9).mean()),
        native_post_k_safe=float((nat['actions'][:, k:] == 0).mean()),
        native_action_entropy=marginal_action_entropy_np(nat['actions'], N_ACTIONS, start_t=k),
        oracle_post_k_mean=float(post_pol.mean()),
        oracle_post_k_median=float(np.median(post_pol)),
        oracle_continuation_gap=float((post_orc - post_pol).mean()),
        oracle_post_k_match=float((orc_to_pol['rewards'][:, k:] > 0.9).mean()),
        oracle_post_k_safe=float((orc_to_pol['actions'][:, k:] == 0).mean()),
    )


# ---------------------------------------------------------------------------
# Track 2: Exp 4 Multi-Barrier identical SHA-256 offline replay
# ---------------------------------------------------------------------------

def train_exp4_offline_ccs(buffer: dict, method: str, exp4_c: dict, ecfg: dict, seed: int) -> tuple[mb.MultiBarrierQNet, str]:
    consumed_sha = rev.buffer_digest(buffer)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 909)
    net = mb.MultiBarrierQNet(hidden_dim=exp4_c['hidden_dim'])
    target = deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=exp4_c['lr'])

    use_aux = method in ('exp4_offline_aux_yr', 'exp4_offline_ccs_difftd_aux')
    use_diff = method in ('exp4_offline_ccs_difftd', 'exp4_offline_ccs_difftd_aux')

    steps = int(exp4_c['warmup_iters']) * int(exp4_c['grad_steps_per_iter'])
    for _ in range(steps):
        ids = rng.integers(len(buffer['a']), size=exp4_c['minibatch_episodes'])
        x, a, y, r = [torch.from_numpy(buffer[key][ids]) for key in ('obs', 'a', 'y', 'r')]
        q, hidden = net(x)
        q_sa = q.gather(-1, a.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            tq, _ = target(x)
            next_a = q[:, 1:].argmax(-1, keepdim=True)
            truth = r.clone()
            truth[:, :-1] += exp4_c['gamma'] * tq[:, 1:].gather(-1, next_a).squeeze(-1)
        loss = F.mse_loss(q_sa, truth)
        if use_aux:
            ha = torch.cat((hidden, F.one_hot(a, mb.MB_N_ACTIONS).float()), -1)
            ly = F.cross_entropy(net.pred_y(ha).reshape(-1, 3), y.reshape(-1))
            lr = 10.0 * F.mse_loss(net.pred_r(ha).squeeze(-1), r / 10.0)
            loss = loss + exp4_c['aux_scale'] * (0.65 * ly + 0.35 * lr)
        if use_diff:
            loss = loss + float(ecfg['lambda_diff']) * ccs_difftd_loss(
                q_sa, truth, a, outcome_weight=float(ecfg['outcome_weight']), start_t=0
            )
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.lerp_(p, exp4_c['polyak_tau'])

    if consumed_sha != rev.buffer_digest(buffer):
        raise RuntimeError('offline learner mutated replay buffer')
    return net.eval(), consumed_sha


def _run_exp4_seed(job: tuple[dict, int]) -> list[dict]:
    cfg, seed = job
    torch.set_num_threads(1)
    ecfg = cfg['exp4']
    exp4_c = json.loads(Path(ecfg['exp4_config']).read_text())
    buffer = rev.warmup_buffer(exp4_c, seed)
    sha = rev.buffer_digest(buffer)
    planner = rev.StructuralPlanner(buffer, exp4_c['horizon'], seed, ecfg['em_restarts'], ecfg['em_steps'])
    policies = [('exp4_structural_planner', planner, planner.buffer_sha256)]
    for method in ('exp4_offline_vanilla', 'exp4_offline_aux_yr', 'exp4_offline_ccs_difftd', 'exp4_offline_ccs_difftd_aux'):
        net, consumed = train_exp4_offline_ccs(buffer, method, exp4_c, ecfg, seed)
        policies.append((method, mb._MBNeuralPolicy(net, 'rl2', exp4_c['horizon'], exp4_c['mask_k']), consumed))

    out = []
    for method, pol, consumed in policies:
        if consumed != sha or sha != rev.buffer_digest(buffer):
            raise RuntimeError('Exp 4 same-replay SHA mismatch')
        metrics, arrays = mb.rollout_mb_policy(
            pol, n_episodes=int(cfg['n_eval_episodes']), horizon=exp4_c['horizon'],
            seed=int(cfg['eval_seed_base']) + 2000 + seed,
        )
        out.append(dict(
            track='exp4', method=method, seed=seed, buffer_sha256=consumed,
            returns=arrays['total_return'].tolist(),
            total_mean=float(metrics['total_mean']),
            total_median=float(metrics['total_median']),
            early_auc=float(metrics['early_auc_1_8']),
            counterpart_mean=float(metrics['opp_total_mean']),
            tier1_rate=float(metrics['tier1_max_rate']),
            tier2_rate=float(metrics['tier2_max_rate']),
            tier3_rate=float(metrics['tier3_unlock_rate']),
        ))
    return out


# ---------------------------------------------------------------------------
# Track 3: Exp 6A F1 (trust_ladder) vs F3 (stag_escalation) two-sided control
# ---------------------------------------------------------------------------

def train_exp6_ccs(xcfg: dict, family: str, method: str, seed: int) -> tuple[ordinal.OrdinalAuxDRQN, list[dict], int]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 31)
    h = int(xcfg['horizon'])
    k_mask = int(xcfg['mask_k'])
    b = int(xcfg['batch_episodes'])
    enc = ordinal.PublicEncoder(h, 'full', k_mask)
    net = ordinal.OrdinalAuxDRQN(hidden_dim=int(xcfg['hidden_dim']))
    target = deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=float(xcfg['lr']))
    env = VectorizedOrdinalGameEnv(family, batch_size=b, horizon=h, seed=seed + 17)

    cap = int(xcfg['replay_batches']) * b
    buf_x = np.zeros((cap, h + 1, 12), dtype=np.float32)
    buf_a = np.zeros((cap, h), dtype=np.int64)
    buf_y = np.zeros((cap, h), dtype=np.int64)
    buf_r = np.zeros((cap, h), dtype=np.float32)
    ptr, size, total_transitions = 0, 0, 0
    curve = []

    use_aux = method == 'exp6_aux_yr'
    use_diff = method == 'exp6_ccs_difftd'
    use_mi = method == 'exp6_ccs_mi'
    n_iters = int(xcfg['n_iters'])

    for it in range(1, n_iters + 1):
        eps = max(float(xcfg['eps_end']), float(xcfg['eps_start']) * (1.0 - float(it - 1) / max(1.0, 0.8 * n_iters)))
        obs = env.reset()
        hid = None
        ep_x = np.zeros((b, h + 1, 12), dtype=np.float32)
        ep_a = np.zeros((b, h), dtype=np.int64)
        ep_y = np.zeros((b, h), dtype=np.int64)
        ep_r = np.zeros((b, h), dtype=np.float32)
        net.eval()
        with torch.no_grad():
            for t in range(h):
                x_np = enc(obs)
                ep_x[:, t] = x_np
                q, hid, _ = net.step(torch.from_numpy(x_np), hid)
                greedy = q.argmax(dim=-1).numpy()
                act = np.where(rng.random(b) < eps, rng.integers(0, 4, size=b), greedy).astype(np.int64)
                obs, rf, _ro, y_sym = env.step(act)
                ep_a[:, t] = act
                ep_y[:, t] = y_sym
                ep_r[:, t] = rf.astype(np.float32)
            ep_x[:, h] = enc(obs)

        total_transitions += b * h
        for i in range(b):
            buf_x[ptr] = ep_x[i]
            buf_a[ptr] = ep_a[i]
            buf_y[ptr] = ep_y[i]
            buf_r[ptr] = ep_r[i]
            ptr = (ptr + 1) % cap
            size = min(cap, size + 1)

        net.train()
        mb_n = min(int(xcfg['minibatch_episodes']), size)
        for _ in range(int(xcfg['grad_steps_per_iter'])):
            idx = rng.integers(0, size, size=mb_n)
            ox = torch.from_numpy(buf_x[idx])
            ax = torch.from_numpy(buf_a[idx])
            yx = torch.from_numpy(buf_y[idx])
            rx = torch.from_numpy(buf_r[idx])

            q_all, hs = net(ox)
            q_live = q_all[:, :-1, :]
            q_sa = q_live.gather(-1, ax.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                next_a = q_all[:, 1:, :].argmax(dim=-1, keepdim=True)
                tq, _ = target(ox)
                next_q = tq[:, 1:, :].gather(-1, next_a).squeeze(-1)
                tgt = rx.clone()
                tgt[:, :-1] += float(xcfg['gamma']) * next_q[:, :-1]

            loss = F.mse_loss(q_sa, tgt)
            if use_aux:
                aux_list = net.auxiliary_losses(hs, ax, yx, rx)
                loss = loss + float(xcfg['aux_weight']) * (aux_list[0].mean() + aux_list[1].mean())
            if use_diff:
                loss = loss + float(xcfg['lambda_diff']) * ccs_difftd_loss(
                    q_sa, tgt, ax, outcome_weight=float(xcfg['outcome_weight']), start_t=0
                )
            if use_mi:
                loss = loss - float(xcfg['lambda_mi']) * ccs_mi_value(
                    q_live, temperature=float(xcfg['mi_temp']), start_t=k_mask
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), float(xcfg['max_grad_norm']))
            opt.step()
            with torch.no_grad():
                tau = float(xcfg['polyak_tau'])
                for p, tp in zip(net.parameters(), target.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

        if it == 1 or it == n_iters or (it % 50 == 0):
            curve.append(dict(update=float(it), transitions=float(total_transitions), mean_return=float(ep_r.sum(axis=1).mean())))

    net.eval()
    return net, curve, total_transitions


def _fit_and_eval_exp6(job: tuple[dict, str, str, int, dict]) -> dict:
    cfg, family, method, seed, prov = job
    torch.set_num_threads(1)
    xcfg = cfg['exp6']
    folder = Path(cfg['output_dir']) / 'track3_exp6' / f'{family}_{method}_seed{seed}'
    ckpt, rcpt = folder / 'checkpoint.pt', folder / 'receipt.json'
    contract = _fingerprint(dict(config=xcfg, family=family, method=method, seed=seed, prov=prov))
    if rcpt.exists():
        saved = json.loads(rcpt.read_text())
        if saved['contract_sha256'] != contract or saved['checkpoint_sha256'] != _digest(ckpt):
            raise ValueError(f'Exp6 integrity mismatch: {folder}')
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        net = ordinal.OrdinalAuxDRQN(hidden_dim=int(xcfg['hidden_dim']))
        net.load_state_dict(payload['state_dict'])
        net.eval()
        transitions = saved['transitions']
    else:
        folder.mkdir(parents=True, exist_ok=True)
        net, curve, transitions = train_exp6_ccs(xcfg, family, method, seed)
        _atomic_torch(ckpt, dict(state_dict=net.state_dict(), config=xcfg, family=family, method=method, seed=seed))
        _write_csv(folder / 'train_curve.csv', curve)
        _atomic_write_json(rcpt, dict(
            contract_sha256=contract, checkpoint_sha256=_digest(ckpt),
            family=family, method=method, seed=seed, transitions=transitions, git_commit=prov['git_commit'],
        ))

    h, k = int(xcfg['horizon']), int(xcfg['mask_k'])
    env_seed = int(cfg['eval_seed_base']) + 4000 + seed
    env = VectorizedOrdinalGameEnv(family, batch_size=int(cfg['n_eval_episodes']), horizon=h, seed=env_seed)
    pol = rev.OrdinalPolicy(net, 'drqn_vanilla', horizon=h, mask_k=k)
    rec = rev.rollout(env, pol, exploiter=None, k=0, seed=env_seed + 13)
    tot = rec['rewards'].sum(axis=1)
    return dict(
        track='exp6', family=family, method=method, seed=seed, transitions=transitions,
        returns=tot.tolist(),
        total_mean=float(tot.mean()), total_median=float(np.median(tot)),
        early_auc=float(rec['rewards'][:, :k].mean()),
        counterpart_mean=float(rec['opp'].sum(axis=1).mean()),
        post_k_action_entropy=marginal_action_entropy_np(rec['actions'], 4, start_t=k),
    )


def _aggregate_r3(rows: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    gates = json.loads((Path('results') / 'gate0_exact_dp.json').read_text())['regimes']['R3']
    blind, bayes = float(gates['blind_value']), float(gates['bayes_optimal_value'])
    lookup = {(r['method'], r['seed']): r for r in rows}
    methods_out, contrasts_out = [], []
    for method in R3_ALL_METHODS:
        grp = [lookup[method, s] for s in cfg['seeds']]
        nat = np.stack([g['native_returns'] for g in grp])
        ref_method = 'r3_ppo_vanilla' if method in R3_PPO_METHODS else 'r3_drqn_vanilla'
        ref = np.stack([lookup[ref_method, s]['native_returns'] for s in cfg['seeds']])
        post = np.stack([g['oracle_post_k_returns'] for g in grp])
        t_nat = student_t_ci(nat.mean(axis=1))
        t_post = student_t_ci(post.mean(axis=1))
        mean_val = float(nat.mean())
        methods_out.append(dict(
            track='r3', method=method, n_seeds=len(cfg['seeds']),
            n_eval_episodes=int(nat.size), transitions=int(grp[0]['transitions']),
            native_mean=mean_val, native_median=float(np.median(nat)),
            native_t_ci_low=t_nat['t_ci_low'], native_t_ci_high=t_nat['t_ci_high'],
            voi_eta=float((mean_val - blind) / (bayes - blind)),
            win_rate_ref_method=ref_method,
            win_rate_vs_ref=float((nat > ref + 1e-9).mean()),
            tie_rate_vs_ref=float((np.abs(nat - ref) <= 1e-9).mean()),
            native_early_auc=float(np.mean([g['native_early_auc'] for g in grp])),
            native_counterpart=float(np.mean([g['native_counterpart'] for g in grp])),
            native_post_k_match=float(np.mean([g['native_post_k_match'] for g in grp])),
            native_post_k_safe=float(np.mean([g['native_post_k_safe'] for g in grp])),
            native_action_entropy=float(np.mean([g['native_action_entropy'] for g in grp])),
            oracle_post_k_mean=float(post.mean()),
            oracle_post_k_median=float(np.median(post)),
            oracle_post_k_t_ci_low=t_post['t_ci_low'], oracle_post_k_t_ci_high=t_post['t_ci_high'],
            oracle_continuation_gap=float(np.mean([g['oracle_continuation_gap'] for g in grp])),
            oracle_post_k_match=float(np.mean([g['oracle_post_k_match'] for g in grp])),
            oracle_post_k_safe=float(np.mean([g['oracle_post_k_safe'] for g in grp])),
        ))
    for left, right in R3_CONTRASTS:
        for metric_key, metric_name in (('native_returns', 'native_total_return'), ('oracle_post_k_returns', 'oracle_post_k_return')):
            l_arr = np.stack([lookup[left, s][metric_key] for s in cfg['seeds']])
            r_arr = np.stack([lookup[right, s][metric_key] for s in cfg['seeds']])
            contrasts_out.append(dict(
                track='r3', metric=metric_name, contrast=f'{left} - {right}',
                **_paired_contrast(l_arr, r_arr, cfg),
            ))
    return methods_out, contrasts_out


def _aggregate_exp4(rows: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    gate = json.loads((Path('results') / 'exp4_multibarrier_aux_discovery' / 'manifest.json').read_text())['gate0']['T=64']
    blind, bayes = float(gate['tier0_ceiling']), float(gate['bayes_optimal'])
    lookup = {(r['method'], r['seed']): r for r in rows}
    methods_out, contrasts_out = [], []
    for method in EXP4_METHODS:
        grp = [lookup[method, s] for s in cfg['seeds']]
        vals = np.stack([g['returns'] for g in grp])
        ref = np.stack([lookup['exp4_offline_vanilla', s]['returns'] for s in cfg['seeds']])
        t_ci = student_t_ci(vals.mean(axis=1))
        m_val = float(vals.mean())
        methods_out.append(dict(
            track='exp4_same_replay', method=method, n_seeds=len(cfg['seeds']),
            n_eval_episodes=int(vals.size),
            total_mean=m_val, total_median=float(np.median(vals)),
            t_ci_low=t_ci['t_ci_low'], t_ci_high=t_ci['t_ci_high'],
            voi_eta=float((m_val - blind) / (bayes - blind)),
            win_rate_vs_vanilla=float((vals > ref + 1e-9).mean()),
            tie_rate_vs_vanilla=float((np.abs(vals - ref) <= 1e-9).mean()),
            early_auc=float(np.mean([g['early_auc'] for g in grp])),
            counterpart_mean=float(np.mean([g['counterpart_mean'] for g in grp])),
            tier1_rate=float(np.mean([g['tier1_rate'] for g in grp])),
            tier2_rate=float(np.mean([g['tier2_rate'] for g in grp])),
            tier3_rate=float(np.mean([g['tier3_rate'] for g in grp])),
            all_seeds_same_sha=bool(all(
                lookup[method, s]['buffer_sha256'] == lookup['exp4_offline_vanilla', s]['buffer_sha256']
                for s in cfg['seeds']
            )),
            buffer_sha256_first_seed=grp[0]['buffer_sha256'],
        ))
    for left, right in EXP4_CONTRASTS:
        l_arr = np.stack([lookup[left, s]['returns'] for s in cfg['seeds']])
        r_arr = np.stack([lookup[right, s]['returns'] for s in cfg['seeds']])
        contrasts_out.append(dict(
            track='exp4_same_replay', metric='total_return', contrast=f'{left} - {right}',
            **_paired_contrast(l_arr, r_arr, cfg),
        ))
    return methods_out, contrasts_out


def _aggregate_exp6(rows: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    ogates = json.loads((Path('results') / 'gate0_ordinal_games.json').read_text())['results']
    lookup = {(r['family'], r['method'], r['seed']): r for r in rows}
    methods_out, contrasts_out = [], []
    for family in cfg['exp6']['families']:
        g = ogates[family]['48']
        blind = float(Fraction(g['best_blind_open_loop']))
        bayes = float(Fraction(g['bayes_optimal']))
        for method in EXP6_METHODS:
            grp = [lookup[family, method, s] for s in cfg['seeds']]
            vals = np.stack([g_r['returns'] for g_r in grp])
            ref = np.stack([lookup[family, 'exp6_vanilla', s]['returns'] for s in cfg['seeds']])
            t_ci = student_t_ci(vals.mean(axis=1))
            m_val = float(vals.mean())
            methods_out.append(dict(
                track='exp6a', family=family, method=method, n_seeds=len(cfg['seeds']),
                n_eval_episodes=int(vals.size), transitions=int(grp[0]['transitions']),
                total_mean=m_val, total_median=float(np.median(vals)),
                t_ci_low=t_ci['t_ci_low'], t_ci_high=t_ci['t_ci_high'],
                voi_eta=float((m_val - blind) / (bayes - blind)),
                win_rate_vs_vanilla=float((vals > ref + 1e-9).mean()),
                tie_rate_vs_vanilla=float((np.abs(vals - ref) <= 1e-9).mean()),
                early_auc=float(np.mean([g_r['early_auc'] for g_r in grp])),
                counterpart_mean=float(np.mean([g_r['counterpart_mean'] for g_r in grp])),
                post_k_action_entropy=float(np.mean([g_r['post_k_action_entropy'] for g_r in grp])),
            ))
        for left, right in EXP6_CONTRASTS:
            l_arr = np.stack([lookup[family, left, s]['returns'] for s in cfg['seeds']])
            r_arr = np.stack([lookup[family, right, s]['returns'] for s in cfg['seeds']])
            contrasts_out.append(dict(
                track='exp6a', family=family, metric='total_return', contrast=f'{left} - {right}',
                **_paired_contrast(l_arr, r_arr, cfg),
            ))
    return methods_out, contrasts_out


def run_study(config: dict, workers: int | None = None, track: str = 'all') -> dict:
    defaults = json.loads((Path(__file__).resolve().parents[2] / 'configs/ccs_utilization.json').read_text())
    cfg = {
        **defaults, **config,
        'r3': {**defaults['r3'], **config.get('r3', {})},
        'exp4': {**defaults['exp4'], **config.get('exp4', {})},
        'exp6': {**defaults['exp6'], **config.get('exp6', {})},
    }
    if workers is not None:
        cfg['workers'] = workers
    if track not in ('all', 'r3', 'exp4', 'exp6'):
        raise ValueError(f'unknown track: {track}')
    torch.set_num_threads(1)

    # Preflight Gate 0 and resolved Exp 4 config verification before launching trainers.
    if track in ('all', 'r3'):
        if not (Path('results') / 'gate0_exact_dp.json').exists():
            raise FileNotFoundError('Missing required Gate 0 file: results/gate0_exact_dp.json')
    exp4_resolved = json.loads(Path(cfg['exp4']['exp4_config']).read_text())
    if track in ('all', 'exp4'):
        if not (Path('results') / 'exp4_multibarrier_aux_discovery' / 'manifest.json').exists():
            raise FileNotFoundError('Missing required Exp 4 Gate 0 manifest')
    if track in ('all', 'exp6'):
        if not (Path('results') / 'gate0_ordinal_games.json').exists():
            raise FileNotFoundError('Missing required Gate 0 file: results/gate0_ordinal_games.json')

    root = Path(cfg['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        git_commit=_git_commit(),
        source_sha256=_digest(__file__),
        exp4_resolved_config=exp4_resolved,
        exp4_replay_transitions=int(exp4_resolved['warmup_iters'] * exp4_resolved['batch_episodes'] * exp4_resolved['horizon']),
        exp4_grad_steps=int(exp4_resolved['warmup_iters'] * exp4_resolved['grad_steps_per_iter']),
        dependencies_sha256={
            name: _digest(Path(__file__).parent / name)
            for name in (
                'study_review_reinforcements.py', 'study_exp4_multibarrier.py',
                'study_exp6_ordinal.py', 'agents/drqn_rl2.py', 'agents/ppo_rl2.py',
            )
        },
    )
    contract = _fingerprint(dict(config={k: v for k, v in cfg.items() if k != 'workers'}, **provenance))
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('contract_sha256') != contract:
            raise ValueError(f'manifest contract mismatch; choose fresh output_dir: {manifest_path}')
    else:
        manifest = dict(
            config=cfg, seeds=cfg['seeds'], timestamp_utc=datetime.now(timezone.utc).isoformat(),
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            contract_sha256=contract, **provenance,
        )
        _atomic_write_json(manifest_path, manifest)

    tables: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    per_seed_dir = root / 'eval_per_seed'
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    if track in ('all', 'r3'):
        jobs = [(cfg, m, s, provenance) for m in R3_ALL_METHODS for s in cfg['seeds']]
        if cfg['workers'] == 1:
            r3_rows = list(map(_fit_and_eval_r3, jobs))
        else:
            with ProcessPoolExecutor(cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
                r3_rows = list(pool.map(_fit_and_eval_r3, jobs))
        _atomic_write_json(per_seed_dir / 'r3_per_seed.json', r3_rows)
        m_r3, c_r3 = _aggregate_r3(r3_rows, cfg)
        tables['ccs_r3_methods'] = m_r3
        tables['ccs_r3_contrasts'] = c_r3

    if track in ('all', 'exp4'):
        jobs4 = [(cfg, s) for s in cfg['seeds']]
        if cfg['workers'] == 1:
            e4_groups = list(map(_run_exp4_seed, jobs4))
        else:
            with ProcessPoolExecutor(min(cfg['workers'], len(jobs4)), mp_context=mp.get_context('spawn')) as pool:
                e4_groups = list(pool.map(_run_exp4_seed, jobs4))
        e4_rows = [r for grp in e4_groups for r in grp]
        _atomic_write_json(per_seed_dir / 'exp4_per_seed.json', e4_rows)
        m_e4, c_e4 = _aggregate_exp4(e4_rows, cfg)
        tables['ccs_exp4_methods'] = m_e4
        tables['ccs_exp4_contrasts'] = c_e4

    if track in ('all', 'exp6'):
        jobs6 = [(cfg, fam, m, s, provenance) for fam in cfg['exp6']['families'] for m in EXP6_METHODS for s in cfg['seeds']]
        if cfg['workers'] == 1:
            e6_rows = list(map(_fit_and_eval_exp6, jobs6))
        else:
            with ProcessPoolExecutor(cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
                e6_rows = list(pool.map(_fit_and_eval_exp6, jobs6))
        _atomic_write_json(per_seed_dir / 'exp6_per_seed.json', e6_rows)
        m_e6, c_e6 = _aggregate_exp6(e6_rows, cfg)
        tables['ccs_exp6_methods'] = m_e6
        tables['ccs_exp6_contrasts'] = c_e6

    dest = Path(cfg['results_dir'])
    (dest / 'tables').mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        p = dest / 'tables' / f'{name}.csv'
        tmp = p.with_suffix('.tmp')
        _write_csv(tmp, table)
        tmp.replace(p)

    summary = dict(
        config=cfg, tables=tables, wall_seconds=time.perf_counter() - t0,
        falsification_note=(
            'Track 3 F3 (stag_escalation) serves as a two-sided safety control to detect '
            'any over-sensitivity penalty when early feedback is harmful.'
        ),
    )
    _atomic_write_json(root / 'summary.json', summary)
    _atomic_write_json(dest / 'manifest.json', manifest)
    _atomic_write_json(dest / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ccs_utilization.json')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--track', choices=('all', 'r3', 'exp4', 'exp6'), default='all')
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()), args.workers, args.track)


if __name__ == '__main__':
    main()
