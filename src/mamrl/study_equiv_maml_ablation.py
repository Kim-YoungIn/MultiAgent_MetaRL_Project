"""Matched equivariant MAML and slot-memory ablations; production is opt-in.

Task/payoff metadata is confined to simulators and post-hoc behavioral audits.
All adaptation losses receive only public x/a/y/r trajectories.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mamrl.agents.equivariant_drqn import (
    TOKEN_FEAT_DIM, EquivariantRecurrentQNet, encode_equivariant_tokens_batch)
from mamrl.envs.semantic_games import VectorizedSemanticGameEnv, build_semantic_bank, _TRAIN_PERMS, _TEST_PERMS
from mamrl.study_exp2b import (SymUCBPolicy, SymQLearningPolicy, SymmetricRecurrentQNet,
                               encode_sym_obs_batch, SYM_OBS_DIM, SYM_N_ACTIONS)
from mamrl.envs.semantic_games import SEM_N_ACTIONS
from mamrl.study_exp3b_controls import SemanticTrainConfig, encode_control_tokens
from mamrl.study_u3b_maml_vs_incontext import (
    PublicDRQN, ddqn_targets, public_loss, adapt_parameters, maml_meta_step, split_replay,
    _digest, _fingerprint, _atomic_torch)
from mamrl.study_reliability_sweep import _atomic_write_json, _write_csv, _git_commit
from mamrl.study_p3_u4_r3 import student_t_ci
from mamrl.study_diagnostics_v3 import _exact_sym_suite_gate0

NEURAL = ('equiv_incontext_frozen', 'equiv_online_ft', 'equiv_fomaml', 'equiv_maml2', 'onehot_maml2')
TRAINED = tuple(m for m in NEURAL if m != 'equiv_online_ft')
ABLATIONS = ('equiv_shared_pool', 'equiv_shared_nopool', 'slot_unshared_pool_aug', 'onehot_s128_aug')
SUITES = ('in_dist', 'unseen_perm', 'unseen_params', 'unseen_family')
MAML_PAIRS = (('equiv_maml2', 'equiv_incontext_frozen'), ('equiv_maml2', 'onehot_maml2'),
              ('equiv_maml2', 'equiv_fomaml'), ('equiv_maml2', 'equiv_online_ft'),
              ('equiv_online_ft', 'equiv_incontext_frozen'))
ABLATION_PAIRS = ((ABLATIONS[0], ABLATIONS[2]), (ABLATIONS[0], ABLATIONS[1]),
                  (ABLATIONS[2], ABLATIONS[3]), (ABLATIONS[0], ABLATIONS[3]))


class DtypeEquivariantQNet(EquivariantRecurrentQNet):
    def init_hidden(self, batch_size, device, dtype=None):
        return torch.zeros(batch_size, self.n_actions, self.hidden_dim, device=device,
                           dtype=dtype or next(self.parameters()).dtype)

    def forward(self, x_seq):
        h = self.init_hidden(len(x_seq), x_seq.device, x_seq.dtype)
        qs, hs = [], []
        for x in x_seq.unbind(1):
            q, h = self.step(x, h); qs.append(q); hs.append(h)
        return torch.stack(qs, 1), torch.stack(hs, 1)

    def predict_aux(self, h_seq, act_seq):
        b, t, n, d = h_seq.shape
        mean = h_seq.mean(2, keepdim=True)
        chosen = h_seq.gather(2, act_seq[..., None, None].expand(b, t, 1, d))
        oh = F.one_hot(act_seq, n).to(h_seq.dtype)[..., None]
        opp = torch.cat((h_seq, chosen.expand_as(h_seq), oh, mean.expand_as(h_seq)), -1)
        return (self.pred_opp_head(opp).squeeze(-1),
                self.pred_r_head(torch.cat((chosen.squeeze(2), mean.squeeze(2)), -1)).squeeze(-1))


class EquivariantMAMLNet(DtypeEquivariantQNet):
    """Functional-call compatible full-history Q / public auxiliary interface."""
    def forward(self, x_seq, a=None):
        q, h = super().forward(x_seq)
        if a is None:
            return q
        y, r = self.predict_aux(h[:, :a.shape[1]], a)
        return q, y, r


class EquivariantNoPoolQNet(DtypeEquivariantQNet):
    def __init__(self, token_dim=6, hidden_dim=32, n_actions=4):
        super().__init__(token_dim, hidden_dim, n_actions)
        self.gru_cell = nn.GRUCell(token_dim, hidden_dim)
        self.q_head = nn.Linear(hidden_dim, 1)
        self.pred_opp_head = nn.Sequential(nn.Linear(2*hidden_dim+1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.pred_r_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def step(self, x, h):
        b, n, _ = x.shape
        h = self.gru_cell(x.reshape(b*n, -1), h.reshape(b*n, -1)).reshape(b, n, -1)
        return self.q_head(h).squeeze(-1), h

    def predict_aux(self, h, a):
        b, t, n, d = h.shape
        chosen = h.gather(2, a[..., None, None].expand(b, t, 1, d))
        oh = F.one_hot(a, n).to(h.dtype)[..., None]
        return (self.pred_opp_head(torch.cat((h, chosen.expand_as(h), oh), -1)).squeeze(-1),
                self.pred_r_head(chosen.squeeze(2)).squeeze(-1))


class UnsharedSlotPoolQNet(DtypeEquivariantQNet):
    def __init__(self, token_dim=6, hidden_dim=32, n_actions=4):
        super().__init__(token_dim, hidden_dim, n_actions)
        self.gru_cell = nn.ModuleList([nn.GRUCell(token_dim+hidden_dim, hidden_dim) for _ in range(n_actions)])
        self.q_head = nn.ModuleList([deepcopy(self.q_head) for _ in range(n_actions)])
        self.pred_opp_head = nn.ModuleList([deepcopy(self.pred_opp_head) for _ in range(n_actions)])
        self.pred_r_head = nn.ModuleList([deepcopy(self.pred_r_head) for _ in range(n_actions)])
        # Independent head initialization, rather than cloned starting weights.
        for heads in (self.q_head, self.pred_opp_head, self.pred_r_head):
            for head in heads:
                for layer in head.modules():
                    if isinstance(layer, nn.Linear): layer.reset_parameters()

    def step(self, x, h):
        mean = h.mean(1)
        h = torch.stack([cell(torch.cat((x[:, j], mean), -1), h[:, j])
                         for j, cell in enumerate(self.gru_cell)], 1)
        mean = h.mean(1)
        q = torch.stack([head(torch.cat((h[:, j], mean), -1)).squeeze(-1)
                         for j, head in enumerate(self.q_head)], 1)
        return q, h

    def predict_aux(self, h, a):
        b, t, n, d = h.shape
        mean = h.mean(2)
        chosen = h.gather(2, a[..., None, None].expand(b, t, 1, d)).squeeze(2)
        oh = F.one_hot(a, n).to(h.dtype)
        y = torch.stack([head(torch.cat((h[:, :, j], chosen, oh[:, :, j:j+1], mean), -1)).squeeze(-1)
                         for j, head in enumerate(self.pred_opp_head)], -1)
        all_r = torch.stack([head(torch.cat((chosen, mean), -1)).squeeze(-1)
                             for head in self.pred_r_head], -1)
        return y, all_r.gather(-1, a[..., None]).squeeze(-1)


def permute_batch(obs, actions, opponents, permutations):
    """Old-label -> new-label permutation, jointly on token axis and labels."""
    out = np.empty_like(obs)
    for i, p in enumerate(permutations):
        out[i] = obs[i][:, np.argsort(p), :]
    return out, np.take_along_axis(permutations, actions, 1), np.take_along_axis(permutations, opponents, 1)


def make_model(method, cfg):
    if method == 'onehot_maml2': return PublicDRQN(11, cfg['onehot_hidden_dim'], 4)
    if method == 'onehot_s128_aug': return SymmetricRecurrentQNet(11, 128, 4)
    cls = {'equiv_shared_nopool': EquivariantNoPoolQNet,
           'slot_unshared_pool_aug': UnsharedSlotPoolQNet,
           'equiv_shared_pool': DtypeEquivariantQNet}.get(method, EquivariantMAMLNet)
    return cls(6, 32 if method == 'equiv_shared_pool' else cfg['hidden_dim'], 4)


def _encode(model, obs, horizon, t):
    fn = encode_sym_obs_batch if isinstance(model, (PublicDRQN, SymmetricRecurrentQNet)) else encode_equivariant_tokens_batch
    return torch.as_tensor(fn(obs, horizon=horizon, step_t=t), dtype=next(model.parameters()).dtype)


class Player:
    """Episode-local neural memory; UCB public statistics may persist across episodes."""
    def __init__(self, model, n, seed):
        self.model, self.rng, self.elapsed, self.last = model, np.random.default_rng(seed), 0, None
        self.policy = SymUCBPolicy()
        self.policy.reset(n, seed)

    def reset_hidden(self, n):
        if self.model is None: return
        if hasattr(self.model, 'init_hidden'):
            self.h = self.model.init_hidden(n, torch.device('cpu'))
        else:
            self.h = torch.zeros(1, n, self.model.hidden_dim, dtype=next(self.model.parameters()).dtype)

    @torch.no_grad()
    def act(self, obs, t, horizon, eps):
        if self.model is None:
            feedback = self.last if t == 0 and self.last is not None else obs
            a = self.policy.act(feedback, self.elapsed); self.elapsed += 1
            return a
        x = _encode(self.model, obs, horizon, t)
        if isinstance(self.model, PublicDRQN):
            h, self.h = self.model.gru(x[:, None], self.h); q = self.model.q_head(h[:, 0])
        elif isinstance(self.model, SymmetricRecurrentQNet):
            q, self.h = self.model.step(x[:, None], self.h)
        else:
            q, self.h = self.model.step(x, self.h)
        values = q.numpy()
        # Randomize exactly tied maxima without perturbing strictly ordered values.
        tied = values == values.max(-1, keepdims=True)
        greedy = np.where(tied, self.rng.random(values.shape), -1).argmax(-1)
        return np.where(self.rng.random(len(x)) < eps, self.rng.integers(4, size=len(x)), greedy)


def collect_pair(model1, model2, suite, tasks, cfg, seed, epsilon=0., players=None):
    """Both players act LIVE; tensors contain each player's own public observations."""
    n, horizon = len(tasks), cfg['horizon']
    env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite=suite, batch_size=n, horizon=horizon, seed=seed)
    obs = list(env.reset(np.asarray(tasks)))
    players = players or (Player(model1, n, seed+13), Player(model2, n, seed+29))
    for p in players: p.reset_hidden(n)
    batches = [dict(x=[], a=[], y=[], r=[]) for _ in players]
    with torch.no_grad():
        for t in range(horizon):
            actions = [p.act(o, t, horizon, epsilon) for p, o in zip(players, obs)]
            nxt1, nxt2, r1, r2 = env.step(*actions)
            for i, (model, o, r) in enumerate(zip((model1, model2), obs, (r1, r2))):
                # Reference tensor encoding is public too; never used for fitting.
                x = (_encode(model, o, horizon, t) if model is not None else
                     torch.as_tensor(encode_sym_obs_batch(o, horizon=horizon, step_t=t)))
                for key, value in zip(('x','a','y','r'), (x, torch.as_tensor(actions[i]),
                                     torch.as_tensor(actions[1-i]), torch.as_tensor(r, dtype=x.dtype))):
                    batches[i][key].append(value)
            obs = [nxt1, nxt2]
        for i, model in enumerate((model1, model2)):
            x = (_encode(model, obs[i], horizon, horizon) if model is not None else
                 torch.as_tensor(encode_sym_obs_batch(obs[i], horizon=horizon, step_t=horizon)))
            batches[i]['x'].append(x)
            players[i].last = obs[i]
    return tuple({k: torch.stack(v, 1) for k, v in batch.items()} for batch in batches)


def _options(cfg, evaluation=False):
    return dict(inner_steps=cfg['eval_inner_steps' if evaluation else 'inner_steps'], inner_lr=cfg['inner_lr'],
                max_inner_grad_norm=cfg['max_inner_grad_norm'], gamma=cfg['gamma'],
                lambda_y=cfg['lambda_y'], lambda_r=cfg['lambda_r'], reward_scale=1.)


def _merge(batches):
    return {key: torch.cat([b[key] for b in batches]) for key in batches[0]}


def transition_budget(cfg):
    return cfg['maml_iterations']*cfg['meta_batch_tasks']*(cfg['support_episodes']+cfg['query_episodes'])*cfg['horizon']


# Preserve the sealed Exp3B mixture/replay/optimizer schedule.
def train_ablation(cfg: SemanticTrainConfig, architecture: str) -> tuple[nn.Module, list[dict[str, float]], int]:
    """Train Equivariant or One-Hot DRQN on VectorizedSemanticGameEnv (eval_suite='in_dist' ONLY)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    is_eq = cfg.arch == "equivariant"

    if is_eq:
        qnet: nn.Module = ({'equiv_shared_nopool': EquivariantNoPoolQNet, 'slot_unshared_pool_aug': UnsharedSlotPoolQNet}[architecture])(TOKEN_FEAT_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
        tnet: nn.Module = ({'equiv_shared_nopool': EquivariantNoPoolQNet, 'slot_unshared_pool_aug': UnsharedSlotPoolQNet}[architecture])(TOKEN_FEAT_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
    else:
        qnet = SymmetricRecurrentQNet(SYM_OBS_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
        tnet = SymmetricRecurrentQNet(SYM_OBS_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
    tnet.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=cfg.lr)

    b = cfg.batch_episodes
    t_len = cfg.horizon
    n_self = b // 2
    n_ql = b // 4
    n_ucb = b - n_self - n_ql

    env = VectorizedSemanticGameEnv(
        n_sem_train=cfg.n_sem_train, eval_suite="in_dist", batch_size=b, horizon=t_len, seed=cfg.seed + 17
    )
    ql_opp = SymQLearningPolicy(alpha=0.35, gamma=0.50, epsilon=0.12)
    ucb_opp = SymUCBPolicy(beta=1.0)
    rng = np.random.default_rng(cfg.seed + 31)

    cap = cfg.replay_capacity
    obs_shape = (cap, t_len, SEM_N_ACTIONS, TOKEN_FEAT_DIM) if is_eq else (cap, t_len, SYM_OBS_DIM)
    buf_obs = np.zeros(obs_shape, dtype=np.float32)
    buf_act = np.zeros((cap, t_len), dtype=np.int64)
    buf_opp = np.zeros((cap, t_len), dtype=np.int64)
    buf_rew = np.zeros((cap, t_len), dtype=np.float32)
    ptr, size = 0, 0
    total_transitions = 0
    curve: list[dict[str, float]] = []

    for it in range(1, cfg.n_iters + 1):
        if it <= cfg.warmup_iters:
            eps = 1.0
        else:
            decay_span = max(1.0, 0.8 * float(cfg.n_iters - cfg.warmup_iters))
            eps = max(cfg.eps_end, cfg.eps_start * (1.0 - float(it - cfg.warmup_iters) / decay_span))

        obs1, obs2 = env.reset()
        ql_opp.reset(n_ql, seed=cfg.seed + it * 101 + 1)
        ucb_opp.reset(n_ucb, seed=cfg.seed + it * 101 + 2)

        if is_eq:
            h1 = qnet.init_hidden(b, device)  # type: ignore[operator]
            h2_self = tnet.init_hidden(n_self, device)  # type: ignore[operator]
            ep_o = np.zeros((b, t_len, SEM_N_ACTIONS, TOKEN_FEAT_DIM), dtype=np.float32)
        else:
            h1 = torch.zeros((1, b, cfg.hidden_dim), dtype=torch.float32, device=device)
            h2_self = torch.zeros((1, n_self, cfg.hidden_dim), dtype=torch.float32, device=device)
            ep_o = np.zeros((b, t_len, SYM_OBS_DIM), dtype=np.float32)

        ep_a = np.zeros((b, t_len), dtype=np.int64)
        ep_opp = np.zeros((b, t_len), dtype=np.int64)
        ep_r = np.zeros((b, t_len), dtype=np.float32)

        qnet.eval()
        tnet.eval()
        with torch.no_grad():
            for t in range(t_len):
                if is_eq:
                    x1 = encode_control_tokens(obs1, horizon=t_len, step_t=t, feedback="full")
                    ep_o[:, t] = x1
                    qv1, h1 = qnet.step(torch.from_numpy(x1).to(device), h1)  # type: ignore[operator]
                    q1_np = qv1.cpu().numpy()
                    g1 = np.argmax(q1_np + rng.uniform(0.0, 1e-7, size=q1_np.shape), axis=-1)
                else:
                    x1 = encode_sym_obs_batch(obs1, horizon=t_len, step_t=t, variant="rl2")
                    ep_o[:, t] = x1
                    qv1, h1 = qnet.step(torch.from_numpy(x1).to(device).unsqueeze(1), h1)  # type: ignore[operator]
                    g1 = qv1.argmax(dim=-1).cpu().numpy()
                rand1 = rng.integers(0, SEM_N_ACTIONS, size=b)
                a1 = np.where(rng.random(b) < eps, rand1, g1).astype(np.int64)

                a2 = np.zeros(b, dtype=np.int64)
                obs2_self = {k: v[:n_self] for k, v in obs2.items()}
                if is_eq:
                    x2s = encode_control_tokens(obs2_self, horizon=t_len, step_t=t, feedback="full")
                    qv2, h2_self = tnet.step(torch.from_numpy(x2s).to(device), h2_self)  # type: ignore[operator]
                    q2_np = qv2.cpu().numpy()
                    g2 = np.argmax(q2_np + rng.uniform(0.0, 1e-7, size=q2_np.shape), axis=-1)
                else:
                    x2s = encode_sym_obs_batch(obs2_self, horizon=t_len, step_t=t, variant="rl2")
                    qv2, h2_self = tnet.step(torch.from_numpy(x2s).to(device).unsqueeze(1), h2_self)  # type: ignore[operator]
                    g2 = qv2.argmax(dim=-1).cpu().numpy()
                r2_rand = rng.integers(0, SEM_N_ACTIONS, size=n_self)
                a2[:n_self] = np.where(rng.random(n_self) < 0.05, r2_rand, g2)

                obs2_ql = {k: v[n_self : n_self + n_ql] for k, v in obs2.items()}
                a2[n_self : n_self + n_ql] = ql_opp.act(obs2_ql, step_t=t)
                obs2_ucb = {k: v[n_self + n_ql :] for k, v in obs2.items()}
                a2[n_self + n_ql :] = ucb_opp.act(obs2_ucb, step_t=t)

                obs1, obs2, r1, _r2 = env.step(a1, a2)
                ep_a[:, t] = a1
                ep_opp[:, t] = a2
                ep_r[:, t] = r1.astype(np.float32)

        total_transitions += b * t_len
        for k in range(b):
            buf_obs[ptr] = ep_o[k]
            buf_act[ptr] = ep_a[k]
            buf_opp[ptr] = ep_opp[k]
            buf_rew[ptr] = ep_r[k]
            ptr = (ptr + 1) % cap
            size = min(cap, size + 1)

        qnet.train()
        td_vals, ao_vals, ar_vals = [], [], []
        mb_n = min(cfg.minibatch_episodes, size)
        for _ in range(cfg.grad_steps_per_iter):
            idx = rng.integers(0, size, size=mb_n)
            o, a, opp = buf_obs[idx].copy(), buf_act[idx].copy(), buf_opp[idx].copy()
            if cfg.augment:
                o, a, opp = permute_batch(o, a, opp, np.stack([rng.permutation(4) for _ in idx]))
            ox = torch.from_numpy(o).to(device)
            ax = torch.from_numpy(a).to(device)
            oppx = torch.from_numpy(opp).to(device)
            rx = torch.from_numpy(buf_rew[idx]).to(device)

            q_all, hs = qnet(ox)
            q_sa = q_all.gather(-1, ax.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                next_a = q_all[:, 1:, :].argmax(dim=-1, keepdim=True)
                tq, _ = tnet(ox)
                next_q = tq[:, 1:, :].gather(-1, next_a).squeeze(-1)
                tgt = rx.clone()
                tgt[:, :-1] += cfg.gamma * next_q

            td_loss = nn.functional.mse_loss(q_sa, tgt)
            if cfg.aux_mode == "yr":
                if is_eq:
                    opp_logits, r_pred = qnet.predict_aux(hs, ax)  # type: ignore[operator]
                else:
                    a_oh = nn.functional.one_hot(ax, num_classes=SEM_N_ACTIONS).float()
                    ha = torch.cat([hs, a_oh], dim=-1)
                    opp_logits = qnet.pred_opp(ha)  # type: ignore[operator]
                    r_pred = qnet.pred_r(ha).squeeze(-1)  # type: ignore[operator]
                start = 4 if cfg.feedback == "masked" else 0
                opp_loss = nn.functional.cross_entropy(opp_logits[:, start:].reshape(-1, SEM_N_ACTIONS), oppx[:, start:].reshape(-1))
                r_loss = nn.functional.mse_loss(r_pred[:, start:], rx[:, start:])
            else:
                opp_loss = torch.tensor(0.0, device=device)
                r_loss = torch.tensor(0.0, device=device)

            loss = td_loss + cfg.aux_opp_weight * opp_loss + cfg.aux_r_weight * r_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(qnet.parameters(), cfg.max_grad_norm)
            opt.step()

            with torch.no_grad():
                tau = cfg.polyak_tau
                for p, tp in zip(qnet.parameters(), tnet.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

            td_vals.append(float(td_loss.item()))
            ao_vals.append(float(opp_loss.item()))
            ar_vals.append(float(r_loss.item()))

        if it == 1 or it == cfg.n_iters or (it % cfg.log_interval == 0):
            curve.append(
                {
                    "update": float(it),
                    "transitions": float(total_transitions),
                    "eps": float(eps),
                    "mean_return": float(np.mean(ep_r.sum(axis=1))),
                    "td_loss": float(np.mean(td_vals)),
                    "aux_opp_loss": float(np.mean(ao_vals)),
                    "aux_r_loss": float(np.mean(ar_vals)),
                }
            )

    qnet.eval()
    return qnet, curve, total_transitions


def _fit(job):
    cfg, method, seed, provenance = job
    torch.set_num_threads(1); torch.manual_seed(seed)
    folder = Path(cfg['output_dir'])/'fits'/f'{method}_seed{seed}'
    checkpoint, receipt_path = folder/'checkpoint.pt', folder/'receipt.json'
    contract = _fingerprint(dict(config={k:v for k,v in cfg.items() if k != 'workers'}, method=method,
                                 seed=seed, provenance=provenance))
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['contract_sha256'] != contract or not checkpoint.exists() or
            receipt['checkpoint_sha256'] != _digest(checkpoint) or
            receipt['curve_sha256'] != _digest(folder/'train_curve.csv')):
            raise ValueError(f'fit integrity mismatch: {folder}')
        return dict(method=method, resumed=True, **receipt)
    if checkpoint.exists(): raise ValueError(f'unreceipted checkpoint: {checkpoint}')
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter(); hessian = 0.; task_stream = []
    if method in ABLATIONS:
        a = cfg['ablation']
        tc = SemanticTrainConfig(arch='equivariant', feedback='full',
             hidden_dim=cfg['hidden_dim'], seed=seed, augment=method == ABLATIONS[2], horizon=cfg['horizon'],
             **{k:a[k] for k in ('n_iters','warmup_iters','batch_episodes','replay_capacity','grad_steps_per_iter',
                                'minibatch_episodes','lr','gamma','polyak_tau','aux_opp_weight','aux_r_weight')})
        model, curve, transitions = train_ablation(tc, method)
        target = deepcopy(model)
    else:
        model = make_model(method, cfg); target = deepcopy(model)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['outer_lr'])
        rng = np.random.default_rng(seed)
        pools, curve, transitions = {}, [], 0
        for it in range(cfg['maml_iterations']):
            eps = 1. if it < cfg['maml_warmup_iters'] else max(.05, .85*(1-(it-cfg['maml_warmup_iters'])/
                    max(1, .8*(cfg['maml_iterations']-cfg['maml_warmup_iters']))))
            tasks = rng.integers(64, size=cfg['meta_batch_tasks'])
            task_stream.append(tasks.tolist())
            batches, returns = [], []
            for j, task in enumerate(tasks):
                n = cfg['support_episodes']+cfg['query_episodes']
                batch, _ = collect_pair(model, None, 'in_dist', [task]*n, cfg,
                                       seed*100000+it*cfg['meta_batch_tasks']+j, eps)
                transitions += batch['a'].numel(); returns.extend(batch['r'].sum(-1).tolist())
                pools[task] = {k:torch.cat((pools[task][k],v))[-cfg['replay_capacity']:] if task in pools else v
                               for k,v in batch.items()}
                support, query, _, _ = split_replay(pools[task], cfg['support_episodes'],cfg['query_episodes'],rng)
                batches.append((support,query))
            loss_value = 0.
            if it >= cfg['maml_warmup_iters']:
                if method == NEURAL[0]:
                    batch = _merge([b for pair in batches for b in pair])
                    loss = public_loss(model, OrderedDict(model.named_parameters()), batch,
                                       ddqn_targets(model,target,batch,gamma=cfg['gamma']),
                                       cfg['lambda_y'],cfg['lambda_r'],1.)
                    optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5.)
                    optimizer.step()
                    with torch.no_grad():
                        for p,tp in zip(model.parameters(),target.parameters()): tp.lerp_(p,cfg['tau'])
                    loss_value = loss.item()
                else:
                    second = method != 'equiv_fomaml'
                    if second and it % cfg['diagnostic_every'] == 0:
                        exact = maml_meta_step(model,target,batches,second_order=True,**_options(cfg))
                        first = maml_meta_step(model,target,batches,second_order=False,**_options(cfg))
                        hessian = float(torch.cat([(exact['grads'][k]-first['grads'][k]).flatten()
                                                   for k in exact['grads']]).norm())
                    loss_value = maml_meta_step(model,target,batches,second_order=second,optimizer=optimizer,
                                               tau=cfg['tau'],**_options(cfg))['loss']
            curve.append(dict(iteration=it, transitions=transitions, loss=loss_value, epsilon=eps,
                              mean_return=float(np.mean(returns)), median_return=float(np.median(returns)),
                              hessian_grad_diff_norm=hessian))
        assert transitions == transition_budget(cfg)
    _atomic_torch(checkpoint, dict(state_dict=model.state_dict(),target_state_dict=target.state_dict(),
                                  config=cfg,seed=seed,git_commit=provenance['git_commit']))
    tmp = folder/'train_curve.tmp'; _write_csv(tmp,curve); tmp.replace(folder/'train_curve.csv')
    receipt = dict(config=cfg,seed=seed,git_commit=provenance['git_commit'],contract_sha256=contract,
                   checkpoint_sha256=_digest(checkpoint),curve_sha256=_digest(folder/'train_curve.csv'),
                   offline_train_transitions=transitions,wall_seconds=time.perf_counter()-start,
                   task_stream_sha256=_fingerprint(task_stream) if method in TRAINED else None,
                   hessian_grad_diff_norm=hessian,parameter_count=sum(p.numel() for p in model.parameters()))
    _atomic_write_json(receipt_path,receipt)
    return dict(method=method,resumed=False,**receipt)


def _load(cfg, method, seed):
    source = NEURAL[0] if method == NEURAL[1] else method
    sealed = source in (ABLATIONS[0], ABLATIONS[3])
    name = {ABLATIONS[0]:'equiv_aux_yr_n4_b1', ABLATIONS[3]:'onehot_aux_yr_s128_aug'}.get(source,source)
    folder = Path(cfg['sealed_dir'] if sealed else cfg['output_dir'])/'fits'/f'{name}_seed{seed}'
    checkpoint = folder/'checkpoint.pt'
    receipt = json.loads((folder/'receipt.json').read_text())
    if receipt['checkpoint_sha256'] != _digest(checkpoint): raise ValueError(f'checkpoint integrity mismatch: {checkpoint}')
    if receipt['seed'] != seed: raise ValueError('checkpoint seed mismatch')
    payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
    if sealed:
        c = receipt['config']; a = cfg['ablation']
        expected = dict(arch='equivariant' if source == ABLATIONS[0] else 'onehot', hidden_dim=32 if source == ABLATIONS[0] else 128,
                        n_sem_train=4, feedback='full', augment=source == ABLATIONS[3], horizon=cfg['horizon'])
        expected.update({k:a[k] for k in ('n_iters','warmup_iters','batch_episodes','replay_capacity',
                         'grad_steps_per_iter','minibatch_episodes','lr','gamma','polyak_tau','aux_opp_weight','aux_r_weight')})
        if any(c.get(k, False if k == 'augment' else 'full' if k == 'feedback' else None) != v for k,v in expected.items()):
            raise ValueError(f'sealed training contract mismatch: {folder}')
        norm = lambda d: {'augment': False, 'feedback': 'full', **d}
        if norm(payload['config']) != norm(c): raise ValueError('sealed payload/receipt config mismatch')
    model = make_model(source,cfg); target = deepcopy(model)
    model.load_state_dict(payload['state_dict']); target.load_state_dict(payload.get('target_state_dict',payload['state_dict']))
    return model,target,_digest(checkpoint)


def evaluate_instance(model1, target1, model2, target2, method, k, cfg, seed, suite, task, selfplay=False):
    """Adapt independently after live support, then reset recurrent state for queries."""
    originals = (model1,model2)
    models = [deepcopy(model1),deepcopy(model2)]
    players = (Player(models[0],1,seed+13),Player(models[1],1,seed+29))
    support = [[],[]]
    for episode in range(k):
        pair = collect_pair(*models,suite,[task],cfg,seed+episode,cfg['eval_adapt_eps'],players)
        for i in range(2): support[i].append(pair[i])
    deltas = [0.,0.]
    for i,(model,target) in enumerate(zip(models,(target1,target2))):
        if model is None: continue
        if k and method in (NEURAL[1],NEURAL[2],NEURAL[3],NEURAL[4]):
            fast = adapt_parameters(model,target,_merge(support[i]),**_options(cfg,True))
            model.load_state_dict(fast)
        deltas[i] = float(sum((p-q).square().sum() for p,q in zip(model.parameters(),originals[i].parameters())).sqrt().detach())
    rewards, counterparts, early, high, mutual, miscoord = [],[],[],[],[],[]
    query_seeds = [seed+50000+j for j in range(cfg['eval_query_episodes'])]
    for qseed in query_seeds:
        # Query action RNG is CRN too: support consumption cannot shift tie breaks.
        for i, player in enumerate(players):
            if player.model is not None:
                player.rng = np.random.default_rng(qseed + (13 if i == 0 else 29))
        p1,p2 = collect_pair(*models,suite,[task],cfg,qseed,0.,players)
        rewards.extend(p1['r'].sum(-1).tolist()); counterparts.extend(p2['r'].sum(-1).tolist())
        early.extend(p1['r'][:,:4].mean(-1).tolist())
        perms = _TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS
        roles = np.asarray(perms)[int(task)%len(perms)]
        a,b = roles[p1['a'].numpy()],roles[p2['a'].numpy()]
        late = slice(12,None) if cfg['horizon'] > 12 else slice(0,None)
        high.append(float(((a[:,late]==1)&(b[:,late]==1)).mean()))
        mutual.append(float(((a[:,late]==b[:,late])&np.isin(a[:,late],[1,2])).mean()))
        miscoord.append(float((((a[:,:8]==1)&(b[:,:8]==2))|((a[:,:8]==2)&(b[:,:8]==1))).mean()))
    s1 = sum(float(b['r'].sum()) for b in support[0]); s2 = sum(float(b['r'].sum()) for b in support[1])
    welfare = (np.asarray(rewards)+counterparts).tolist()
    return dict(query_returns=welfare if selfplay else rewards, p1_returns=rewards, p2_returns=counterparts,
                welfare_mean=float(np.mean(welfare)),welfare_median=float(np.median(welfare)),welfare_returns=welfare,
                p1_return=float(np.mean(rewards)),p2_return=float(np.mean(counterparts)),
                query_mean_return=float(np.mean(welfare if selfplay else rewards)),
                query_median=float(np.median(welfare if selfplay else rewards)),
                cumulative_cost_inclusive_return=s1+sum(rewards),
                cumulative_cost_inclusive_welfare=s1+s2+sum(welfare),
                early_adaptation_auc=float(np.mean(early)),high_eq_late_rate=float(np.mean(high)),
                mutual_eq_late_rate=float(np.mean(mutual)),miscoord_early_rate=float(np.mean(miscoord)),
                param_delta_l2=deltas[0],p2_param_delta_l2=deltas[1],query_seeds=query_seeds,
                online_eval_transitions=(k+cfg['eval_query_episodes'])*cfg['horizon'])


def _ablation_metrics(model1,model2,suite,cfg,seed,selfplay):
    n = cfg['n_eval_episodes']
    n_rules = build_semantic_bank(eval_suite=suite)['n_rules']
    if n % n_rules: raise ValueError('n_eval_episodes must balance every suite rule bank')
    tasks = np.tile(np.arange(n_rules),n//n_rules)
    a,b = collect_pair(model1,model2,suite,tasks,cfg,seed)
    r,s = a['r'].numpy(),b['r'].numpy()
    p1,p2 = r.sum(-1),s.sum(-1); welfare=p1+p2
    roles=np.asarray(_TRAIN_PERMS if suite=='in_dist' else _TEST_PERMS)[tasks % (16 if suite=='in_dist' else 8)]
    aa=np.take_along_axis(roles,a['a'].numpy(),1); bb=np.take_along_axis(roles,b['a'].numpy(),1)
    late=slice(12,None) if cfg['horizon']>12 else slice(None)
    values=welfare if selfplay else p1
    return dict(query_returns=values.tolist(),query_mean_return=float(values.mean()),query_median=float(np.median(values)),
                p1_return=float(p1.mean()),p2_return=float(p2.mean()),welfare_mean=float(welfare.mean()),
                welfare_median=float(np.median(welfare)),welfare_returns=welfare.tolist(),early_adaptation_auc=float(r[:,:4].mean()),
                high_eq_late_rate=float(((aa[:,late]==1)&(bb[:,late]==1)).mean()),
                mutual_eq_late_rate=float(((aa[:,late]==bb[:,late])&np.isin(aa[:,late],[1,2])).mean()),
                miscoord_early_rate=float((((aa[:,:8]==1)&(bb[:,:8]==2))|((aa[:,:8]==2)&(bb[:,:8]==1))).mean()),
                cumulative_cost_inclusive_return=float(p1.sum()),cumulative_cost_inclusive_welfare=float(welfare.sum()),
                param_delta_l2=0.,p2_param_delta_l2=0.,online_eval_transitions=n*cfg['horizon'])


def _evaluate(job):
    cfg,part,seed = job
    torch.set_num_threads(1)
    seeds=cfg['seeds']; seed2=seeds[(seeds.index(seed)+1)%len(seeds)]
    names=TRAINED if part=='maml' else ABLATIONS
    loaded={}; dependencies={}
    for s in (seed,seed2):
        for method in names:
            model,target,digest=_load(cfg,method,s)
            loaded[method,s]=(model,target); dependencies[f'{method}_{s}']=digest
    path=Path(cfg['output_dir'])/'eval'/f'{part}_seed{seed}.json'
    receipt_path=path.with_suffix('.receipt.json')
    contract=_fingerprint(dict(config={k:v for k,v in cfg.items() if k!='workers'},part=part,seed=seed,
                               dependencies=dependencies))
    if receipt_path.exists():
        saved=json.loads(receipt_path.read_text())
        if not path.exists() or saved['sha256']!=_digest(path) or saved['contract_sha256']!=contract:
            raise ValueError(f'evaluation integrity mismatch: {path}')
        return json.loads(path.read_text())['rows']
    if path.exists(): raise ValueError(f'unreceipted evaluation: {path}')
    rows=[]
    suites=SUITES[1:] if part=='maml' else SUITES
    for si,suite in enumerate(suites):
        for regime in ('vs_ucb','self_xseed'):
            if part=='maml' and regime=='self_xseed' and suite!='unseen_family': continue
            selfplay=regime=='self_xseed'
            methods=NEURAL+('ucb_vs_ucb',) if part=='maml' else ABLATIONS+('ucb',)
            for method in methods:
                ref=method in ('ucb','ucb_vs_ucb')
                source=NEURAL[0] if method==NEURAL[1] else method
                model,target=(None,None) if ref else loaded[source,seed]
                model2,target2=loaded[source,seed2] if selfplay and not ref else (None,None)
                crn=cfg['eval_seed_base']+seed*1000000+si*100000
                if part=='ablation':
                    metrics=_ablation_metrics(model,model2,suite,cfg,crn,selfplay)
                    rows.append(dict(part=part,regime=regime,suite=suite,seed=seed,partner_seed=seed2,
                                     instance=0,method=method,K=0,**metrics))
                    continue
                n_rules=build_semantic_bank(eval_suite=suite)['n_rules']
                rng=np.random.default_rng(cfg['eval_seed_base']+si)
                tasks=np.resize(rng.permutation(n_rules),cfg['eval_task_instances'])
                for instance,task in enumerate(tasks):
                    for k in cfg['k_shots']:
                        metrics=evaluate_instance(model,target,model2,target2,method,k,cfg,crn+instance*1000,
                                                  suite,int(task),selfplay)
                        rows.append(dict(part=part,regime=regime,suite=suite,seed=seed,partner_seed=seed2,
                                         instance=instance,method=method,K=k,**metrics))
    _atomic_write_json(path,dict(config=cfg,seed=seed,git_commit=_git_commit(),dependencies=dependencies,rows=rows))
    _atomic_write_json(receipt_path,dict(sha256=_digest(path),contract_sha256=contract,dependencies=dependencies,
                       seed=seed,git_commit=_git_commit(),config=cfg,
                       online_eval_transitions=sum(r['online_eval_transitions'] for r in rows)))
    return rows


def _contrast(deltas,cfg):
    """Paired resampling of training seeds, task instances, then query episodes."""
    seed_means=deltas.mean((1,2)); ci=student_t_ci(seed_means)
    rng=np.random.default_rng(cfg['bootstrap_seed']); boot=[]
    for _ in range(cfg['n_bootstrap']):
        draw=deltas[rng.integers(len(deltas),size=len(deltas))]
        draw=np.take_along_axis(draw,rng.integers(draw.shape[1],size=(len(draw),draw.shape[1],1)),1)
        draw=np.take_along_axis(draw,rng.integers(draw.shape[2],size=draw.shape),2)
        boot.append(draw.mean())
    low,high=np.percentile(boot,[2.5,97.5]); lo=min(low,ci['t_ci_low']); hi=max(high,ci['t_ci_high'])
    delta=cfg['delta_return']
    return dict(mean_difference=float(seed_means.mean()),bootstrap_ci_low=float(low),bootstrap_ci_high=float(high),
                **ci,positive_seeds=int((seed_means>0).sum()),negative_seeds=int((seed_means<0).sum()),
                tie_seeds=int((seed_means==0).sum()),sign_count=f'{int((seed_means>0).sum())}/{len(seed_means)}',
                verdict='SUPPORTED_POS' if lo>delta else 'SUPPORTED_NEG' if hi< -delta else
                'RESOLVED_NULL' if lo>= -delta and hi<=delta else 'INCONCLUSIVE',
                independent_unit='training_seed' if cfg.get('_regime')!='self_xseed' else 'overlapping_cross_seed_pair',
                inference_caveat='' if cfg.get('_regime')!='self_xseed' else
                'Cyclic pairs overlap training seeds; nominal intervals are descriptive, not independent-pair inference')


def _tables(rows,cfg,part,regime):
    rows=[r for r in rows if r['part']==part and r['regime']==regime]
    lookup={(r['suite'],r['seed'],r['instance'],r['method'],r['K']):r for r in rows}
    methods,contrasts=[],[]
    for suite in dict.fromkeys(r['suite'] for r in rows):
        for k in sorted(set(r['K'] for r in rows)):
            for method in dict.fromkeys(r['method'] for r in rows):
                group=[r for r in rows if r['suite']==suite and r['K']==k and r['method']==method]
                if not group: continue
                values=np.concatenate([r['query_returns'] for r in group])
                baseline='ucb_vs_ucb' if part=='maml' else 'ucb'
                ref=np.concatenate([lookup[suite,r['seed'],r['instance'],baseline,k]['query_returns'] for r in group])
                gains=[r['query_mean_return']-lookup[suite,r['seed'],r['instance'],method,0]['query_mean_return'] for r in group]
                metrics=('p1_return','p2_return','welfare_mean','early_adaptation_auc','high_eq_late_rate',
                         'mutual_eq_late_rate','miscoord_early_rate','cumulative_cost_inclusive_return',
                         'cumulative_cost_inclusive_welfare','param_delta_l2','p2_param_delta_l2')
                # Welfare median must be over episodes, not a mean of per-instance medians.
                welfare=np.concatenate([r['welfare_returns'] for r in group])
                methods.append(dict(suite=suite,regime=regime,K=k,method=method,n_seeds=len(cfg['seeds']),
                                    n_query_episodes=len(values),query_mean_return=float(values.mean()),
                                    query_median=float(np.median(values)),win_rate_vs_baseline=float((values>ref).mean()),
                                    tie_rate_vs_baseline=float((values==ref).mean()),adapt_gain_k_minus_0=float(np.mean(gains)),
                                    welfare_median=float(np.median(welfare)),
                                    **{name:float(np.mean([r[name] for r in group])) for name in metrics}))
            for left,right in (MAML_PAIRS if part=='maml' else ABLATION_PAIRS):
                instances=sorted(set(r['instance'] for r in rows if r['suite']==suite))
                diffs=np.asarray([[np.asarray(lookup[suite,s,i,left,k]['query_returns'])-
                                   lookup[suite,s,i,right,k]['query_returns'] for i in instances] for s in cfg['seeds']])
                contrasts.append(dict(suite=suite,regime=regime,K=k,contrast=left+' - '+right,
                                      **_contrast(diffs,{**cfg,'_regime':regime})))
    return methods,contrasts


def _gate0(cfg):
    return dict(semantic_uniform_partner={suite:_exact_sym_suite_gate0(build_semantic_bank(eval_suite=suite)['r1'],
                horizon_short=4,horizon_full=cfg['horizon']) for suite in SUITES},
                interpretation='Uniform-partner information diagnostic only; no exact adaptive-UCB/self-play oracle',
                must_change_opening='False under symmetric uniform-partner diagnostic; unverified for live opponents')


def run_study(config,workers=None,part='all'):
    defaults=json.loads((Path(__file__).resolve().parents[2]/'configs/equiv_maml_ablation.json').read_text())
    cfg={**defaults,**config,'ablation':{**defaults['ablation'],**config.get('ablation',{})}}
    if workers is not None: cfg['workers']=workers
    if part not in ('all','maml','ablation'): raise ValueError('unknown part')
    if len(cfg['seeds'])<2 or len(set(cfg['seeds']))!=len(cfg['seeds']): raise ValueError('distinct seeds >=2 required')
    if 0 not in cfg['k_shots'] or any(k<0 for k in cfg['k_shots']): raise ValueError('K must include zero and be nonnegative')
    for key in ('workers','horizon','maml_iterations','meta_batch_tasks','support_episodes','query_episodes',
                'inner_steps','eval_inner_steps','eval_query_episodes','eval_task_instances','diagnostic_every','n_bootstrap'):
        if cfg[key]<1: raise ValueError(f'{key} must be positive')
    if cfg['maml_iterations']<=cfg['maml_warmup_iters']: raise ValueError('post-warmup updates required')
    if cfg['replay_capacity']<cfg['support_episodes']+cfg['query_episodes']: raise ValueError('insufficient replay')
    torch.set_num_threads(1)
    if part in ('all','ablation'):
        for seed in cfg['seeds']:
            for method in (ABLATIONS[0], ABLATIONS[3]):
                _load(cfg,method,seed)
    root=Path(cfg['output_dir']); root.mkdir(parents=True,exist_ok=True)
    provenance=dict(git_commit=_git_commit(),source_sha256=_digest(__file__),
                    dependencies_sha256={name:_digest(Path(__file__).parent/name) for name in
                     ('study_u3b_maml_vs_incontext.py','study_exp3b_controls.py','study_exp2b.py',
                      'agents/equivariant_drqn.py','envs/semantic_games.py')})
    contract=_fingerprint(dict(config={k:v for k,v in cfg.items() if k!='workers'},**provenance))
    manifest_path=root/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['contract_sha256']!=contract: raise ValueError('manifest contract mismatch; choose fresh output_dir')
    else:
        manifest=dict(config=cfg,seeds=cfg['seeds'],timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                      contract_sha256=contract,**provenance,gate0=_gate0(cfg))
        _atomic_write_json(manifest_path,manifest)
    parts=('maml','ablation') if part=='all' else (part,)
    jobs=[(cfg,m,s,provenance) for p in parts for m in (TRAINED if p=='maml' else ABLATIONS[1:3]) for s in cfg['seeds']]
    eval_jobs=[(cfg,p,s) for p in parts for s in cfg['seeds']]
    if cfg['workers']==1:
        fits=list(map(_fit,jobs)); evaluated=list(map(_evaluate,eval_jobs))
    else:
        with ProcessPoolExecutor(cfg['workers'],mp_context=mp.get_context('spawn')) as pool:
            fits=list(pool.map(_fit,jobs)); evaluated=list(pool.map(_evaluate,eval_jobs))
    rows=[r for group in evaluated for r in group]; tables={}
    for p in parts:
        for regime in ('vs_ucb','self_xseed'):
            a,b=_tables(rows,cfg,p,regime)
            prefix='equiv_maml_'+('selfplay' if regime=='self_xseed' else 'vs_ucb') if p=='maml' else 'equiv_mechanism_ablation'
            for suffix,values in (('methods',a),('contrasts',b)):
                tables.setdefault(prefix+'_'+suffix,[]).extend(values)
    destination=Path(cfg['results_dir']); (destination/'tables').mkdir(parents=True,exist_ok=True)
    for name,table in tables.items():
        path=destination/'tables'/f'{name}.csv'; tmp=path.with_suffix('.tmp'); _write_csv(tmp,table); tmp.replace(path)
    summary=dict(config=cfg,fits=fits,tables=tables,online_ft_extra_offline_transitions=0,
                 maml_offline_transitions_per_trained_method=transition_budget(cfg),
                 selfplay_inference_caveat='Cyclic cross-seed pairs overlap; intervals are descriptive',
                 ablation_causal_caveat='Architectures also differ in parameter count and optimization; contrasts isolate design choices, not capacity-matched effects')
    _atomic_write_json(root/'summary.json',summary)
    _atomic_write_json(destination/'manifest.json',manifest); _atomic_write_json(destination/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/equiv_maml_ablation.json')
    parser.add_argument('--workers',type=int)
    parser.add_argument('--part',choices=('all','maml','ablation'),default='all')
    args=parser.parse_args(); run_study(json.loads(Path(args.config).read_text()),args.workers,args.part)


if __name__=='__main__': main()
