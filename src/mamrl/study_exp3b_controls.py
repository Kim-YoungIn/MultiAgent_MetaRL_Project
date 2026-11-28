"""SPEC v3.0 Exp 3B: Anti-Memorization (S4-Equivariant DRQN) + Semantic Game-Rule Diversity (D-031).

Compares:
- Exact S_4 Permutation-Equivariant DRQN ('equiv_aux_yr', 'equiv_vanilla') vs
  Standard One-Hot DRQN ('onehot_aux_yr', 'onehot_vanilla') vs Non-Meta ('q_learner', 'ucb')
- Integrated D-031 Semantic Diversity vs Exposure Factorial:
  - n2_b1 (2 semantic families, 1x budget)
  - n4_b1 (4 semantic families, 1x budget -> fixed-budget diversity)
  - n4_b2 (4 semantic families, 2x budget -> exposure-matched diversity)

Evaluated across 4 cleanly separated generalization suites:
1. in_dist        : Seen semantic families x Seen permutations
2. unseen_perm    : Seen semantic families x Held-Out permutations (anti-memorization)
3. unseen_params  : Held-Out payoff parameterizations (all 4 families) x Held-Out permutations
4. unseen_family  : Brand-new 5th strategic family ('dual_eq_battle') x Held-Out permutations

Usage:
    PYTHONPATH=src .venv/bin/python -m mamrl.study_exp3b --config configs/exp3b_equivariant_semantic.json --workers 6
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import torch
import torch.nn as nn

from mamrl.agents.equivariant_drqn import (
    TOKEN_FEAT_DIM,
    EquivariantDRQNPolicy,
    EquivariantRecurrentQNet,
    encode_equivariant_tokens_batch,
)
from mamrl.envs.semantic_games import SEM_N_ACTIONS, VectorizedSemanticGameEnv
from mamrl.eval.audit_v3 import hierarchical_paired_bootstrap
from mamrl.study_exp2b import (
    SYM_OBS_DIM,
    SymNeuralDRQNPolicy,
    SymPolicy,
    SymQLearningPolicy,
    SymUCBPolicy,
    SymmetricRecurrentQNet,
    encode_sym_obs_batch,
)


@dataclass
class SemanticTrainConfig:
    arch: str = "equivariant"    # "equivariant" or "onehot"
    aux_mode: str = "yr"         # "yr" or "none"
    n_sem_train: int = 4         # 2 or 4
    n_iters: int = 350
    warmup_iters: int = 50
    horizon: int = 24
    hidden_dim: int = 32         # 32 per token for equivariant; 64 flat for onehot
    batch_episodes: int = 64
    replay_capacity: int = 8192
    grad_steps_per_iter: int = 8
    minibatch_episodes: int = 128
    gamma: float = 1.0
    lr: float = 3e-3
    polyak_tau: float = 0.05
    aux_opp_weight: float = 1.5
    aux_r_weight: float = 1.0
    eps_start: float = 0.85
    eps_end: float = 0.05
    max_grad_norm: float = 5.0
    log_interval: int = 25
    seed: int = 0
    device: str = "cpu"
    feedback: str = "full"
    augment: bool = False


def train_semantic_meta_agent(cfg: SemanticTrainConfig) -> tuple[nn.Module, list[dict[str, float]], int]:
    """Train Equivariant or One-Hot DRQN on VectorizedSemanticGameEnv (eval_suite='in_dist' ONLY)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    is_eq = cfg.arch == "equivariant"

    if is_eq:
        qnet: nn.Module = EquivariantRecurrentQNet(TOKEN_FEAT_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
        tnet: nn.Module = EquivariantRecurrentQNet(TOKEN_FEAT_DIM, cfg.hidden_dim, SEM_N_ACTIONS).to(device)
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
                    x1 = encode_control_tokens(obs1, horizon=t_len, step_t=t, feedback=cfg.feedback)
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
                    x2s = encode_control_tokens(obs2_self, horizon=t_len, step_t=t, feedback=cfg.feedback)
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



def encode_control_tokens(obs, *, horizon, step_t, feedback):
    x = encode_equivariant_tokens_batch(obs, n_actions=4, horizon=horizon, step_t=step_t)
    if feedback == "prior" or (feedback == "masked" and step_t <= 4):
        x[:, :, 1:4] = 0
    return x


def permute_batch(obs, actions, opponents, permutations):
    """Per-episode old-label -> new-label permutation; scalar features are invariant."""
    out = obs.copy()
    for i, p in enumerate(permutations):
        out[i, :, p] = obs[i, :, :4].T
        out[i, :, 4 + p] = obs[i, :, 4:8].T
    return out, np.take_along_axis(permutations, actions, axis=1), np.take_along_axis(permutations, opponents, axis=1)


class ControlEquivariantPolicy(EquivariantDRQNPolicy):
    def __init__(self, *args, feedback="full", **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = feedback

    @torch.no_grad()
    def act(self, obs, step_t):
        x = encode_control_tokens(obs, horizon=self.horizon, step_t=step_t, feedback=self.feedback)
        q, self._h = self.model.step(torch.from_numpy(x).to(self.device), self._h)
        return np.argmax(q.cpu().numpy() + self._rng.uniform(0, 1e-7, size=q.shape), axis=-1).astype(np.int64)


def load_policy(cfg, name, seed):
    if name == "ucb":
        return SymUCBPolicy(beta=1.0)
    if name == "q_learner":
        return SymQLearningPolicy(alpha=0.35, gamma=0.50, epsilon=0.12)
    old = name in ("equiv_aux_yr_n4_b1", "onehot_aux_yr_n4_b1")
    root = Path(cfg["existing_dir"] if old else cfg["output_dir"])
    payload = torch.load(root / "fits" / f"{name}_seed{seed}" / "checkpoint.pt", map_location="cpu", weights_only=False)
    c = payload["config"]
    if c["arch"] == "equivariant":
        model = EquivariantRecurrentQNet(TOKEN_FEAT_DIM, c["hidden_dim"], 4)
        model.load_state_dict(payload["state_dict"]); model.eval()
        return ControlEquivariantPolicy(model, name=name, horizon=cfg["horizon"], feedback=c.get("feedback", "full"))
    model = SymmetricRecurrentQNet(SYM_OBS_DIM, c["hidden_dim"], 4)
    model.load_state_dict(payload["state_dict"]); model.eval()
    return SymNeuralDRQNPolicy(model, name=name, variant="rl2", horizon=cfg["horizon"])


def evaluate(p1, p2, suite, n, horizon, seed):
    from mamrl.envs.semantic_games import _TRAIN_PERMS, _TEST_PERMS
    env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite=suite, batch_size=n, horizon=horizon, seed=seed)
    if n % env.n_rules:
        raise ValueError("n_eval_episodes must be divisible by every suite's rule count")
    ids = np.tile(np.arange(env.n_rules), n // env.n_rules)
    o1, o2 = env.reset(ids); p1.reset(n, seed + 13); p2.reset(n, seed + 29)
    a = np.zeros((n, horizon), dtype=int); b = a.copy(); r = np.zeros((n, horizon)); s = r.copy()
    for t in range(horizon):
        a[:, t] = p1.act(o1, t); b[:, t] = p2.act(o2, t)
        o1, o2, r[:, t], s[:, t] = env.step(a[:, t], b[:, t])
    perms = _TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS
    roles = np.asarray(perms)[ids % len(perms)]
    ra = np.take_along_axis(roles, a, axis=1); rb = np.take_along_axis(roles, b, axis=1)
    family = ids // len(perms)
    # Canonical game roles: 0 safe/anchor, 3 trap except cyclic family.
    cyclic = (family == 3) & (suite != 'unseen_family')
    trap = (ra == 3) & ~cyclic[:, None]
    # Equilibrium cells: stag/dilemma (1,1), chicken (1,2)/(2,1), dual (1,1)/(2,2); cyclic undefined.
    eq = ((ra == 1) & (rb == 1) & (family[:, None] < 2)) | (((ra == 1) & (rb == 2) | (ra == 2) & (rb == 1)) & (family[:, None] == 2))
    if suite == 'unseen_family':
        eq = (ra == rb) & ((ra == 1) | (ra == 2))
    valid = ~cyclic
    rep = a[:, 1:] == a[:, :-1]
    totals = r.sum(axis=1)
    metrics = dict(p1_mean=float(totals.mean()), p1_median=float(np.median(totals)), p1_iqr=float(np.percentile(totals,75)-np.percentile(totals,25)), welfare_mean=float((r+s).sum(axis=1).mean()), opp_mean=float(s.sum(axis=1).mean()), early_auc_1_4=float(r[:,:4].mean()), late_auc_13_24=float(r[:,12:].mean()), rep_early_1_4=float(rep[:,:3].mean()), rep_late_13_24=float(rep[:,11:].mean()), mutual_eq_rate_late=float(eq[valid,12:].mean()) if valid.any() else float('nan'), safe_rate_late=float((ra[:,12:]==0).mean()), trap_rate_all=float(trap[valid].mean()) if valid.any() else float('nan'))
    return metrics, totals


def student_t_975(df):
    """Numerical 97.5th percentile of Student's t, without a SciPy dependency."""
    import math
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    def integral(x):
        n = 1000
        h = x / n
        f = lambda z: norm * (1 + z*z/df) ** (-(df+1)/2)
        return h / 3 * (f(0) + f(x) + 4*sum(f(h*i) for i in range(1,n,2)) + 2*sum(f(h*i) for i in range(2,n,2)))
    lo, hi = 0.0, 1.0
    while integral(hi) < .475:
        hi *= 2
    for _ in range(45):
        mid = (lo + hi) / 2
        if integral(mid) < .475: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def _fit_one_control(job: dict) -> tuple[str, int, float]:
    from mamrl.study_exp3b import _write_csv, _atomic_write_json, _git_commit, _sha256_file
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    tc = SemanticTrainConfig(**job["tc"])
    fit = Path(job["fit_dir"])
    fit.mkdir(parents=True, exist_ok=True)
    ckpt = fit / "checkpoint.pt"
    if ckpt.exists():
        raise FileExistsError(f"Refusing to overwrite {ckpt}")
    model, curve, transitions = train_semantic_meta_agent(tc)
    torch.save({"state_dict": model.state_dict(), "config": tc.__dict__}, ckpt)
    _write_csv(fit / "train_curve.csv", curve)
    _atomic_write_json(
        fit / "receipt.json",
        {
            "seed": tc.seed,
            "config": tc.__dict__,
            "git_commit": _git_commit(),
            "offline_train_transitions": transitions,
            "checkpoint_sha256": _sha256_file(ckpt),
        },
    )
    return job["name"], tc.seed, round(time.perf_counter() - t0, 1)


def run_study(cfg):
    from mamrl.study_exp3b import _write_csv, _atomic_write_json, _git_commit, _sha256_file
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output directory {out}')
    torch.set_num_threads(1)
    existing = {}
    for name in ('equiv_aux_yr_n4_b1', 'onehot_aux_yr_n4_b1'):
        for seed in cfg['seeds']:
            path = Path(cfg['existing_dir']) / 'fits' / f'{name}_seed{seed}' / 'checkpoint.pt'
            existing[f'{name}_seed{seed}'] = {'path': str(path), 'sha256': _sha256_file(path)}
    manifest_payload = {'config': cfg, 'existing_checkpoints': existing, 'git_commit': _git_commit(), 'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version(), 'parameter_counts': {'onehot_64': sum(p.numel() for p in SymmetricRecurrentQNet(SYM_OBS_DIM,64,4).parameters()), 'onehot_128': sum(p.numel() for p in SymmetricRecurrentQNet(SYM_OBS_DIM,128,4).parameters()), 'equivariant_32': sum(p.numel() for p in EquivariantRecurrentQNet(TOKEN_FEAT_DIM,32,4).parameters())}}
    _atomic_write_json(out / 'manifest.json', manifest_payload)
    seeds = cfg['seeds']
    jobs = []
    for name, condition in cfg['conditions'].items():
        for seed in seeds:
            tc = SemanticTrainConfig(arch=condition['arch'], hidden_dim=condition['hidden_dim'], feedback=condition.get('feedback','full'), augment=condition.get('augment',False), aux_mode=condition.get('aux_mode','yr'), n_iters=cfg['n_iters'], warmup_iters=cfg['warmup_iters'], batch_episodes=cfg['batch_episodes'], horizon=cfg['horizon'], gamma=cfg['gamma'], lr=cfg['lr'], grad_steps_per_iter=cfg.get('grad_steps_per_iter',8), minibatch_episodes=cfg.get('minibatch_episodes',128), replay_capacity=cfg.get('replay_capacity',8192), seed=seed)
            jobs.append({"name": name, "fit_dir": str(out / 'fits' / f'{name}_seed{seed}'), "tc": tc.__dict__})
    workers = int(cfg.get('workers', 1))
    print(f"[Exp 3B Controls] Launching {len(jobs)} fits across {workers} workers...", flush=True)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fit_one_control, j) for j in jobs]
            done = 0
            for f in as_completed(futs):
                nm, sd, ws = f.result()
                done += 1
                print(f"  [{done}/{len(jobs)}] {nm} seed={sd} ({ws}s)", flush=True)
    else:
        for done, j in enumerate(jobs, 1):
            nm, sd, ws = _fit_one_control(j)
            print(f"  [{done}/{len(jobs)}] {nm} seed={sd} ({ws}s)", flush=True)
    names = ['equiv_aux_yr_n4_b1', 'onehot_aux_yr_n4_b1'] + list(cfg['conditions'])
    matchups = [('ucb_vs_ucb','ucb','ucb',False)]
    for name in names:
        matchups += [(name+'__vs_ucb',name,'ucb',False),(name+'__vs_q_learner',name,'q_learner',False),(name+'__xseed',name,name,True)]
    rows=[]; contrasts=[]
    for si,suite in enumerate(['in_dist','unseen_perm','unseen_params','unseen_family']):
        arrays={}
        for label,first,second,xseed in matchups:
            ms=[]; vals=[]
            for i,seed in enumerate(seeds):
                seed2=seeds[(i+1)%len(seeds)] if xseed else seed
                m,v=evaluate(load_policy(cfg,first,seed),load_policy(cfg,second,seed2),suite,cfg['n_eval_episodes'],cfg['horizon'],cfg.get('eval_seed_base',99000)+si*1000+seed*17)
                ms.append(m); vals.append(v)
            arrays[label]=np.stack(vals)
            row={'suite':suite,'matchup':label}
            row.update({k:float(np.mean([m[k] for m in ms])) for k in ms[0]})
            row['p1_median']=float(np.median(arrays[label])); row['p1_iqr']=float(np.percentile(arrays[label],75)-np.percentile(arrays[label],25))
            rows.append(row)
        first='equiv_aux_yr_n4_b1__vs_ucb'
        for other in ['onehot_aux_yr_s128_aug','onehot_aux_yr_aug','onehot_aux_yr_s128','equiv_aux_yr_masked','equiv_prior_only','onehot_aux_yr_n4_b1','ucb']:
            second='ucb_vs_ucb' if other=='ucb' else other+'__vs_ucb'
            diff=arrays[first]-arrays[second]; means=diff.mean(axis=1)
            res=hierarchical_paired_bootstrap(arrays[first],arrays[second],practical_threshold=cfg.get('delta_return',0.3),n_boot=cfg.get('n_bootstrap',10000),seed=88001)
            half=student_t_975(len(seeds)-1)*means.std(ddof=1)/np.sqrt(len(seeds)) if len(seeds)>1 else float('nan')
            contrasts.append({'suite':suite,'contrast':first+'_minus_'+second, **res, 't_ci_low':float(means.mean()-half),'t_ci_high':float(means.mean()+half),'seeds_positive':int((means>1e-9).sum()),'seeds_negative':int((means< -1e-9).sum()),'seeds_tied':int((abs(means)<=1e-9).sum())})
    _write_csv(out/'tables'/'matchups.csv',rows); _write_csv(out/'tables'/'paired_contrasts.csv',contrasts)
    if cfg.get('results_dir'):
        res_dir = Path(cfg['results_dir'])
        _atomic_write_json(res_dir / 'manifest.json', manifest_payload)
        _write_csv(res_dir / 'tables' / 'matchups.csv', rows)
        _write_csv(res_dir / 'tables' / 'paired_contrasts.csv', contrasts)
    print(f"[DONE] Exp 3B Controls finished -> {cfg.get('results_dir', out)}", flush=True)
    return rows, contrasts


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--config',default='configs/exp3b_controls.json'); parser.add_argument('--workers',type=int,default=0); args=parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.workers > 0:
        cfg['workers'] = args.workers
    run_study(cfg)

if __name__ == '__main__':
    main()
