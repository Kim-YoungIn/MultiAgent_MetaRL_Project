"""Exp 6 ordinal games: single-family learning, context gates, online transfer."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mamrl.envs.ordinal_games import FAMILIES, initial_state, output, transition


class PublicEncoder:
    """Encode only previous public actions and focal reward (turns are zero based)."""
    def __init__(self, horizon: int, variant: str = "full", mask_k: int = 8):
        if horizon < 1 or mask_k < 0 or variant not in {"full", "masked", "prior_only"}:
            raise ValueError("invalid encoder configuration")
        self.horizon, self.variant, self.mask_k = horizon, variant, mask_k

    def __call__(self, obs: dict, is_restored=False) -> np.ndarray:
        a = np.asarray(obs['prev_self_action'], dtype=int)
        y = np.asarray(obs['prev_opp_action'], dtype=int)
        r = np.asarray(obs['prev_self_reward'], dtype=float)
        t = np.asarray(obs['turn'], dtype=int)
        start = np.asarray(obs['is_start'], dtype=bool)
        if np.any((a < 0) | (a > 3)) or np.any((y < -1) | (y > 3)):
            raise ValueError('invalid action')
        visible = (~start) & (y >= 0)
        if self.variant == 'masked':
            visible &= t > self.mask_k
        elif self.variant == 'prior_only':
            visible &= False
        aa = np.eye(4, dtype=np.float32)[a] * (~start)[..., None]
        yy = np.eye(4, dtype=np.float32)[np.maximum(y, 0)] * visible[..., None]
        rest = np.broadcast_to(np.asarray(is_restored, dtype=float), a.shape)
        return np.concatenate((aa, yy, (r * visible / 3)[..., None],
                               start[..., None], (t / self.horizon)[..., None],
                               rest[..., None]), axis=-1).astype(np.float32)


def recurrent_double_dqn_targets(q_all, target_net, inputs, rewards, gamma, dones=None):
    """Bootstrap t from both networks' full-history output at t+1."""
    with torch.no_grad():
        target_all = target_net(inputs)
        if isinstance(target_all, tuple):
            target_all = target_all[0]
        if q_all.shape != target_all.shape or q_all.shape[1] != rewards.shape[1] + 1:
            raise ValueError('expected B x (T+1) x A outputs and B x T rewards')
        actions = q_all.detach()[:, 1:, :].argmax(dim=-1, keepdim=True)
        next_q = target_all[:, 1:, :].gather(-1, actions).squeeze(-1)
        continuation = 1 if dones is None else 1 - dones.to(rewards.dtype)
        return rewards + gamma * continuation * next_q


class DynamicGate(nn.Module):
    def __init__(self, hidden_dim, n_heads=6, floor=1e-4):
        super().__init__()
        if n_heads < 1 or not 0 <= floor < 1 / n_heads:
            raise ValueError('invalid simplex floor')
        self.layer = nn.Linear(hidden_dim, n_heads)
        self.floor = floor

    def forward(self, hidden):
        p = self.layer(hidden.detach()).softmax(dim=-1)
        return self.floor + (1 - p.shape[-1] * self.floor) * p


def activation_alignment_targets(td_loss, aux_losses, hidden, floor=1e-4):
    """Detached per-position cosine targets, with a uniform fallback at zero."""
    if not aux_losses or not 0 <= floor < 1 / len(aux_losses):
        raise ValueError('invalid auxiliary losses or floor')
    td_grad = torch.autograd.grad(td_loss.sum(), hidden, retain_graph=True)[0]
    scores = []
    for loss in aux_losses:
        grad = torch.autograd.grad(loss.sum(), hidden, retain_graph=True)[0]
        scores.append(F.cosine_similarity(td_grad, grad, dim=-1, eps=1e-8).clamp_min(0))
    s = torch.stack(scores, dim=-1).detach()
    den = s.sum(dim=-1, keepdim=True)
    p = torch.where(den > 0, s / den.clamp_min(1e-12), torch.full_like(s, 1 / s.shape[-1]))
    return floor + (1 - s.shape[-1] * floor) * p


def jensen_shannon(p, q):
    """Jensen–Shannon divergence in nats."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.shape != q.shape or np.any(p < 0) or np.any(q < 0) or p.sum() <= 0 or q.sum() <= 0:
        raise ValueError('invalid distributions')
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    def kl(a):
        mask = a > 0
        return np.sum(a[mask] * np.log(a[mask] / m[mask]))
    return float((kl(p) + kl(q)) / 2)


class FixedSupportTracker:
    """Track deterministic automaton consistency; empty support is absorbing."""
    def __init__(self, family):
        self.family = family
        self.support = [(typ, initial_state(family)) for typ in FAMILIES[family]]
        self.turn = 0
        self.t_empty = None

    def observe(self, action, partner_action):
        if action not in range(4) or partner_action not in range(4):
            raise ValueError('invalid action')
        self.turn += 1
        self.support = [(typ, transition(self.family, typ, state, action))
                        for typ, state in self.support
                        if output(self.family, typ, state) == partner_action]
        if not self.support and self.t_empty is None:
            self.t_empty = self.turn
        return self.t_empty

# The runner keeps privileged planning and public policy learning on separate paths.
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from mamrl.envs.ordinal_games import VectorizedOrdinalGameEnv
from mamrl.eval.automaton_dp import AutomatonBayesDP
from mamrl.eval.audit_v3 import hierarchical_paired_bootstrap

HEADS = ('pred_opp_action', 'pred_self_reward', 'pred_2step_return',
         'pred_partner_shift', 'distractor_bern', 'distractor_shuf_y')
SINGLE = ('trust_ladder', 'stag_escalation')
ARMS_A = ('drqn_vanilla', 'drqn_aux_yr', 'drqn_aux_yr_masked', 'drqn_prior_only')
ARMS_B = ('vanilla', 'aux_yr', 'uniform', 'global_gate', 'dyn_gate', 'masked', 'prior_only')


def feedback_variant(arm):
    return 'prior_only' if 'prior_only' in arm else ('masked' if 'masked' in arm else 'full')


class OrdinalAuxDRQN(nn.Module):
    """Public GRU and action-conditioned heads; no family or task-spec input."""
    def __init__(self, obs_dim=12, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.q_head = nn.Linear(hidden_dim, 4)
        for name, dim in zip(HEADS, (4, 1, 1, 1, 1, 4)):
            setattr(self, name, nn.Linear(hidden_dim + 4, dim))
        self.gate = DynamicGate(hidden_dim, 6)
        self.register_buffer('global_weights', torch.full((6,), 1 / 6))

    def forward(self, x):
        h, _ = self.gru(x)
        return self.q_head(h), h

    def step(self, x, hidden=None):
        h, hidden = self.gru(x.unsqueeze(1), hidden)
        return self.q_head(h[:, 0]), hidden, h[:, 0]

    def auxiliary_losses(self, hidden, actions, ys, rewards):
        """All labels come from this batch's public trajectory; final 2-step masked."""
        z = torch.cat((hidden[:, :-1], F.one_hot(actions, 4).float()), -1)
        preds = [getattr(self, name)(z) for name in HEADS]
        ce = lambda p, y: F.cross_entropy(p.transpose(1, 2), y, reduction='none')
        next_r = F.pad(rewards[:, 1:], (0, 1))
        next_y = F.pad(ys[:, 1:], (0, 1))
        valid_next = torch.ones_like(rewards); valid_next[:, -1] = 0
        shuffled = ys[torch.randperm(len(ys), device=ys.device)]
        return [ce(preds[0], ys), (preds[1].squeeze(-1) - rewards / 3).square(),
                (preds[2].squeeze(-1) - (rewards + next_r) / 6).square() * valid_next,
                F.binary_cross_entropy_with_logits(preds[3].squeeze(-1),
                    (next_y != ys).float(), reduction='none') * valid_next,
                F.binary_cross_entropy_with_logits(preds[4].squeeze(-1),
                    torch.empty_like(rewards).bernoulli_(.5), reduction='none'),
                ce(preds[5], shuffled)]


class OnlinePartner:
    """Public-reward tabular Q(q,y) or arm-independent UCB; simultaneous actions."""
    def __init__(self, family, n, kind, seed, alpha=.3, epsilon=.1, gamma=.5):
        self.n, self.kind, self.alpha = n, kind, alpha
        self.epsilon, self.gamma = epsilon, gamma
        self.k = 2 if family == 'trust_ladder' else 4
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((n, 4, self.k))
        self.counts = np.zeros((n, self.k), dtype=int)
        self.means = np.zeros((n, self.k))

    def act(self, prev_x):
        if self.kind == 'q':
            q = self.q[np.arange(self.n), prev_x]
            best = (q + self.rng.uniform(0, 1e-8, q.shape)).argmax(-1)
            return np.where(self.rng.random(self.n) < self.epsilon,
                            self.rng.integers(self.k, size=self.n), best)
        bonus = np.sqrt(2 * np.log(self.counts.sum(-1)[:, None] + 1) /
                        np.maximum(self.counts, 1))
        return np.where(self.counts == 0, np.inf, self.means + bonus).argmax(-1)

    def update(self, prev_x, y, partner_reward, next_x):
        ids = np.arange(self.n)
        if self.kind == 'q':
            old = self.q[ids, prev_x, y]
            target = partner_reward + self.gamma * self.q[ids, next_x].max(-1)
            self.q[ids, prev_x, y] += self.alpha * (target - old)
        else:
            self.counts[ids, y] += 1
            self.means[ids, y] += (partner_reward - self.means[ids, y]) / self.counts[ids, y]

    def snapshot(self):
        return deepcopy((self.q, self.counts, self.means, self.rng.bit_generator.state))

    def restore(self, snapshot):
        self.q, self.counts, self.means, state = deepcopy(snapshot)
        self.rng.bit_generator.state = state


def _solver(family, horizon, reset_at=None):
    # Instance-method lru_caches retain self: explicit clearing is essential in workers.
    return AutomatonBayesDP(family, horizon, reset_at)


def _clear_dp():
    for name in ('value', 'greedy_value', 'blind'):
        getattr(AutomatonBayesDP, name).cache_clear()


def gate0(family, horizon):
    d = _solver(family, horizon)
    q = d.q_values()
    immediate = d.q_values(rem=1)
    greedy = [i for i, v in enumerate(immediate) if v == max(immediate)]
    blind = d.blind(d.initial, horizon)
    gains = d.type_gains()
    report = dict(family=family, horizon=horizon, bayes_optimal=float(max(q)),
                  blind=float(blind), voi=float(max(q) - blind),
                  must_change_opening=max(q[i] for i in greedy) < max(q),
                  positive_voi_type_fraction=gains['count'] / gains['total'],
                  positive_voi_task_fraction=float(max(q) > blind),
                  must_change_task_fraction=float(max(q[i] for i in greedy) < max(q)))
    _clear_dp()
    return report


def _collect(model, family, cfg, rng, epsilon, variant):
    n, horizon = cfg['batch_episodes'], cfg['horizon']
    env = VectorizedOrdinalGameEnv(family, n, horizon, int(rng.integers(2**31)))
    obs = env.reset(); hidden = None
    encoder = PublicEncoder(horizon, variant, cfg['mask_k'])
    xs, acts, ys, rs = [], [], [], []
    with torch.no_grad():
        for _ in range(horizon):
            x = encoder(obs); xs.append(x)
            q, hidden, _ = model.step(torch.from_numpy(x), hidden)
            a = np.where(rng.random(n) < epsilon, rng.integers(4, size=n), q.argmax(-1).numpy())
            obs, r, _, y = env.step(a)
            acts.append(a); ys.append(y); rs.append(r)
        xs.append(encoder(obs))
    return (np.stack(xs, 1), np.stack(acts, 1), np.stack(ys, 1), np.stack(rs, 1).astype('float32'))


def _flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(params, grads)])


def train_agent(cfg, arm, families, seed):
    """Balanced full-episode replay. The learner receives encoded public arrays only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = OrdinalAuxDRQN(); target = deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    replay = {f: [] for f in families}
    curve, conflicts = [], []
    variant = feedback_variant(arm)
    for it in range(cfg['n_iters']):
        epsilon = max(cfg['eps_end'], cfg['eps_start'] * (1 - it / max(1, cfg['n_iters'] - 1)))
        # Equal episodes per family on every collection iteration and update.
        for f in families:
            replay[f].append(_collect(model, f, cfg, rng, epsilon, variant))
            replay[f] = replay[f][-cfg['replay_batches']:]
        for _ in range(cfg['grad_steps_per_iter']):
            batches = []
            for f in families:
                pool = [np.concatenate([b[k] for b in replay[f]]) for k in range(4)]
                idx = rng.integers(len(pool[0]), size=cfg['minibatch_episodes'])
                batches.append([p[idx] for p in pool])
            tx, a, y, r = [torch.from_numpy(np.concatenate([b[k] for b in batches])) for k in range(4)]
            q, h = model(tx)
            dones = torch.zeros_like(r); dones[:, -1] = 1
            targets = recurrent_double_dqn_targets(q, target, tx, r, cfg['gamma'], dones)
            td = F.smooth_l1_loss(q[:, :-1].gather(-1, a[..., None]).squeeze(-1), targets, reduction='none')
            aux = model.auxiliary_losses(h, a, y, r)
            visible = torch.ones_like(r)
            if variant == 'masked':
                # Label from action t becomes public in observation turn t+1.
                visible[:, :cfg['mask_k']] = 0
            elif variant == 'prior_only':
                visible.zero_()
            aux = [loss * visible for loss in aux]
            gate_loss = torch.tensor(0.)
            if arm in ('drqn_aux_yr', 'drqn_aux_yr_masked', 'aux_yr', 'masked'):
                weights = torch.tensor([.5, .5, 0., 0., 0., 0.])
            elif arm == 'uniform':
                weights = torch.full((6,), 1 / 6)
            elif arm == 'global_gate':
                params = tuple(model.gru.parameters())
                tg = _flat_grad(td.mean(), params)
                scores = torch.stack([F.cosine_similarity(tg, _flat_grad(l.mean(), params), dim=0).clamp_min(0) for l in aux]).detach()
                p = scores / scores.sum() if scores.sum() > 0 else torch.full_like(scores, 1 / 6)
                weights = 1e-4 + (1 - 6e-4) * p
                model.global_weights.copy_(weights)
            elif arm == 'dyn_gate':
                align = activation_alignment_targets(td, aux, h)[:, :-1]
                gate = model.gate(h[:, :-1])
                gate_loss = F.mse_loss(gate, align)
                weights = gate.detach()
            else:
                weights = torch.zeros(6)
            combined = td + cfg['aux_weight'] * (torch.stack(aux, -1) * weights).sum(-1)
            if arm == 'uniform' and len(families) > 1:
                params = tuple(model.gru.parameters())
                grads = [_flat_grad(part.mean(), params) for part in combined.chunk(len(families))]
                cos = [float(F.cosine_similarity(grads[i], grads[j], dim=0))
                       for i in range(len(grads)) for j in range(i)]
                conflicts.append(float(np.mean(np.asarray(cos) < 0)))
            loss = combined.mean() + cfg['gate_loss_weight'] * gate_loss
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm']); opt.step()
            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()):
                    tp.lerp_(p, cfg['polyak_tau'])
            curve.append(dict(iteration=it + 1, td_loss=float(td.mean().detach()),
                              gate_loss=float(gate_loss.detach()), loss=float(loss.detach())))
    return model.eval(), curve, dict(
        cross_family_grad_conflict_rate=float(np.mean(conflicts)) if conflicts else None,
        train_episodes_per_family=cfg['n_iters'] * cfg['batch_episodes'],
        offline_train_transitions=cfg['n_iters'] * cfg['batch_episodes'] * len(families) * cfg['horizon'])


def _json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n'); tmp.replace(path)


def _csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fit(job):
    cfg, track, family, arm, seed, commit = job
    torch.set_num_threads(1)
    path = Path(cfg['output_dir']) / 'fits' / f'{track}_{family}_{arm}_seed{seed}'
    checkpoint, receipt = path / 'checkpoint.pt', path / 'receipt.json'
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if info['checkpoint_sha256'] != _sha(checkpoint):
            raise ValueError(f'checkpoint hash mismatch: {checkpoint}')
        return
    model, curve, metrics = train_agent(cfg, arm, tuple(FAMILIES) if family == 'mixed' else (family,), seed)
    path.mkdir(parents=True, exist_ok=True)
    tmp = checkpoint.with_suffix('.pt.tmp')
    torch.save({'state_dict': model.state_dict(), 'arm': arm, 'seed': seed, 'config': cfg,
                'git_commit': commit}, tmp); tmp.replace(checkpoint)
    _csv(path / 'train_curve.csv', curve)
    _json(receipt, dict(seed=seed, config=cfg, git_commit=commit,
                        checkpoint_sha256=_sha(checkpoint), **metrics))


def load_checkpoint(cfg, track, family, arm, seed, transfer=False):
    root = (cfg.get('transfer_dir') or cfg['output_dir']) if transfer else cfg['output_dir']
    path = Path(root) / 'fits' / f'{track}_{family}_{arm}_seed{seed}' / 'checkpoint.pt'
    receipt = json.loads((path.parent / 'receipt.json').read_text())
    if receipt['checkpoint_sha256'] != _sha(path):
        raise ValueError(f'checkpoint hash mismatch: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['arm'] != arm or payload['seed'] != seed:
        raise ValueError('checkpoint identity mismatch')
    model = OrdinalAuxDRQN(); model.load_state_dict(payload['state_dict'])
    return model.eval(), path


def evaluate(cfg, family, arm, seed, horizon, mode='continuous', model=None, partner=None):
    """Common random numbers pair episodes. Privileged DP is a separate diagnostic."""
    n = cfg['n_eval_episodes']
    rng = np.random.default_rng(cfg['eval_seed_base'] + seed)
    env = VectorizedOrdinalGameEnv(family, n, horizon, cfg['eval_seed_base'] + seed)
    obs = env.reset(); snap = env.snapshot_partner_state()
    online = OnlinePartner(family, n, partner['kind'], cfg['eval_seed_base'] + seed + 77,
                           partner.get('alpha', .3), cfg['partner_epsilon'], cfg['partner_gamma']) if partner else None
    osnap = online.snapshot() if online else None
    is_dp = arm in ('bayes_optimal', 'fixed_dp_fallback')
    d = _solver(family, horizon, cfg['mask_k'] if mode == 'restored' else None) if is_dp else None
    beliefs = [d.initial for _ in range(n)] if d else None
    empty = np.full(n, horizon + 1, dtype=int)
    encoder = PublicEncoder(cfg['horizon'], feedback_variant(arm), cfg['mask_k'])
    counts = np.zeros((n, 4), int); means = np.zeros((n, 4)); ids = np.arange(n)
    hidden = None; r_all, o_all, actions, gates = [], [], [], []
    with torch.no_grad():
        for t in range(horizon):
            restored = mode == 'restored' and t == cfg['mask_k']
            if restored:
                env.restore_partner_state(snap)
                if online: online.restore(osnap)
                if d:
                    beliefs = [d.reset(b, t) if b else b for b in beliefs]
            if model is not None:
                if mode == 'eval_reset_mem': hidden = None
                x = torch.from_numpy(encoder(obs, restored))
                q, hidden, h = model.step(x, hidden); a = q.argmax(-1).numpy()
                if arm == 'dyn_gate': w = model.gate(h).numpy()
                elif arm == 'global_gate': w = np.broadcast_to(model.global_weights.numpy(), (n, 6))
                elif arm in ('uniform',): w = np.full((n, 6), 1 / 6)
                elif 'aux_yr' in arm or arm in ('aux_yr', 'masked'): w = np.tile([.5, .5, 0, 0, 0, 0], (n, 1))
                else: w = np.zeros((n, 6))
                gates.append(w.copy())
            elif d:
                a = np.empty(n, int)
                for i, belief in enumerate(beliefs):
                    if belief:
                        vals = d.q_values(belief, horizon - t); a[i] = vals.index(max(vals))
                    else:
                        # Misspecified DP has no posterior after collapse. Use a public
                        # arm learner with epsilon smoothing; never reinitialize support.
                        a[i] = rng.integers(4) if rng.random() < cfg['fallback_epsilon'] else means[i].argmax()
            elif arm == 'random': a = rng.integers(4, size=n)
            else:
                score = means.copy()
                if arm == 'arm_ucb':
                    score += np.sqrt(2 * np.log(t + 1) / np.maximum(counts, 1))
                a = np.where(counts == 0, np.inf, score).argmax(-1)
            prev_x = env.prev_x.copy()
            y_online = online.act(prev_x) if online else None
            obs, r, ro, y = env.step(a, y_online)
            if online: online.update(prev_x, y, ro, a)
            counts[ids, a] += 1; means[ids, a] += (r - means[ids, a]) / counts[ids, a]
            if d:
                for i, belief in enumerate(beliefs):
                    if belief:
                        beliefs[i] = tuple(d.step(belief, int(a[i])).get(int(y[i]), ()))
                        if not beliefs[i] and empty[i] == horizon + 1: empty[i] = t + 1
            r_all.append(r); o_all.append(ro); actions.append(a)
    r = np.stack(r_all, 1); a = np.stack(actions, 1)
    repeats = a[:, 1:] == a[:, :-1]
    # Each repetition window includes only transitions with both actions in it.
    late = repeats[:, 24:min(48, horizon) - 1]
    metrics = dict(opp_return=float(np.stack(o_all, 1).sum(1).mean()),
                   early_auc_1_8=float(r[:, :8].mean()),
                   rep_early_1_8=float(repeats[:, :7].mean()),
                   rep_late_25_48=float(late.mean()) if late.size else None)
    gate = np.stack(gates).mean((0, 1)) if gates else np.zeros(6)
    _clear_dp()
    return dict(totals=r.sum(1), metrics=metrics, gates=gate, t_empty=empty)


def _t_interval(seed_means):
    """Student-t 95% CI, integrated numerically to avoid a SciPy dependency."""
    import math
    n = len(seed_means)
    if n < 2: return None, None
    df = n - 1
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    def area(x):
        z = np.linspace(0, x, 1001)
        f = norm * (1 + z*z/df) ** (-(df+1)/2)
        return x / 3000 * (f[0] + f[-1] + 4*f[1:-1:2].sum() + 2*f[2:-1:2].sum())
    lo, hi = 0., 1.
    while area(hi) < .475: hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if area(mid) < .475: lo = mid
        else: hi = mid
    mean = float(np.mean(seed_means)); half = hi * np.std(seed_means, ddof=1) / np.sqrt(n)
    return float(mean - half), float(mean + half)


def _stats(values):
    means = values.mean(1)
    low, high = _t_interval(means)
    return dict(mean_return=float(values.mean()), total_return=float(values.mean()),
                seed_std=float(means.std(ddof=1)) if len(means) > 1 else None,
                median=float(np.median(values)), iqr=float(np.percentile(values, 75) - np.percentile(values, 25)),
                t_ci_low=low, t_ci_high=high, n_seeds=len(values), n_episodes_per_seed=values.shape[1])


def _contrast(cfg, first, second, identity):
    result = hierarchical_paired_bootstrap(first, second, practical_threshold=cfg['delta_return'],
                                          n_boot=cfg['n_bootstrap'], seed=cfg['bootstrap_seed'])
    means = (first - second).mean(1)
    lo, hi = _t_interval(means)
    if len(means) < 2: result['verdict'] = 'DEV_ONLY_SINGLE_SEED'
    return dict(**identity, **result, t_ci_low=lo, t_ci_high=hi,
                seeds_positive=int((means > 1e-9).sum()), seeds_negative=int((means < -1e-9).sum()),
                seeds_tied=int((abs(means) <= 1e-9).sum()))


def _evaluate_group(cfg, track, family, arms, horizon, mode, partner=None):
    arrays, rows, gates = {}, [], []
    for arm in arms:
        bundles = []
        for seed in cfg['seeds']:
            model = load_checkpoint(cfg, track, 'mixed' if track == '6b' else family, arm, seed, transfer=partner is not None)[0] if arm in (ARMS_B if track == '6b' else ARMS_A) else None
            bundles.append(evaluate(cfg, family, arm, seed, horizon, mode, model, partner))
        values = np.stack([b['totals'] for b in bundles]); arrays[arm] = values
        row = dict(family=family, method=arm, horizon=horizon, deployment=mode, **_stats(values))
        row.update({k: float(np.mean([b['metrics'][k] for b in bundles]))
                    if bundles[0]['metrics'][k] is not None else None for k in bundles[0]['metrics']})
        row['role'] = 'privileged_diagnostic' if arm == 'bayes_optimal' else ('misspecified_diagnostic' if arm == 'fixed_dp_fallback' else 'unprivileged')
        if partner:
            row.update(partner=partner['label'], online_eval_turns=len(cfg['seeds']) * cfg['n_eval_episodes'] * horizon)
        interval = hierarchical_paired_bootstrap(values, np.zeros_like(values),
            practical_threshold=cfg['delta_return'], n_boot=cfg['n_bootstrap'], seed=cfg['bootstrap_seed'])
        row.update(ci_low=interval['ci_low'], ci_high=interval['ci_high'])
        rows.append(row)
        gates.append(dict(family=family, method=arm, horizon=horizon, deployment=mode,
                          weights=np.stack([b['gates'] for b in bundles])))
    # rho = return / Bayes-optimal return under the same family/horizon/deployment.
    # For online partners the fixed-automaton value is no longer a valid ceiling.
    if partner is None:
        d = _solver(family, horizon, cfg['mask_k'] if mode == 'restored' else None)
        ceiling = float(d.value(d.initial, horizon)); _clear_dp()
        for row in rows:
            row['bayes_norm_rho'] = row['mean_return'] / ceiling if abs(ceiling) > 1e-12 else None
            row['bayes_ceiling'] = ceiling
    base = 'arm_ucb' if 'arm_ucb' in arrays else ('vanilla' if 'vanilla' in arrays else 'drqn_vanilla')
    for row in rows:
        dif = arrays[row['method']] - arrays[base]
        row.update(win_rate_vs_arm_ucb=float((dif > 1e-9).mean()) if base == 'arm_ucb' else None,
                   tie_rate_vs_arm_ucb=float((abs(dif) <= 1e-9).mean()) if base == 'arm_ucb' else None)
    pairs = [(a, base) for a in arms if a != base]
    if track == '6a':
        pairs += [('drqn_aux_yr', b) for b in ('drqn_vanilla', 'drqn_aux_yr_masked', 'drqn_prior_only')]
    if track == '6b':
        pairs += [('dyn_gate', b) for b in ('uniform', 'global_gate', 'aux_yr', 'masked', 'prior_only')]
    contrasts = [_contrast(cfg, arrays[a], arrays[b], dict(family=family, horizon=horizon, deployment=mode,
                  contrast=a + '_minus_' + b, **({'partner': partner['label']} if partner else {}))) for a, b in dict.fromkeys(pairs) if a in arrays and b in arrays]
    return rows, contrasts, gates, arrays


def _run_6a(cfg):
    rows, contrasts = [], []
    for f in SINGLE:
        deployments = {}
        for mode in ('continuous', 'restored', 'eval_reset_mem'):
            arms = ARMS_A + ('arm_ucb', 'greedy', 'random', 'bayes_optimal') if mode != 'eval_reset_mem' else ARMS_A
            rr, cc, _, arrays = _evaluate_group(cfg, '6a', f, arms, cfg['horizon'], mode)
            rows += rr; contrasts += cc; deployments[mode] = arrays
        for arm in ARMS_A:
            for mode in ('restored', 'eval_reset_mem'):
                contrasts.append(_contrast(cfg, deployments['continuous'][arm], deployments[mode][arm],
                    dict(family=f, horizon=cfg['horizon'], deployment='continuous_vs_' + mode, contrast=arm)))
    return {'exp6a_methods.csv': rows, 'exp6a_contrasts.csv': contrasts}


def _run_6b(cfg):
    rows, contrasts, all_gates = [], [], []
    for horizon in cfg['eval_horizons']:
        for f in FAMILIES:
            rr, cc, gg, _ = _evaluate_group(cfg, '6b', f, ARMS_B + ('arm_ucb', 'greedy', 'random', 'bayes_optimal'), horizon, 'continuous')
            rows += rr; contrasts += cc; all_gates += gg[:len(ARMS_B)]
    gate_rows = []
    for horizon in cfg['eval_horizons']:
        for arm in ARMS_B:
            group = [g for g in all_gates if g['horizon'] == horizon and g['method'] == arm]
            # JS is calculated within each training seed, then averaged.
            js = []
            for si in range(len(cfg['seeds'])):
                if group[0]['weights'][si].sum() > 0:
                    js += [jensen_shannon(group[i]['weights'][si], group[j]['weights'][si])
                           for i in range(3) for j in range(i)]
            for g in group:
                w = g['weights'].mean(0)
                receipt = [json.loads((Path(cfg['output_dir']) / 'fits' /
                    f'6b_mixed_{arm}_seed{s}' / 'receipt.json').read_text()) for s in cfg['seeds']]
                conflict = [r['cross_family_grad_conflict_rate'] for r in receipt if r['cross_family_grad_conflict_rate'] is not None]
                gate_rows.append(dict(family=g['family'], method=arm, horizon=horizon,
                    **{name: float(v) for name, v in zip(HEADS, w)},
                    distractor_weight=float(w[-2:].sum()), gate_js_mean=float(np.mean(js)) if js else None,
                    cross_family_grad_conflict_rate=float(np.mean(conflict)) if conflict else None))
    return {'exp6b_u1_methods.csv': rows, 'exp6b_u1_contrasts.csv': contrasts, 'exp6b_u1_gates.csv': gate_rows}


def _run_6c(cfg):
    transfer, gate_rows = [], []
    for f in SINGLE:
        for partner in [dict(kind='q', alpha=a, label=f'q_alpha{a}') for a in cfg['partner_alphas']] + [dict(kind='ucb', label='arm_ucb')]:
            for mode in ('continuous', 'restored'):
                rr, cc, _, _ = _evaluate_group(cfg, '6a', f,
                    ('drqn_vanilla', 'drqn_aux_yr', 'drqn_prior_only', 'fixed_dp_fallback', 'arm_ucb'),
                    cfg['horizon'], mode, partner)
                # Keep compact paired transfer contrasts alongside method rows.
                transfer += [dict(row_type='method', **r) for r in rr]
                transfer += [dict(row_type='contrast', **c) for c in cc
                             if 'masked' not in c['contrast']]
                for seed in cfg['seeds']:
                    b = evaluate(cfg, f, 'fixed_dp_fallback', seed, cfg['horizon'], mode, partner=partner)
                    times = b['t_empty']; collapsed = times <= cfg['horizon']
                    gate_rows.append(dict(family=f, partner=partner['label'], deployment=mode, seed=seed,
                        p_t_empty_le_16=float((times <= 16).mean()),
                        mean_t_empty=float(times.mean()), censor_at=cfg['horizon'] + 1,
                        mean_t_empty_observed=float(times[collapsed].mean()) if collapsed.any() else None,
                        collapse_rate=float(collapsed.mean()), n_episodes=len(times)))
    return {'exp6c_u2_transfer.csv': transfer, 'exp6c_u2_gate0b.csv': gate_rows}


def run_study(config, track='all', resume=False):
    """Run requested tracks; 6c only loads 6a checkpoints and never trains."""
    cfg = json.loads(Path('configs/exp6_ordinal.json').read_text())
    cfg.update(config)
    if track not in ('all', '6a', '6b', '6c'): raise ValueError('invalid track')
    for key in ('workers', 'n_iters', 'batch_episodes', 'minibatch_episodes', 'horizon',
                'n_eval_episodes', 'n_bootstrap', 'grad_steps_per_iter', 'replay_batches'):
        if cfg[key] < 1: raise ValueError(f'{key} must be positive')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']): raise ValueError('unique seeds required')
    if cfg['horizon'] <= cfg['mask_k']: raise ValueError('horizon must exceed mask_k')
    if set(cfg['seeds']) & {cfg['eval_seed_base'] + s for s in cfg['seeds']}: raise ValueError('train/eval seed overlap')
    out = Path(cfg['output_dir'])
    roots = [out] + ([Path(cfg['results_dir'])] if cfg.get('results_dir') else [])
    if len(roots) == 2 and roots[0].resolve() == roots[1].resolve(): roots = [out]
    # Check all destinations before any mutation, including compact result mirrors.
    for root in roots:
        if root.exists() and any(root.iterdir()) and not resume:
            raise FileExistsError(f'Refusing nonempty directory {root}; use --resume')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    canonical = {k: v for k, v in cfg.items() if k not in ('workers', 'results_dir', 'output_dir', 'transfer_dir')}
    fingerprint = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    source_sha = _sha(__file__)
    dependencies = {name: _sha(Path(__file__).parent / name)
                    for name in ('envs/ordinal_games.py', 'eval/automaton_dp.py', 'eval/audit_v3.py')}
    for root in roots:
        manifest = root / 'manifest.json'
        if root.exists() and any(root.iterdir()) and not manifest.exists():
            raise ValueError(f'nonempty directory without manifest: {root}')
        if manifest.exists():
            old = json.loads(manifest.read_text())
            if (old['config_sha256'] != fingerprint or old['git_commit'] != commit
                    or old.get('source_sha256') != source_sha
                    or old.get('dependency_sha256') != dependencies):
                raise ValueError('resume requires the same scientific config, source and git commit')
    # Check all transfer prerequisites before writing anything on a 6c-only run.
    if track == '6c':
        for f in SINGLE:
            for arm in ('drqn_vanilla', 'drqn_aux_yr', 'drqn_prior_only'):
                for seed in cfg['seeds']: load_checkpoint(cfg, '6a', f, arm, seed, transfer=True)
    families = tuple(FAMILIES) if track in ('all', '6b') else SINGLE
    # Exact verification precedes any fit, including tiny smoke fits.
    verified = [gate0(f, cfg['horizon']) for f in families] if track != '6c' else []
    manifest = dict(config=cfg, config_sha256=fingerprint, git_commit=commit,
        source_sha256=source_sha, dependency_sha256=dependencies, seeds=cfg['seeds'],
        timestamp_utc=datetime.now(timezone.utc).isoformat(), gate0=verified,
        torch=torch.__version__, numpy=np.__version__,
        definitions=dict(bayes_norm_rho='mean return / fixed-automaton Bayes optimal value (same deployment)',
            mean_t_empty='restricted mean: no collapse encoded as horizon+1; observed mean also reported',
            early_auc_1_8='mean reward per turn over turns 1..8',
            restored='initial partner state restored before turn 9; focal memory and public history retained',
            single_seed='development only; no inferential verdict or seed-t interval'))
    # Preserve previously completed track outputs in summary and Gate-0 evidence.
    previous = json.loads((out / 'summary.json').read_text()) if (out / 'summary.json').exists() else {}
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        manifest['gate0'] = verified or old['gate0']
    for root in roots: _json(root / 'manifest.json', manifest)
    torch.set_num_threads(1)
    jobs = []
    if track in ('all', '6a'):
        jobs += [(cfg, '6a', f, a, s, commit) for f in SINGLE for a in ARMS_A for s in cfg['seeds']]
    if track in ('all', '6b'):
        jobs += [(cfg, '6b', 'mixed', a, s, commit) for a in ARMS_B for s in cfg['seeds']]
    if cfg['workers'] > 1 and jobs:
        # spawn avoids inheriting exact-DP caches and Torch thread pools.
        import multiprocessing
        with ProcessPoolExecutor(max_workers=cfg['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(_fit, jobs))
    else:
        for job in jobs: _fit(job)
    if track in ('all', '6c'):
        manifest['transfer_checkpoints'] = {}
        for f in SINGLE:
            for arm in ('drqn_vanilla', 'drqn_aux_yr', 'drqn_prior_only'):
                for seed in cfg['seeds']:
                    _, path = load_checkpoint(cfg, '6a', f, arm, seed, transfer=True)
                    manifest['transfer_checkpoints'][f'{f}_{arm}_{seed}'] = dict(path=str(path), sha256=_sha(path))
        for root in roots: _json(root / 'manifest.json', manifest)
    tables = {}
    for name, fn in (('6a', _run_6a), ('6b', _run_6b), ('6c', _run_6c)):
        if track in ('all', name):
            print(f'[Exp6] Evaluating {name}', flush=True)
            tables.update(fn(cfg))
    for root in roots:
        for name, rows in tables.items(): _csv(root / 'tables' / name, rows)
    previous.update(config=cfg, git_commit=commit, seeds=cfg['seeds'],
                    tables={**previous.get('tables', {}), **tables})
    for root in roots: _json(root / 'summary.json', previous)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/exp6_ordinal.json')
    parser.add_argument('--track', choices=('all', '6a', '6b', '6c'), default='all')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.workers is not None: cfg['workers'] = args.workers
    run_study(cfg, args.track, args.resume)


if __name__ == '__main__': main()
