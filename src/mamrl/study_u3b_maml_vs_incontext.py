"""U3-B: CPU exact MAML / FOMAML and cost-inclusive live few-shot evaluation.

Replay is partitioned by task; task identifiers never enter the neural loss.
Targets are stop-gradient Double-DQN targets on aligned recurrent histories.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from mamrl.agents.baselines_v3 import ArmUCBPolicyV3
from mamrl.envs.semantic_games import VectorizedSemanticGameEnv, build_semantic_bank
from mamrl.study_exp2b import SymUCBPolicy, encode_sym_obs_batch
from mamrl.study_exp4b_compact import encode_public_obs
from mamrl.study_p3_u4_r3 import NoiseMatchedEnv, reward_only_gate, student_t_ci
from mamrl.study_reliability_sweep import _atomic_write_json, _write_csv, _git_commit
from mamrl.eval.exact_dp import run_gate0_audit
from mamrl.study_diagnostics_v3 import _exact_sym_suite_gate0

TRAINED = ('incontext_frozen', 'fomaml_drqn', 'maml2_drqn')
NEURAL = ('incontext_frozen', 'online_ft', 'fomaml_drqn', 'maml2_drqn')
TRACKS = ('r3_noise_shift', 'semantic_fewshot')
PAIRS = (('maml2_drqn', 'fomaml_drqn'), ('maml2_drqn', 'online_ft'),
         ('maml2_drqn', 'incontext_frozen'), ('online_ft', 'incontext_frozen'),
         ('fomaml_drqn', 'incontext_frozen'))


class PublicDRQN(nn.Module):
    def __init__(self, obs_dim=15, hidden_dim=64, n_actions=8):
        super().__init__()
        self.n_actions, self.hidden_dim = n_actions, hidden_dim
        self.gru = nn.GRU(obs_dim, hidden_dim, batch_first=True)
        self.q_head = nn.Linear(hidden_dim, n_actions)
        self.pred_y = nn.Linear(hidden_dim + n_actions, 4)
        self.pred_r = nn.Linear(hidden_dim + n_actions, 1)

    def forward(self, x, a=None):
        h, _ = self.gru(x)
        q = self.q_head(h)
        if a is None:
            return q
        ha = torch.cat((h[:, :a.shape[1]], F.one_hot(a, self.n_actions).to(h.dtype)), -1)
        return q, self.pred_y(ha), self.pred_r(ha).squeeze(-1)


def ddqn_targets(model, target_net, batch, params=None, gamma=1.):
    """x includes the terminal observation, so every next Q has full history."""
    with torch.no_grad():
        online = model(batch['x']) if params is None else functional_call(model, params, (batch['x'],))
        tq = target_net(batch['x'])
        nxt = tq[:, 1:].gather(-1, online[:, 1:].argmax(-1, keepdim=True)).squeeze(-1)
        live = torch.ones_like(batch['r']); live[:, -1] = 0
        return batch['r'] + gamma * live * nxt


def public_loss(model, params, batch, targets, lambda_y=1.5, lambda_r=1., reward_scale=2.):
    q, y, r = functional_call(model, params, (batch['x'], batch['a']))
    chosen = q[:, :-1].gather(-1, batch['a'].unsqueeze(-1)).squeeze(-1)
    return (F.smooth_l1_loss(chosen, targets) +
            lambda_y * F.cross_entropy(y.flatten(0, 1), batch['y'].flatten()) +
            lambda_r * F.mse_loss(r, batch['r'] / reward_scale))


def adapt_parameters(model, target_net, support, *, inner_steps=2, inner_lr=.01,
                     second_order=False, max_inner_grad_norm=5., gamma=1.,
                     lambda_y=1.5, lambda_r=1., reward_scale=2.):
    if inner_steps < 1 or inner_lr <= 0 or max_inner_grad_norm <= 0:
        raise ValueError('positive inner steps, learning rate and clip norm required')
    fast = OrderedDict(model.named_parameters())
    # Frozen targets across all inner steps; argmax is detached and locally constant.
    targets = ddqn_targets(model, target_net, support, gamma=gamma)
    for _ in range(inner_steps):
        loss = public_loss(model, fast, support, targets, lambda_y, lambda_r, reward_scale)
        grads = torch.autograd.grad(loss, tuple(fast.values()), create_graph=second_order, allow_unused=True)
        grads = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(fast.values(), grads))
        # Smooth clipping: asymptotes to the cap; no nondifferentiable min/clamp.
        sq = sum(g.square().sum() for g in grads)
        coef = (1 + sq / max_inner_grad_norm ** 2).rsqrt()
        fast = OrderedDict((k, p - inner_lr * g * coef) for (k, p), g in zip(fast.items(), grads))
        if not second_order:
            fast = OrderedDict((k, p.detach().requires_grad_()) for k, p in fast.items())
    return fast


def maml_meta_step(model, target_net, task_batches, *, second_order=True,
                   inner_steps=2, inner_lr=.01, max_inner_grad_norm=5., gamma=1.,
                   lambda_y=1.5, lambda_r=1., reward_scale=2., optimizer=None, tau=.05):
    """Return averaged loss and named outer gradients; optionally apply Adam.

    FOMAML explicitly maps dLquery/dfast onto theta. Exact MAML differentiates
    through every clipped SGD step. Query and support targets remain detached.
    """
    if next(model.parameters()).device.type != 'cpu' or not task_batches:
        raise ValueError('CPU and nonempty task batch required')
    params = OrderedDict(model.named_parameters())
    accumulated = {k: torch.zeros_like(p) for k, p in params.items()}
    losses = []
    for support, query in task_batches:
        fast = adapt_parameters(model, target_net, support, inner_steps=inner_steps,
                                inner_lr=inner_lr, second_order=second_order,
                                max_inner_grad_norm=max_inner_grad_norm, gamma=gamma,
                                lambda_y=lambda_y, lambda_r=lambda_r, reward_scale=reward_scale)
        targets = ddqn_targets(model, target_net, query, fast, gamma)
        loss = public_loss(model, fast, query, targets, lambda_y, lambda_r, reward_scale)
        wrt = tuple(params.values()) if second_order else tuple(fast.values())
        grads = torch.autograd.grad(loss, wrt, allow_unused=True)
        for k, p, g in zip(params, params.values(), grads):
            accumulated[k] += (torch.zeros_like(p) if g is None else g.detach()) / len(task_batches)
        losses.append(loss.item())
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        for k, p in params.items():
            p.grad = accumulated[k].clone()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        with torch.no_grad():
            for p, tp in zip(model.parameters(), target_net.parameters()):
                tp.lerp_(p, tau)
    return {'loss': float(np.mean(losses)), 'grads': accumulated}


def split_replay(pool, n_support, n_query, rng):
    n = len(pool['a'])
    if n < n_support + n_query:
        raise ValueError('insufficient disjoint episodes')
    ids = rng.choice(n, n_support + n_query, replace=False)
    a, b = ids[:n_support], ids[n_support:]
    return ({k: v[a] for k, v in pool.items()}, {k: v[b] for k, v in pool.items()}, a, b)


def transition_budget(cfg, track):
    return (cfg['iterations'][track] * cfg['meta_batch_tasks'] *
            (cfg['support_episodes'] + cfg['query_episodes']) * cfg['horizon'])


def _model(track, cfg):
    return PublicDRQN(15 if track == TRACKS[0] else 11, cfg['hidden_dim'], 8 if track == TRACKS[0] else 4)


def _encode(obs, track, horizon, t):
    if track == TRACKS[0]:
        return encode_public_obs(obs, n_actions=8, n_symbols=4, r_scale=2., horizon=horizon, step_t=t)
    return encode_sym_obs_batch(obs, horizon=horizon, step_t=t)


class Reference:
    """Public UCB state persists through support and query; GRU resets per episode."""
    def __init__(self, name, seed):
        self.name, self.elapsed, self.last = name, 0, None
        self.policy = ArmUCBPolicyV3() if name == 'arm_ucb' else SymUCBPolicy()
        self.policy.reset(1, seed)

    def act(self, obs, t):
        if self.name == 'prior_only':
            return np.zeros(1, dtype=np.int64)
        feedback = self.last if t == 0 and self.last is not None else obs
        a = self.policy.act(feedback, self.elapsed)
        self.elapsed += 1
        return a


def collect(model, track, task, episodes, cfg, seed, epsilon=0., reference=None, suite='in_dist'):
    """Task is simulator-only metadata. Returned learner tensors are public only."""
    horizon = cfg['horizon']
    if episodes < 1:
        raise ValueError('collect requires at least one episode')
    if track == TRACKS[0]:
        env = NoiseMatchedEnv('R3', batch_size=episodes, horizon=horizon, seed=seed, noise_values=(float(task),))
        obs = env.reset()
    else:
        env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite=suite, batch_size=episodes, horizon=horizon, seed=seed)
        obs, obs2 = env.reset(np.full(episodes, int(task)))
        partner = SymUCBPolicy(); partner.reset(episodes, seed + 29)
    rng = np.random.default_rng(seed + 13)
    dtype = next(model.parameters()).dtype
    hidden = torch.zeros(1, episodes, model.hidden_dim, dtype=dtype)
    xs, aa, yy, rr, oo = [], [], [], [], []
    with torch.no_grad():
        for t in range(horizon):
            x = torch.as_tensor(_encode(obs, track, horizon, t), dtype=dtype)
            h, hidden = model.gru(x[:, None], hidden)
            q = model.q_head(h[:, 0])
            if reference is None:
                a = np.where(rng.random(episodes) < epsilon, rng.integers(model.n_actions, size=episodes), q.argmax(-1).numpy())
            else:
                if episodes != 1:
                    raise ValueError('persistent reference expects sequential episodes')
                a = reference.act(obs, t)
            if track == TRACKS[0]:
                obs, r, o, y = env.step(a)
            else:
                y = partner.act(obs2, t)
                obs, obs2, r, o = env.step(a, y)
            xs.append(x); aa.append(torch.as_tensor(a)); yy.append(torch.as_tensor(y))
            rr.append(torch.as_tensor(r, dtype=dtype)); oo.append(np.asarray(o))
        xs.append(torch.as_tensor(_encode(obs, track, horizon, horizon), dtype=dtype))
    if reference is not None:
        reference.last = obs
    batch = dict(x=torch.stack(xs, 1), a=torch.stack(aa, 1), y=torch.stack(yy, 1), r=torch.stack(rr, 1))
    return batch, np.stack(oo, 1)


def _options(cfg, track):
    return dict(inner_steps=cfg['inner_steps'], inner_lr=cfg['inner_lr'],
                max_inner_grad_norm=cfg['max_inner_grad_norm'], gamma=cfg['gamma'],
                lambda_y=cfg['lambda_y'], lambda_r=cfg['lambda_r'],
                reward_scale=2. if track == TRACKS[0] else 1.)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp); tmp.replace(path)


def _fit(job):
    cfg, track, method, seed, provenance = job
    torch.set_num_threads(1); torch.manual_seed(seed)
    folder = Path(cfg['output_dir']) / 'fits' / f'{track}_{method}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, receipt_path = folder / 'checkpoint.pt', folder / 'receipt.json'
    contract = _fingerprint(dict(config={k: v for k, v in cfg.items() if k != 'workers'},
                                 track=track, method=method, seed=seed, provenance=provenance))
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['contract_sha256'] != contract or not checkpoint.exists() or
                receipt['checkpoint_sha256'] != _digest(checkpoint) or
                receipt['curve_sha256'] != _digest(folder / 'train_curve.csv')):
            raise ValueError(f'resume integrity mismatch: {folder}')
        return dict(track=track, method=method, resumed=True, **receipt)
    if checkpoint.exists():
        raise ValueError(f'unreceipted checkpoint; use a fresh output_dir: {folder}')
    start = time.perf_counter()
    model = _model(track, cfg); target = deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['outer_lr'])
    rng = np.random.default_rng(seed)
    tasks = cfg['train_noise_values'] if track == TRACKS[0] else list(range(64))
    pools, curves, transitions = {}, [], 0
    options = _options(cfg, track)
    hessian = 0.
    for iteration in range(cfg['iterations'][track]):
        eps = 1. if iteration < cfg['warmup_iters'] else max(cfg['eps_end'], cfg['eps_start'] +
                (cfg['eps_end'] - cfg['eps_start']) * (iteration - cfg['warmup_iters']) /
                max(1, cfg['iterations'][track] - cfg['warmup_iters'] - 1))
        batches, returns = [], []
        # Shared task schedules and RNG seeds across all trained methods.
        chosen = rng.choice(len(tasks), cfg['meta_batch_tasks'])
        for j, index in enumerate(chosen):
            task = tasks[index]
            batch, _ = collect(model, track, task, cfg['support_episodes'] + cfg['query_episodes'], cfg,
                               seed * 100000 + iteration * cfg['meta_batch_tasks'] + j, eps)
            transitions += batch['a'].numel()
            returns.extend(batch['r'].sum(-1).tolist())
            key = int(index)
            pools[key] = {k: torch.cat((pools[key][k], v))[-cfg['replay_capacity']:] if key in pools else v
                          for k, v in batch.items()}
            support, query, _, _ = split_replay(pools[key], cfg['support_episodes'], cfg['query_episodes'], rng)
            batches.append((support, query))
        if iteration >= cfg['warmup_iters']:
            if method == 'incontext_frozen':
                merged = {k: torch.cat([b[k] for pair in batches for b in pair]) for k in batches[0][0]}
                params = OrderedDict(model.named_parameters())
                loss = public_loss(model, params, merged, ddqn_targets(model, target, merged, gamma=cfg['gamma']),
                                   cfg['lambda_y'], cfg['lambda_r'], options['reward_scale'])
                optimizer.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
                with torch.no_grad():
                    for p, tp in zip(model.parameters(), target.parameters()): tp.lerp_(p, cfg['tau'])
                loss_value = loss.item()
            else:
                if method == 'maml2_drqn' and iteration % cfg['diagnostic_every'] == 0:
                    exact = maml_meta_step(model, target, batches, second_order=True, **options)
                    first = maml_meta_step(model, target, batches, second_order=False, **options)
                    a = torch.cat([g.flatten() for g in exact['grads'].values()])
                    b = torch.cat([g.flatten() for g in first['grads'].values()])
                    hessian = float((a-b).norm() / (a.norm() + 1e-8))
                result = maml_meta_step(model, target, batches, second_order=method == 'maml2_drqn',
                                        optimizer=optimizer, tau=cfg['tau'], **options)
                loss_value = result['loss']
        else:
            loss_value = 0.
        curves.append(dict(iteration=iteration, transitions=transitions, loss=loss_value,
                           mean_return=float(np.mean(returns)), median_return=float(np.median(returns)),
                           epsilon=eps, hessian_grad_diff_norm=hessian))
    assert transitions == transition_budget(cfg, track)
    _atomic_torch(checkpoint, dict(state_dict=model.state_dict(), target_state_dict=target.state_dict(),
                                  config=cfg, seed=seed, git_commit=provenance['git_commit']))
    curve_path = folder / 'train_curve.csv'
    curve_tmp = curve_path.with_suffix('.tmp')
    _write_csv(curve_tmp, curves); curve_tmp.replace(curve_path)
    receipt = dict(contract_sha256=contract, checkpoint_sha256=_digest(checkpoint),
                   curve_sha256=_digest(folder / 'train_curve.csv'), offline_train_transitions=transitions,
                   wall_seconds=time.perf_counter()-start, hessian_grad_diff_norm=hessian,
                   seed=seed, git_commit=provenance['git_commit'], config=cfg)
    _atomic_write_json(receipt_path, receipt)
    return dict(track=track, method=method, resumed=False, **receipt)


def evaluate_instance(model, target, track, task, method, k, cfg, seed, suite='in_dist'):
    fresh = deepcopy(model)
    support, support_opp = [], []
    ref = None if method in NEURAL else Reference(method, seed + 71)
    for episode in range(k):
        batch, opp = collect(fresh, track, task, 1, cfg, seed + episode, cfg['eval_adapt_eps'], ref, suite)
        support.append(batch); support_opp.extend(opp.sum(-1).tolist())
    if k and method in ('online_ft', 'fomaml_drqn', 'maml2_drqn'):
        merged = {key: torch.cat([b[key] for b in support]) for key in support[0]}
        options = _options(cfg, track); options['inner_steps'] = cfg['eval_inner_steps']
        fast = adapt_parameters(fresh, target, merged, **options)
        fresh.load_state_dict(fast)
    delta = sum((p-q).square().sum() for p, q in zip(fresh.parameters(), model.parameters())).sqrt().item()
    # Same query environment seeds for every K and method; no K-dependent RNG offset.
    qs, qo, early = [], [], []
    for episode in range(cfg['eval_query_episodes']):
        batch, opp = collect(fresh, track, task, 1, cfg, seed + 50000 + episode, 0., ref, suite)
        qs.extend(batch['r'].sum(-1).tolist()); qo.extend(opp.sum(-1).tolist())
        early.extend(batch['r'][:, :min(4, cfg['horizon'])].mean(-1).tolist())
    ss = [float(b['r'].sum()) for b in support]
    return dict(query_returns=qs, query_mean_return=float(np.mean(qs)), query_median=float(np.median(qs)),
                cumulative_avg_return=float(np.mean(ss+qs)), cumulative_cost_inclusive_return=float(sum(ss+qs)),
                support_mean_return=float(np.mean(ss)) if ss else 0., opp_return=float(np.mean(support_opp+qo)),
                early_adaptation_auc=float(np.mean(early)), param_delta_l2=delta,
                online_eval_transitions=(k+cfg['eval_query_episodes'])*cfg['horizon'])


def _evaluate(job):
    cfg, track, seed = job
    torch.set_num_threads(1)
    path = Path(cfg['output_dir'])/'eval'/f'{track}_seed{seed}.json'
    eval_receipt = path.with_suffix('.receipt.json')
    if eval_receipt.exists():
        saved = json.loads(eval_receipt.read_text())
        if not path.exists() or saved['sha256'] != _digest(path):
            raise ValueError(f'evaluation integrity mismatch: {path}')
        payload = json.loads(path.read_text())
        stable = lambda c: {k: v for k, v in c.items() if k != 'workers'}
        if stable(payload['config']) != stable(cfg) or payload['seed'] != seed:
            raise ValueError(f'evaluation contract mismatch: {path}')
        return payload['rows']
    models, targets, diagnostics = {}, {}, {}
    for method in TRAINED:
        folder = Path(cfg['output_dir']) / 'fits' / f'{track}_{method}_seed{seed}'
        payload = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=False)
        model, target = _model(track, cfg), _model(track, cfg)
        model.load_state_dict(payload['state_dict']); target.load_state_dict(payload['target_state_dict'])
        models[method], targets[method] = model, target
        diagnostics[method] = json.loads((folder/'receipt.json').read_text())['hessian_grad_diff_norm']
    conditions = cfg['eval_noise_values'] if track == TRACKS[0] else ['unseen_perm', 'unseen_family']
    refs = ('prior_only', 'arm_ucb') if track == TRACKS[0] else ('ucb_vs_ucb',)
    rows = []
    for condition_index, condition in enumerate(conditions):
        suite = 'in_dist' if track == TRACKS[0] else condition
        # Balanced cyclic sampling across a shuffled public task bank; no task labels reach model.
        rng = np.random.default_rng(cfg['eval_seed_base'] + seed + condition_index * 1000)
        n_rules = 1 if track == TRACKS[0] else int(build_semantic_bank(eval_suite=suite)['n_rules'])
        task_ids = np.resize(rng.permutation(n_rules), cfg['eval_task_instances'])
        for instance, task_id in enumerate(task_ids):
            task = condition if track == TRACKS[0] else int(task_id)
            crn = cfg['eval_seed_base'] + seed * 1000000 + condition_index * 100000 + instance * 1000
            for method in NEURAL + refs:
                source = 'incontext_frozen' if method == 'online_ft' or method in refs else method
                for k in cfg['k_shots']:
                    metrics = evaluate_instance(models[source], targets[source], track, task, method, k, cfg, crn, suite)
                    rows.append(dict(track=track, condition=condition, seed=seed, instance=instance, method=method, K=k,
                                     hessian_grad_diff_norm=diagnostics[source], **metrics))
    # Each evaluation file is a self-contained atomic artifact with provenance.
    _atomic_write_json(path, dict(config=cfg, seed=seed, git_commit=_git_commit(), rows=rows))
    _atomic_write_json(path.with_suffix('.receipt.json'), dict(sha256=_digest(path),
                       online_eval_transitions=sum(r['online_eval_transitions'] for r in rows)))
    return rows


def _tables(rows, cfg, track):
    selected = [r for r in rows if r['track'] == track]
    lookup = {(r['condition'], r['seed'], r['instance'], r['method'], r['K']): r for r in selected}
    methods, contrasts = [], []
    keyname = 'noise_d' if track == TRACKS[0] else 'suite'
    for condition in dict.fromkeys(r['condition'] for r in selected):
        for k in cfg['k_shots']:
            for method in dict.fromkeys(r['method'] for r in selected):
                group = [r for r in selected if r['condition'] == condition and r['K'] == k and r['method'] == method]
                metrics = ('cumulative_avg_return', 'cumulative_cost_inclusive_return', 'support_mean_return',
                           'opp_return', 'early_adaptation_auc', 'param_delta_l2', 'hessian_grad_diff_norm')
                query = np.concatenate([r['query_returns'] for r in group])
                gains = [r['query_mean_return'] - lookup[(condition, r['seed'], r['instance'], method, 0)]['query_mean_return'] for r in group]
                baseline = 'prior_only' if track == TRACKS[0] else 'ucb_vs_ucb'
                ref = np.concatenate([lookup[(condition, r['seed'], r['instance'], baseline, k)]['query_returns'] for r in group])
                reference_rates = {}
                for name in (('prior_only', 'arm_ucb') if track == TRACKS[0] else ('ucb_vs_ucb',)):
                    values = np.concatenate([lookup[(condition, r['seed'], r['instance'], name, k)]['query_returns'] for r in group])
                    reference_rates['win_rate_vs_'+name] = float(np.mean(query > values))
                    reference_rates['tie_rate_vs_'+name] = float(np.mean(query == values))
                methods.append(dict(**{keyname: condition}, K=k, method=method, query_mean_return=float(query.mean()),
                                    query_median=float(np.median(query)), adapt_gain_k_minus_0=float(np.mean(gains)),
                                    win_rate_vs_baseline=float(np.mean(query > ref)), tie_rate_vs_baseline=float(np.mean(query == ref)),
                                    n_seeds=len(cfg['seeds']), n_query_episodes=len(query),
                                    **reference_rates,
                                    **{name: float(np.mean([r[name] for r in group])) for name in metrics}))
            if k not in (0, 4, 8): continue
            for left, right in PAIRS:
                deltas = np.array([[np.asarray(lookup[(condition, seed, i, left, k)]['query_returns']) -
                                    np.asarray(lookup[(condition, seed, i, right, k)]['query_returns'])
                                    for i in range(cfg['eval_task_instances'])] for seed in cfg['seeds']])
                seed_means = deltas.mean((1, 2))
                ci = student_t_ci(seed_means)
                rng = np.random.default_rng(cfg['bootstrap_seed'])
                boot = []
                for _ in range(cfg['n_bootstrap']):
                    # Hierarchical paired bootstrap: seeds, task instances, query episodes.
                    draw = deltas[rng.integers(len(deltas), size=len(deltas))]
                    draw = np.take_along_axis(draw, rng.integers(draw.shape[1], size=(len(draw), draw.shape[1], 1)), 1)
                    draw = np.take_along_axis(draw, rng.integers(draw.shape[2], size=draw.shape), 2)
                    boot.append(draw.mean())
                low, high = np.percentile(boot, [2.5, 97.5])
                # Conservative small-cluster guard uses the union of bootstrap and t intervals.
                lo, hi = min(low, ci['t_ci_low']), max(high, ci['t_ci_high'])
                delta = cfg['delta_return']
                verdict = ('SUPPORTED_POS' if lo > delta else 'SUPPORTED_NEG' if hi < -delta else
                           'RESOLVED_NULL' if lo >= -delta and hi <= delta else 'INCONCLUSIVE')
                contrasts.append(dict(**{keyname: condition}, K=k, contrast=left+' - '+right,
                                      mean_difference=float(seed_means.mean()), bootstrap_ci_low=float(low),
                                      bootstrap_ci_high=float(high), **ci, positive_seeds=int((seed_means>0).sum()),
                                      negative_seeds=int((seed_means<0).sum()), tie_seeds=int((seed_means==0).sum()),
                                      sign_count=f'{int((seed_means>0).sum())}/{len(seed_means)}', verdict=verdict))
    return methods, contrasts


def _gate0(cfg):
    clean = run_gate0_audit('R3', cfg['horizon'], audit_ks=(4,)).to_summary_dict()
    noisy = reward_only_gate(cfg['horizon'])
    if not clean['must_change_opening'] or clean['feedback_value'] <= 0 or noisy['voi_lower_bound'] <= 0:
        raise ValueError('R3 Gate 0 failed')
    semantic = {suite: _exact_sym_suite_gate0(build_semantic_bank(eval_suite=suite)['r1'],
                horizon_short=4, horizon_full=cfg['horizon']) for suite in ('in_dist', 'unseen_perm', 'unseen_family')}
    # These are uniform-partner information diagnostics, NOT an exact online-UCB oracle.
    return dict(r3_clean_exact=clean, r3_all_noise_lower_bound=noisy, semantic_uniform_partner=semantic,
                semantic_online_ucb_exact_oracle='unavailable; uniform-partner diagnostic only',
                semantic_must_change_opening='false in symmetric uniform-partner diagnostic; unverified for online UCB')


def run_study(config, workers=None):
    defaults = json.loads((Path(__file__).resolve().parents[2]/'configs/u3b_maml_vs_incontext.json').read_text())
    cfg = {**defaults, **config}
    if workers is not None: cfg['workers'] = workers
    if (len(cfg['seeds']) < 2 or len(set(cfg['seeds'])) != len(cfg['seeds']) or
            0 not in cfg['k_shots'] or any(k < 0 for k in cfg['k_shots'])):
        raise ValueError('distinct seeds >=2 and nonnegative K including zero required')
    for key in ('workers', 'meta_batch_tasks', 'support_episodes', 'query_episodes', 'eval_task_instances',
                'eval_query_episodes', 'n_bootstrap', 'diagnostic_every', 'inner_steps', 'eval_inner_steps'):
        if cfg[key] < 1: raise ValueError(f'{key} must be positive')
    if cfg['replay_capacity'] < cfg['support_episodes'] + cfg['query_episodes']:
        raise ValueError('replay too small for disjoint split')
    if not set(cfg['eval_noise_values']).issuperset({0., .3, .6, .75}):
        raise ValueError('evaluation must retain all registered noise conditions')
    if set(cfg['train_noise_values']) != {0., .15, .3, .45}:
        raise ValueError('training noise distribution changed')
    if any(cfg['iterations'][t] <= cfg['warmup_iters'] for t in TRACKS):
        raise ValueError('each fit needs at least one post-warmup update')
    torch.set_num_threads(1)
    root = Path(cfg['output_dir']); root.mkdir(parents=True, exist_ok=True)
    provenance = dict(git_commit=_git_commit(), source_sha256=_digest(__file__))
    stable = {k: v for k, v in cfg.items() if k != 'workers'}
    manifest_path = root/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['contract_sha256'] != _fingerprint(dict(config=stable, **provenance)):
            raise ValueError('manifest contract changed; choose a new output_dir')
    else:
        manifest = dict(config=cfg, seeds=cfg['seeds'], timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                        **provenance, contract_sha256=_fingerprint(dict(config=stable, **provenance)), gate0=_gate0(cfg))
        _atomic_write_json(manifest_path, manifest)
    jobs = [(cfg, track, method, seed, provenance) for track in TRACKS for method in TRAINED for seed in cfg['seeds']]
    eval_jobs = [(cfg, track, seed) for track in TRACKS for seed in cfg['seeds']]
    if cfg['workers'] == 1:
        fits = list(map(_fit, jobs)); evaluated = list(map(_evaluate, eval_jobs))
    else:
        with ProcessPoolExecutor(cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
            fits = list(pool.map(_fit, jobs)); evaluated = list(pool.map(_evaluate, eval_jobs))
    rows = [r for group in evaluated for r in group]
    tables = {}
    destination = Path(cfg['results_dir']); (destination/'tables').mkdir(parents=True, exist_ok=True)
    for track, prefix in zip(TRACKS, ('r3', 'semantic')):
        methods, contrasts = _tables(rows, cfg, track)
        tables[prefix+'_maml_methods'] = methods; tables[prefix+'_maml_contrasts'] = contrasts
    for name, table in tables.items():
        # Publish tables atomically as well as checkpoints/receipts.
        path = destination/'tables'/f'{name}.csv'; tmp = path.with_suffix('.tmp')
        _write_csv(tmp, table); tmp.replace(path)
    budgets = {track: {method: transition_budget(cfg, track) for method in NEURAL} for track in TRACKS}
    for track in TRACKS:
        assert {fit['offline_train_transitions'] for fit in fits if fit['track'] == track} == {transition_budget(cfg, track)}
    summary = dict(config=cfg, fits=fits, tables=tables, offline_training_transitions_by_method=budgets,
                   online_ft_checkpoint_source='incontext_frozen; zero additional offline transitions')
    _atomic_write_json(root/'summary.json', summary)
    _atomic_write_json(destination/'manifest.json', manifest)
    _atomic_write_json(destination/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/u3b_maml_vs_incontext.json')
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()), args.workers)


if __name__ == '__main__':
    main()
