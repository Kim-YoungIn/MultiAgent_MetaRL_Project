"""Frozen-checkpoint forensic audits. No fitting or optimizer is invoked here.

Semantic labels and corruption flags are used only after policy action selection.
Conditional endpoints retain numerator/denominator pairs for ratio bootstrapping.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone
from types import FunctionType

import numpy as np
import torch

from mamrl import study_exp3b_d031_n10 as exp3
from mamrl import study_exp6_ordinal as ordinal
from mamrl import study_exp6c_matched as matched
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.envs.semantic_games import VectorizedSemanticGameEnv, _TEST_PERMS
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv

TABLES = ('exp3b_dual_eq_forensics', 'exp3b_dual_eq_contrasts', 'exp3b_dual_eq_turns',
          'exp6_same_ckpt_mask_methods', 'exp6_same_ckpt_mask_contrasts', 'exp6_turn_curves',
          'u4_recovery_and_probe', 'u4_recovery_contrasts')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def weights_digest(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def verified_payload(path, inventory):
    """Fail closed before evaluation; never search for or create replacement fits."""
    path = Path(path)
    receipt = json.loads((path.parent / 'receipt.json').read_text())
    sha = digest(path)
    if receipt.get('checkpoint_sha256') != sha:
        raise ValueError(f'checkpoint hash mismatch or absent hash: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if str(path) in inventory and inventory[str(path)]['sha256'] != sha:
        raise RuntimeError(f'checkpoint changed between loads: {path}')
    inventory[str(path)] = dict(sha256=sha, training_git_commit=receipt.get('git_commit'),
                               seed=receipt.get('seed'))
    return payload


def atomic_text(path, content):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(content); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)


def clean_json(obj):
    if isinstance(obj, dict): return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean_json(v) for v in obj]
    if isinstance(obj, np.generic): obj = obj.item()
    if isinstance(obj, float) and not np.isfinite(obj): return None
    return obj


def write_outputs(out, tables, manifest):
    out = Path(out)
    for name in TABLES:
        rows = [clean_json(r) for r in tables[name]]
        fields = list(dict.fromkeys(k for r in rows for k in r))
        buf = io.StringIO(); writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
        atomic_text(out / 'tables' / (name + '.csv'), buf.getvalue())
    atomic_text(out / 'summary.json', json.dumps(clean_json(tables), indent=2, allow_nan=False))
    atomic_text(out / 'manifest.json', json.dumps(clean_json(manifest), indent=2, allow_nan=False))


def ratio(num, den):
    return np.stack((np.asarray(num, float), np.asarray(den, float)), axis=-1)


def estimate(x):
    """Mean across episodes, or pooled conditional event ratio within a seed."""
    x = np.asarray(x)
    if x.ndim == 2:
        den = x[:, 1].sum()
        return float(x[:, 0].sum() / den) if den else np.nan
    return float(np.mean(x))


def interval(x):
    x = np.asarray(x, float)
    # An undefined conditional endpoint must not silently drop training seeds.
    return ordinal._t_interval(x) if np.isfinite(x).all() else (None, None)


def contrast(a, b, cfg):
    """Paired seed/episode bootstrap, recomputing conditional ratios per resample."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim not in (2, 3): raise ValueError('unpaired arrays')
    s, e = a.shape[:2]
    diffs = np.array([estimate(x) - estimate(y) for x, y in zip(a, b)])
    rng = np.random.default_rng(cfg['bootstrap_seed']); samples = []
    for _ in range(cfg['n_bootstrap']):
        seeds = rng.integers(s, size=s); ds = []
        for j in seeds:
            ids = rng.integers(e, size=e)
            ds.append(estimate(a[j, ids]) - estimate(b[j, ids]))
        if np.isfinite(ds).all(): samples.append(np.mean(ds))
    low, high = np.percentile(samples, [2.5, 97.5]) if samples else (np.nan, np.nan)
    tl, th = interval(diffs)
    return dict(diff_mean=float(diffs.mean()), ci_low=low, ci_high=high,
                t_ci_low=tl, t_ci_high=th, n_seeds=s, seeds_positive=int((diffs > 1e-9).sum()),
                seeds_negative=int((diffs < -1e-9).sum()), seeds_tied=int((abs(diffs) <= 1e-9).sum()),
                seeds_undefined=int((~np.isfinite(diffs)).sum()), bootstrap_valid=len(samples),
                sign_count=f'{int((diffs > 1e-9).sum())}/{s}')


def role_metrics(a, b, rewards, opp_rewards, permutations):
    """Episode endpoints; switch denominator includes all transitions after first eq.

    State is HighEq=1, LowEq=2, or non-equilibrium=0. Departures/reentries
    count as switches; movement between two non-equilibrium pairs does not.
    """
    ra = np.take_along_axis(permutations, a, axis=1)
    rb = np.take_along_axis(permutations, b, axis=1)
    hi = (ra == 1) & (rb == 1); lo = (ra == 2) & (rb == 2)
    safe = (ra == 0) & (rb == 0); trap = (ra == 3) | (rb == 3)
    mis = ~(hi | lo | safe | trap)
    eq = hi | lo; reached = eq.any(1); first = eq.argmax(1)
    states = hi.astype(int) + 2 * lo.astype(int)
    eligible = reached[:, None] & (np.arange(a.shape[1] - 1) >= first[:, None])
    m = dict(welfare=(rewards + opp_rewards).sum(1), focal=rewards.sum(1), opp=opp_rewards.sum(1),
             eq_switch_rate=ratio(((states[:, 1:] != states[:, :-1]) & eligible).sum(1), eligible.sum(1)),
             time_to_first_mutual_eq=ratio((first + 1) * reached, reached),
             never_reached_eq_rate=(~reached).astype(float), turn1_same_role_rate=(ra[:, 0] == rb[:, 0]).astype(float),
             turn1_high_eq_rate=hi[:, 0].astype(float), early_auc=rewards[:, :8].mean(1))
    curves = dict(mean_welfare=rewards + opp_rewards, high_eq_rate=hi, low_eq_rate=lo,
                  miscoord_rate=mis, trap_any_rate=trap)
    for name, x in dict(high_eq=hi, low_eq=lo, mutual_safe=safe, miscoord=mis, trap_any=trap).items():
        for phase, sl in [('early', slice(0, 8)), ('late', slice(8, None))]:
            m[f'{name}_rate_{phase}'] = x[:, sl].mean(1)
    return m, curves


def audit_a(cfg, tables, inventory):
    c = json.loads(Path(cfg['exp3_config']).read_text()); seeds = cfg['seeds_a']
    if c['horizon'] != 24: raise ValueError('Exp3 audit requires T=24')
    names = ['equiv_aux_yr_n4_b1', 'onehot_aux_yr_s128_aug']
    for name in names:
        for seed in seeds:
            path = Path(c['output_dir']) / 'fits' / f'{name}_seed{seed}' / 'checkpoint.pt'
            payload = verified_payload(path, inventory)
            if payload['config']['seed'] != seed: raise ValueError('Exp3 seed mismatch')
    matchups = [('equiv_vs_self_xseed', names[0], 'self'),
                ('onehot_s128_aug_vs_self_xseed', names[1], 'self'),
                ('equiv_vs_ucb', names[0], 'ucb'), ('onehot_s128_aug_vs_ucb', names[1], 'ucb'),
                ('ucb_vs_ucb', 'ucb', 'ucb')]
    arrays = {}
    for label, name, other in matchups:
        endpoints = []; curves = []
        for i, seed in enumerate(seeds):
            seed2 = seeds[(i + 1) % len(seeds)] if other == 'self' else seed
            p = exp3.load_policy(c, name, seed); q = exp3.load_policy(c, name if other == 'self' else other, seed2)
            n, h = cfg['n_eval_episodes'], 24; es = c['eval_seed_base'] + 3000 + seed * 17
            env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite='unseen_family', batch_size=n, horizon=h, seed=es)
            ids = np.arange(n) % env.n_rules; o1, o2 = env.reset(ids)
            p.reset(n, es + 13); q.reset(n, es + 29)
            a = np.empty((n, h), int); b = a.copy(); r = np.empty((n, h)); ro = r.copy()
            for t in range(h):
                a[:, t] = p.act(o1, t); b[:, t] = q.act(o2, t)
                o1, o2, r[:, t], ro[:, t] = env.step(a[:, t], b[:, t])
            m, curve = role_metrics(a, b, r, ro, np.asarray(_TEST_PERMS)[ids % 8])
            endpoints.append(m); curves.append(curve)
        values = {k: np.stack([m[k] for m in endpoints]) for k in endpoints[0]}; arrays[label] = values
        row = dict(matchup=label, n_seeds=len(seeds))
        row.update({k: float(np.mean([estimate(x) for x in v])) for k, v in values.items()})
        row.update(welfare_mean=row.pop('welfare'), welfare_median=float(np.median(values['welfare'])),
                   focal_mean=row.pop('focal'), opp_mean=row.pop('opp'),
                   focal_median=float(np.median(values['focal'])), opp_median=float(np.median(values['opp'])))
        row['t_ci_low'], row['t_ci_high'] = interval(values['welfare'].mean(1))
        tables['exp3b_dual_eq_forensics'].append(row)
        for t in range(24):
            tables['exp3b_dual_eq_turns'].append(dict(matchup=label, turn=t + 1,
                **{k: float(np.mean([v[k][:, t].mean() for v in curves])) for k in curves[0]}))
    baseline = arrays['ucb_vs_ucb']['focal']
    for row in tables['exp3b_dual_eq_forensics']:
        diff = arrays[row['matchup']]['focal'] - baseline
        row.update(win_rate_vs_ucb=float((diff > 1e-9).mean()), tie_rate_vs_ucb=float((abs(diff) <= 1e-9).mean()))
    for left, right in [(matchups[0][0], matchups[1][0]), (matchups[2][0], matchups[3][0]), (matchups[0][0], 'ucb_vs_ucb')]:
        for metric in ('welfare', 'focal', 'opp'):
            tables['exp3b_dual_eq_contrasts'].append(dict(contrast=left + ' - ' + right, metric=metric,
                **contrast(arrays[left][metric], arrays[right][metric], cfg)))


def ordinal_rollout(c, family, arm, seed, model, deployment, online):
    """Execute the original evaluator with local trajectory capture and encoder override.

    Function globals are copied, never monkey-patched. The unseen SARSA factory,
    simultaneous move protocol, RNG streams and updates remain the original code.
    """
    rewards = []; opp = []
    base_env = ordinal.VectorizedOrdinalGameEnv
    class CaptureEnv(base_env):
        def step(self, *args, **kwargs):
            result = super().step(*args, **kwargs)
            rewards.append(result[1].copy()); opp.append(result[2].copy())
            return result
    def encoder(horizon, variant, mask_k):
        return ordinal.PublicEncoder(horizon, 'masked' if deployment == 'eval_mask_early_k8' else variant, mask_k)
    fn = matched.evaluate if online else ordinal.evaluate
    namespace = dict(fn.__globals__, VectorizedOrdinalGameEnv=CaptureEnv, PublicEncoder=encoder)
    local = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    before = weights_digest(model)
    mode = 'eval_reset_mem' if deployment == 'eval_reset_mem' else 'continuous'
    if online: result = local(c, family, arm, seed, 'expected_sarsa', mode, model)
    else: result = local(c, family, arm, seed, 48, mode, model)
    if before != weights_digest(model): raise RuntimeError('frozen weights changed')
    r = np.stack(rewards, 1); ro = np.stack(opp, 1)
    if not np.allclose(r.sum(1), result['totals']): raise RuntimeError('capture mismatch')
    return r, ro


def audit_b(cfg, tables, inventory):
    for online, config_key in [(False, 'exp6_config'), (True, 'exp6c_config')]:
        c = json.loads(Path(cfg[config_key]).read_text()); c['n_eval_episodes'] = cfg['n_eval_episodes']
        if c['horizon'] != 48 or c['mask_k'] != 8: raise ValueError('Exp6 requires T=48, K=8')
        for family, short in [('trust_ladder', 'F1'), ('stag_escalation', 'F3')]:
            condition = short + ('_unseen_sarsa' if online else '_fixed')
            gate = None if online else ordinal.gate0(family, 48)
            for base_arm in ('drqn_aux_yr', 'drqn_vanilla'):
                data = {}; rs = {}; ros = {}
                for deployment in ('full', 'eval_mask_early_k8', 'eval_reset_mem', 'separately_trained_masked', 'separately_trained_prior_only'):
                    arm = ('drqn_aux_yr_masked' if deployment == 'separately_trained_masked' else
                           'drqn_prior_only' if deployment == 'separately_trained_prior_only' else base_arm)
                    method = ('mt_' if online else '') + arm
                    rr = []; oo = []
                    for seed in cfg['seeds_bc']:
                        prefix = 'exp6c' if online else '6a'
                        path = Path(c['output_dir']) / 'fits' / f'{prefix}_{family}_{method}_seed{seed}' / 'checkpoint.pt'
                        payload = verified_payload(path, inventory)
                        if payload['seed'] != seed: raise ValueError('Exp6 seed mismatch')
                        if online:
                            if payload['family'] != family or payload['method'] != method: raise ValueError('Exp6C identity mismatch')
                        elif payload['arm'] != arm: raise ValueError('Exp6 arm mismatch')
                        model = ordinal.OrdinalAuxDRQN(); model.load_state_dict(payload['state_dict']); model.eval()
                        r, ro = ordinal_rollout(c, family, method, seed, model, deployment, online)
                        rr.append(r); oo.append(ro)
                    rs[deployment] = np.stack(rr); ros[deployment] = np.stack(oo); data[deployment] = rs[deployment].sum(2)
                    total = data[deployment]; row = dict(condition=condition, arm=base_arm, mode=deployment,
                        mean_return=float(total.mean()), median=float(np.median(total)), n_seeds=len(cfg['seeds_bc']),
                        early_auc=float(rs[deployment][:, :, :8].mean()), opp_return=float(ros[deployment].sum(2).mean()))
                    row['t_ci_low'], row['t_ci_high'] = interval(total.mean(1))
                    row['eta'] = (row['mean_return'] - gate['blind']) / gate['voi'] if gate and gate['voi'] > 0 else None
                    tables['exp6_same_ckpt_mask_methods'].append(row)
                    curve = rs[deployment].mean((0, 1))
                    for t in range(48):
                        tables['exp6_turn_curves'].append(dict(condition=condition, arm=base_arm, mode=deployment,
                            turn=t + 1, mean_reward=float(curve[t]), cumulative_return=float(curve[:t + 1].sum())))
                for row in tables['exp6_same_ckpt_mask_methods']:
                    if row['condition'] == condition and row['arm'] == base_arm:
                        diff = data[row['mode']] - data['separately_trained_prior_only']
                        row['win_rate_vs_prior'] = float((diff > 1e-9).mean()); row['tie_rate_vs_prior'] = float((abs(diff) <= 1e-9).mean())
                pairs = [('full', x) for x in data if x != 'full'] + [('eval_mask_early_k8', 'separately_trained_masked')]
                for left, right in pairs:
                    row = dict(condition=condition, arm=base_arm, contrast=left + ' - ' + right,
                               **contrast(data[left], data[right], cfg))
                    row['eta_difference'] = row['diff_mean'] / gate['voi'] if gate and gate['voi'] > 0 else None
                    tables['exp6_same_ckpt_mask_contrasts'].append(row)


def recovery_metrics(actions, rewards):
    wrong = np.isclose(rewards, -2); eligible = wrong[:, :-1]; has = wrong.any(1)
    first = wrong.argmax(1); turns = np.arange(rewards.shape[1])[None, :]
    after = turns > first[:, None]
    success = after & (np.isclose(rewards, 1) | (actions == 0)) & has[:, None]
    recovered = success.any(1); latency = success.argmax(1) - first
    return dict(mean_return=rewards.sum(1), wrong_exploit_rate=wrong.mean(1),
        episodes_with_wrong_exploit_rate=has.astype(float),
        post_wrong_switch_rate=ratio((eligible & (actions[:, 1:] != actions[:, :-1])).sum(1), eligible.sum(1)),
        post_wrong_to_probe_or_safe_rate=ratio((eligible & (actions[:, 1:] < 4)).sum(1), eligible.sum(1)),
        post_wrong_recovery_latency=ratio(latency * recovered, recovered),
        post_wrong_recovery_rate=ratio(recovered, has),
        post_wrong_remaining_return=ratio((rewards * after).sum(1) * has, has))


def ridge_probe(train_x, train_y, test_x, test_y, n_classes, l2=1.0, balanced=False):
    """Train-only standardization, unpenalized intercept, fixed ridge strength."""
    x, z = np.asarray(train_x, float), np.asarray(test_x, float)
    if l2 <= 0 or len(x) != len(train_y) or len(z) != len(test_y): raise ValueError('invalid probe data')
    mu, sd = x.mean(0), x.std(0); sd = np.where(sd > 1e-8, sd, 1)
    x = np.column_stack(((x - mu) / sd, np.ones(len(x))))
    z = np.column_stack(((z - mu) / sd, np.ones(len(z))))
    penalty = np.eye(x.shape[1]) * l2; penalty[-1, -1] = 0
    w = np.linalg.solve(x.T @ x + penalty, x.T @ np.eye(n_classes)[train_y])
    correct = (z @ w).argmax(1) == test_y
    if balanced:
        if any(not np.any(test_y == k) for k in range(n_classes)): return np.nan
        return float(np.mean([correct[test_y == k].mean() for k in range(n_classes)]))
    return float(correct.mean())


def u4_rollout(policy, d, n, seed, mode):
    """Same channel and CRN as rollout_r3_obs_corruption; pre-action h_t probes."""
    theta = np.tile(np.arange(4), n // 4)
    env = VectorizedDelayedResponseEnv('R3', n, 24, seed); obs = env.reset(theta=theta)
    policy.reset(n, seed + 13); rng = np.random.default_rng(seed + 503)
    aa = []; rr = []; oo = []; hidden = {}; labels = {}; prev_corrupt = np.zeros(n, int)
    with torch.no_grad():
        for t in range(24):
            public = {k: v.copy() for k, v in obs.items()}
            if mode == 'eval_mask_r_only': public['prev_self_reward'].fill(0)
            a = policy.act(public, t)
            if t + 1 in (4, 8, 16):
                hidden[t + 1] = policy.last_hidden(); labels[t + 1] = prev_corrupt.copy()
            obs, r, ro, y = env.step(a)
            if d > 0:
                flip = rng.random(n) < d; shift = rng.integers(1, 4, size=n, dtype=np.int64)
                obs['prev_opp_action'] = np.where(flip, (y + shift) % 4, y)
                prev_corrupt = flip.astype(int)
            aa.append(a); rr.append(r); oo.append(ro)
    r = np.stack(rr, 1); m = recovery_metrics(np.stack(aa, 1), r)
    m['opp_return'] = np.stack(oo, 1).sum(1); m['early_auc'] = r[:, :4].mean(1)
    return m, hidden, theta, labels


def audit_c(cfg, tables, inventory):
    c = json.loads(Path(cfg['u4_config']).read_text()); data = {}
    for d in cfg['d_values']:
        for label, method in [('clean', 'drqn_aux_yr'), ('noise_mt', 'noise_mt_drqn_aux_yr')]:
            for mode in ('full', 'eval_mask_r_only'):
                records = []; probes = []
                for seed in cfg['seeds_bc']:
                    path = Path(c['output_dir']) / 'fits' / f'R3_{method}_seed{seed}' / 'checkpoint.pt'
                    payload = verified_payload(path, inventory); tc = payload.get('trainer_config', payload.get('drqn_config'))
                    if tc['seed'] != seed or tc['regime'] != 'R3': raise ValueError('U4 identity mismatch')
                    net = RecurrentQNet(hidden_dim=tc['hidden_dim']); net.load_state_dict(payload['state_dict']); net.eval()
                    p = NeuralDRQNPolicyV3(net, name=label, variant=tc['variant'], horizon=24, mask_k=tc['mask_k'])
                    before = weights_digest(net)
                    es = c['u4_eval_seed_base'] + seed * 17 + c['d_values'].index(d) * 1000
                    m, _, _, _ = u4_rollout(p, d, cfg['n_eval_episodes'], es, mode); records.append(m)
                    pr = {}
                    if mode == 'full':
                        # Separate seed namespaces for train/test, and from performance evaluation.
                        train_seed = cfg['probe_train_seed_base'] + seed * 17 + c['d_values'].index(d) * 1000
                        test_seed = cfg['probe_test_seed_base'] + seed * 17 + c['d_values'].index(d) * 1000
                        _, x, y, z = u4_rollout(p, d, cfg['n_probe_episodes'], train_seed, mode)
                        _, xx, yy, zz = u4_rollout(p, d, cfg['n_probe_episodes'], test_seed, mode)
                        for t in (4, 8, 16):
                            pr[f'probe_theta_acc_t{t}'] = ridge_probe(x[t], y, xx[t], yy, 4, cfg['ridge_l2'])
                            if d > 0: pr[f'probe_corrupt_bal_acc_t{t}'] = ridge_probe(x[t], z[t], xx[t], zz[t], 2, cfg['ridge_l2'], True)
                    probes.append(pr)
                    if before != weights_digest(net): raise RuntimeError('U4 frozen weights changed')
                values = {k: np.stack([r[k] for r in records]) for k in records[0]}
                for k in probes[0]: values[k] = np.asarray([[p[k]] for p in probes])
                data[d, label, mode] = values
                row = dict(d=d, method=label, mode=mode, n_seeds=len(records),
                    **{k: float(np.mean([estimate(x) for x in v])) for k, v in values.items()})
                row['median'] = float(np.median(values['mean_return']))
                row['t_ci_low'], row['t_ci_high'] = interval(values['mean_return'].mean(1))
                tables['u4_recovery_and_probe'].append(row)
                for seed, pr in zip(cfg['seeds_bc'], probes):
                    row.update({f'{key}_seed{seed}': value for key, value in pr.items()})
                for seed, record in zip(cfg['seeds_bc'], records):
                    # Denominators make absent errors/recovery auditable; undefined is blank.
                    for key in ('post_wrong_switch_rate', 'post_wrong_recovery_latency', 'post_wrong_recovery_rate'):
                        row[f'{key}_den_seed{seed}'] = float(record[key][:, 1].sum())
        for metric in ('post_wrong_switch_rate', 'post_wrong_remaining_return', 'probe_theta_acc_t8'):
            left, right = data[d, 'noise_mt', 'full'][metric], data[d, 'clean', 'full'][metric]
            tables['u4_recovery_contrasts'].append(dict(d=d, contrast='noise_mt - clean', metric=metric,
                **contrast(left, right, cfg)))
    d = 0.6
    tables['u4_recovery_contrasts'].append(dict(d=d, contrast='noise_mt full - eval_mask_r_only',
        metric='post_wrong_switch_rate', **contrast(data[d, 'noise_mt', 'full']['post_wrong_switch_rate'],
        data[d, 'noise_mt', 'eval_mask_r_only']['post_wrong_switch_rate'], cfg)))
    for row in tables['u4_recovery_and_probe']:
        diff = data[row['d'], row['method'], row['mode']]['mean_return'] - data[row['d'], 'clean', 'full']['mean_return']
        row['win_rate_vs_clean_full'] = float((diff > 1e-9).mean()); row['tie_rate_vs_clean_full'] = float((abs(diff) <= 1e-9).mean())


def run_study(config, *, auditors=None):
    """The injectable auditors support synthetic tests without touching real fits."""
    cfg = dict(config)
    if len(cfg['seeds_a']) < 2 or len(cfg['seeds_bc']) < 2: raise ValueError('need >=2 training seeds')
    for key in ('seeds_a', 'seeds_bc'):
        if len(set(cfg[key])) != len(cfg[key]): raise ValueError('duplicate training seeds')
    if cfg['n_eval_episodes'] < 8 or cfg['n_probe_episodes'] < 4 or cfg['n_eval_episodes'] % 8 or cfg['n_probe_episodes'] % 4:
        raise ValueError('unbalanced episodes')
    if cfg['n_bootstrap'] < 1 or cfg['ridge_l2'] <= 0: raise ValueError('invalid statistics configuration')
    split_seeds = [{cfg[k] + seed * 17 + di * 1000 for seed in cfg['seeds_bc'] for di in range(3)}
                   for k in ('probe_train_seed_base', 'probe_test_seed_base')]
    if split_seeds[0] & split_seeds[1]: raise ValueError('probe RNG splits overlap')
    if cfg['d_values'] != [0.0, 0.3, 0.6]: raise ValueError('audit requires all three d values')
    out = Path(cfg['results_dir'])
    targets = [out / 'manifest.json', out / 'summary.json'] + [out / 'tables' / (name + '.csv') for name in TABLES]
    if any(path.exists() for path in targets):
        raise FileExistsError('audit output already exists; choose a fresh results_dir')
    torch.set_num_threads(1)
    tables = {name: [] for name in TABLES}; inventory = {}
    for audit in auditors or (audit_a, audit_b, audit_c): audit(cfg, tables, inventory)
    # Inputs must remain unchanged for the entire audit, including duplicate loads.
    for path, record in inventory.items():
        if digest(path) != record['sha256']: raise RuntimeError(f'checkpoint changed during audit: {path}')
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False).stdout.strip()
    source_configs = {key: dict(path=cfg[key], sha256=digest(cfg[key]),
                      config=json.loads(Path(cfg[key]).read_text()))
                      for key in ('exp3_config', 'exp6_config', 'exp6c_config', 'u4_config')}
    manifest = dict(config=cfg, source_configs=source_configs, git_commit=git, utc=datetime.now(timezone.utc).isoformat(),
        zero_retrain=True, offline_train_transitions=0, checkpoints=inventory,
        implementation_sha256=digest(__file__),
        numpy_version=np.__version__, torch_version=str(torch.__version__),
        statistical_unit='training seed; self-xseed ring shares checkpoints, seed CIs are descriptive',
        probe='diagnostic only; pre-action h_t encodes feedback through turn t-1; disjoint RNG episode splits',
        conditional_endpoints='equal-weight seed pooled ratios; undefined seeds invalidate t CI; bootstrap valid count recorded',
        eq_switch='transitions after first mutual equilibrium; states high/low/non-equilibrium')
    write_outputs(cfg['results_dir'], tables, manifest)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--config', required=True)
    args = parser.parse_args(); run_study(json.loads(Path(args.config).read_text()))


if __name__ == '__main__': main()
