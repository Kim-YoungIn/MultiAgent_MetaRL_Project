"""Budget-matched PPO, R3 seed extension, and episode-wise noise-matched DRQN.

Fits resume only against matching training contracts and checkpoint hashes. Existing
core fits are imported only when their saved trainer configuration matches exactly.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch

from mamrl.agents import drqn_rl2 as drqn
from mamrl.agents.ppo_rl2 import PPOConfig, RecurrentActorCritic, train_ppo_rl2
from mamrl.agents.baselines_v3 import (ArmUCBPolicyV3, GreedyPolicyV3,
                                      BayesOptimalPolicyV3, NeuralRL2PolicyV3)
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv
from mamrl.eval.audit_v3 import (TrajectoryBundle, compute_episode_audit,
                                 hierarchical_paired_bootstrap)
from mamrl.eval.exact_dp import run_gate0_audit
from mamrl.study_reliability_sweep import (ShiftedChannelBayesRefV3,
                                          rollout_r3_obs_corruption,
                                          _atomic_write_json, _write_csv, _git_commit)

DRQN_METHODS = ('drqn_aux_yr', 'drqn_vanilla', 'drqn_aux_yr_masked', 'drqn_prior_only')
NOISE_METHODS = tuple('noise_mt_' + m for m in DRQN_METHODS[:3])
P3_METHODS = ('rl2_ppo_691k',) + DRQN_METHODS + ('arm_ucb', 'greedy', 'bayes_optimal')
U4_METHODS = NOISE_METHODS + ('exp1_drqn_aux_yr', 'exp1_drqn_vanilla',
                             'drqn_prior_only', 'arm_ucb', 'shifted_bayes_ref')
CHANNELS = ('full', 'eval_reset_mem', 'eval_mask_y_only', 'eval_mask_r_only')


def corrupt_symbols(y_true, noise_d, rng):
    """Exact symmetric four-symbol channel; never changes the reward."""
    d = np.asarray(noise_d)
    if np.any((d < 0) | (d > 1)):
        raise ValueError('noise probability outside [0, 1]')
    flip = rng.random(len(y_true)) < d
    shift = rng.integers(1, 4, size=len(y_true), dtype=np.int64)
    return np.where(flip, (y_true + shift) % 4, y_true).astype(np.int64)


class NoiseMatchedEnv(VectorizedDelayedResponseEnv):
    """One d per episode. Both feedback and trainer's y target are observed y."""
    def __init__(self, *args, noise_values=(0.0, 0.3), **kwargs):
        super().__init__(*args, **kwargs)
        self.noise_values = np.asarray(noise_values, dtype=float)
        self.noise_rng = np.random.default_rng(kwargs.get('seed', 0) + 503)

    def reset(self, theta=None):
        obs = super().reset(theta=theta)
        self.episode_d = self.noise_rng.choice(self.noise_values, self.batch_size)
        return obs

    def step(self, focal_actions, opp_actions=None):
        obs, rf, ro, y_true = super().step(focal_actions, opp_actions=opp_actions)
        y_obs = corrupt_symbols(y_true, self.episode_d, self.noise_rng)
        obs['prev_opp_action'] = y_obs.copy()
        return obs, rf, ro, y_obs  # train_drqn_rl2 stores this in ep_y / aux loss


def student_t_ci(seed_values):
    x = np.asarray(seed_values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise ValueError('seed CI requires >=2 finite independent seed means')
    # Exact two-sided .975 quantiles; no normal approximation fallback.
    critical = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305,
                4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
                7: 2.364624252, 8: 2.306004135, 9: 2.262157163}
    df = len(x) - 1
    if df in critical:
        t = critical[df]
    else:
        from scipy.stats import t as student_t
        t = float(student_t.ppf(.975, df))
    half = t * float(x.std(ddof=1)) / np.sqrt(len(x))
    return {'t_ci_low': float(x.mean() - half), 't_ci_high': float(x.mean() + half),
            't_df': df, 't_critical': t}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def trainer_config(method, seed, cfg):
    if method == 'rl2_ppo_691k':
        args = {f.name: cfg[f.name] for f in fields(PPOConfig) if f.name in cfg}
        args.update(seed=seed, regime='R3', variant='rl2')
        pc = PPOConfig(**args)
        if pc.total_transitions % (pc.batch_episodes * pc.horizon):
            raise ValueError('PPO budget must be divisible by batch_episodes * horizon')
        return pc
    base = method.removeprefix('noise_mt_')
    variant = 'prior_only' if base == 'drqn_prior_only' else ('rl2_masked' if base.endswith('_masked') else 'rl2')
    mapping = {'batch_episodes': 'drqn_batch_episodes', 'n_iters': 'drqn_iters',
               'warmup_iters': 'drqn_warmup_iters', 'replay_capacity': 'drqn_replay_capacity',
               'grad_steps_per_iter': 'drqn_grad_steps', 'minibatch_episodes': 'drqn_minibatch',
               'lr': 'drqn_lr', 'polyak_tau': 'drqn_polyak_tau',
               'aux_y_weight': 'drqn_aux_y_weight', 'aux_r_weight': 'drqn_aux_r_weight',
               'log_interval': 'drqn_log_interval'}
    args = {f.name: cfg[f.name] for f in fields(drqn.DRQNConfig)
            if f.name in cfg and f.name not in mapping and f.name != 'max_grad_norm'}
    args.update({k: cfg[v] for k, v in mapping.items() if v in cfg})
    if 'n_iters' in cfg:
        args['n_iters'] = cfg['n_iters']
    args.update(seed=seed, regime='R3', variant=variant,
                aux_mode='none' if base in ('drqn_vanilla', 'drqn_prior_only') else 'yr')
    return drqn.DRQNConfig(**args)


def _fit(job):
    method, seed, cfg = job
    torch.set_num_threads(1)
    tc = trainer_config(method, seed, cfg)
    contract = {'trainer': asdict(tc), 'method': method,
                'noise_values': cfg['train_noise_values'] if method in NOISE_METHODS else []}
    identity = _fingerprint(contract)
    dest = Path(cfg['output_dir']) / 'fits' / f'R3_{method}_seed{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    cp, receipt = dest / 'checkpoint.pt', dest / 'receipt.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['contract_hash'] != identity:
            raise ValueError(f'training contract changed: {dest}; choose a new output_dir')
        if cp.exists() and old['checkpoint_sha256'] == _digest(cp) and (dest / 'train_curve.csv').exists():
            return method, seed, str(cp)
        raise ValueError(f'incomplete/corrupt completed fit: {dest}')
    start = time.perf_counter()
    source = None
    if method in DRQN_METHODS and 1001 <= seed <= 1005:
        candidate = Path(cfg.get('exp1_runs_dir', 'runs/core_v3_sealed')) / 'fits' / f'R3_{method}_seed{seed}'
        if (candidate / 'checkpoint.pt').exists():
            payload = torch.load(candidate / 'checkpoint.pt', map_location='cpu', weights_only=False)
            saved = asdict(drqn.DRQNConfig(**payload['drqn_config']))
            if saved != asdict(tc):
                raise ValueError(f'core checkpoint hyperparameters mismatch: {candidate}')
            if not (candidate / 'train_curve.csv').exists():
                raise ValueError(f'core fit missing train curve: {candidate}')
            source = candidate
    if source is not None:
        shutil.copyfile(source / 'checkpoint.pt', cp)
        shutil.copyfile(source / 'train_curve.csv', dest / 'train_curve.csv')
        transitions = tc.n_iters * tc.batch_episodes * tc.horizon
    else:
        if method == 'rl2_ppo_691k':
            model, curve, transitions = train_ppo_rl2(tc)
        elif method in NOISE_METHODS:
            # Process-local substitution, restored even on failure; other trainers unchanged.
            def factory(*args, **kwargs):
                return NoiseMatchedEnv(*args, noise_values=cfg['train_noise_values'], **kwargs)
            with patch.object(drqn, 'VectorizedDelayedResponseEnv', factory):
                model, curve, transitions = drqn.train_drqn_rl2(tc)
        else:
            model, curve, transitions = drqn.train_drqn_rl2(tc)
        tmp = cp.with_suffix('.tmp')
        torch.save({'state_dict': model.state_dict(), 'trainer_config': asdict(tc)}, tmp)
        tmp.replace(cp)
        _write_csv(dest / 'train_curve.csv', curve)
    _atomic_write_json(receipt, {'contract': contract, 'contract_hash': identity,
        'config': cfg, 'git_commit': _git_commit(), 'seed': seed,
        'checkpoint_sha256': _digest(cp), 'offline_train_transitions': transitions,
        'source': str(source) if source else '', 'wall_seconds': time.perf_counter() - start})
    return method, seed, str(cp)


class ChannelPolicy:
    """Same weights with one causal feedback/history intervention."""
    def __init__(self, policy, channel):
        self.policy, self.channel = policy, channel
        self.name, self.is_privileged = policy.name, policy.is_privileged

    def reset(self, batch_size, seed, true_theta=None):
        self.batch_size, self.seed = batch_size, seed
        self.policy.reset(batch_size, seed, true_theta=true_theta)

    def act(self, obs, step_t):
        if self.channel == 'eval_reset_mem':
            self.policy.reset(self.batch_size, self.seed)
        obs = {k: v.copy() for k, v in obs.items()}
        if self.channel == 'eval_mask_y_only':
            obs['prev_opp_action'].fill(-1)
        if self.channel == 'eval_mask_r_only':
            obs['prev_self_reward'].fill(0)
        return self.policy.act(obs, step_t)


def _policy(method, seed, d, cfg, paths):
    if method == 'arm_ucb':
        return ArmUCBPolicyV3(beta=1.0)
    if method == 'greedy':
        return GreedyPolicyV3()
    if method == 'bayes_optimal':
        return BayesOptimalPolicyV3('R3', horizon=cfg['horizon'])
    if method == 'shifted_bayes_ref':
        return ShiftedChannelBayesRefV3('R3', horizon=cfg['horizon'], noise_d=d)
    fit_method = method.removeprefix('exp1_')
    tc = trainer_config(fit_method, seed, cfg)
    payload = torch.load(paths[(fit_method, seed)], map_location='cpu', weights_only=False)
    if fit_method == 'rl2_ppo_691k':
        net = RecurrentActorCritic(hidden_dim=tc.hidden_dim)
        net.load_state_dict(payload['state_dict'])
        net.eval()
        return NeuralRL2PolicyV3(net, variant='rl2', horizon=tc.horizon,
                                 deterministic=cfg['eval_deterministic'])
    net = drqn.RecurrentQNet(hidden_dim=tc.hidden_dim)
    net.load_state_dict(payload['state_dict'])
    net.eval()
    return drqn.NeuralDRQNPolicyV3(net, name=method, variant=tc.variant,
                                   horizon=tc.horizon, mask_k=tc.mask_k)


def _evaluate(job):
    track, method, seed, d, channel, cfg, paths = job
    torch.set_num_threads(1)
    policy = ChannelPolicy(_policy(method, seed, d, cfg, paths), channel)
    base = cfg['eval_seed_base'] if track == 'p3' else cfg['u4_eval_seed_base']
    eval_seed = base + seed * (1009 if track == 'p3' else 17)
    if track != 'p3':
        eval_seed += cfg['d_values'].index(d) * 1000
    if track == 'p3':
        # Keep exact K=4 clean-channel audit and retain trajectories for paired endpoints.
        n, h = cfg['n_eval_episodes'], cfg['horizon']
        theta = np.tile(np.arange(4), n // 4)
        env = VectorizedDelayedResponseEnv('R3', n, h, eval_seed)
        obs = env.reset(theta=theta)
        policy.reset(n, eval_seed + 13, true_theta=theta if policy.is_privileged else None)
        actions, ys, rs, ros = [], [], [], []
        for t in range(h):
            a = policy.act(obs, t)
            obs, r, ro, y = env.step(a)
            actions.append(a); ys.append(y); rs.append(r); ros.append(ro)
        bundle = TrajectoryBundle('R3', method, theta, np.array(actions).T,
                    np.array(ys).T, np.array(rs).T, np.array(ros).T)
        audit = compute_episode_audit(bundle, audit_ks=(4,), primary_k=4)
        e, b, l = audit['end_to_end'], audit['behavior'], audit['layer1']['K=4']
        metrics = {'total_mean': e['total_mean'], 'total_median': e['total_median'],
                   'opp_return': e['opp_total_mean'], 'early_auc': e['early_auc_1_4'],
                   'rep_explore': b['repeat_rate_explore'], 'rep_exploit': b['repeat_rate_exploit'],
                   'restored_commitment_value': l['restored_commitment_mean'],
                   'restored_adaptive_value': l['restored_adaptive_mean'],
                   'rule_id_rate': l['rule_identified_rate'], 'turn_curve': e['turn_curve']}
        arrays = audit['episode_arrays']
    else:
        metrics, arrays = rollout_r3_obs_corruption(policy, noise_d=d,
            n_episodes=cfg['n_eval_episodes'], horizon=cfg['horizon'], seed=eval_seed)
    return track, method, seed, d, channel, metrics, arrays


def _map(fn, jobs, workers):
    if workers == 1:
        return list(map(fn, jobs))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        return list(pool.map(fn, jobs))


def _aggregate(records, methods, seeds):
    rows, arrays, summary = [], {}, {}
    for method in methods:
        selected = [records[(method, seed)] for seed in seeds]
        metrics = {k: float(np.mean([r[0][k] for r in selected]))
                   for k, v in selected[0][0].items() if np.isscalar(v)}
        mats = {k: np.stack([r[1][k] for r in selected]) for k in selected[0][1]}
        total = mats['total_return']
        metrics.update(total_mean=float(total.mean()), total_median=float(np.median(total)),
                       total_iqr=float(np.percentile(total, 75) - np.percentile(total, 25)),
                       **student_t_ci(total.mean(axis=1)))
        role = 'privileged_diagnostic' if method in ('bayes_optimal', 'shifted_bayes_ref') else 'unprivileged'
        rows.append({'method': method, 'n_seeds': len(seeds), 'role': role, **metrics})
        summary[method] = dict(metrics)
        if 'turn_curve' in selected[0][0]:
            summary[method]['turn_curve'] = np.mean([r[0]['turn_curve'] for r in selected], axis=0).tolist()
        arrays[method] = mats
    return rows, arrays, summary


def _contrasts(arrays, pairs, cfg):
    rows = []
    for a, b in pairs:
        for metric in arrays[a]:
            if metric not in ('total_return', 'layer1_commitment_k4', 'layer1_adaptive_k4'):
                continue
            av, bv = arrays[a][metric], arrays[b][metric]
            res = hierarchical_paired_bootstrap(av, bv, n_boot=cfg['n_bootstrap'], seed=77001,
                practical_threshold=cfg['delta_total'] if metric == 'total_return' else cfg['delta_info'])
            seed_diff = (av - bv).mean(axis=1)
            rows.append({'contrast': f'{a}_minus_{b}', 'metric': metric, **res,
                **student_t_ci(seed_diff), 'seeds_positive': int((seed_diff > 1e-9).sum()),
                'seeds_negative': int((seed_diff < -1e-9).sum()),
                'seeds_tied': int((np.abs(seed_diff) <= 1e-9).sum())})
    return rows


def run_study(config):
    defaults = json.loads((Path(__file__).resolve().parents[2] / 'configs/p3_u4_r3.json').read_text())
    cfg = {**defaults, **config}
    seeds = [int(s) for s in cfg['seeds']]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('at least two distinct training seeds required')
    if cfg['n_eval_episodes'] % 4 or cfg['horizon'] <= 4:
        raise ValueError('balanced evaluation requires episodes divisible by 4 and horizon >4')
    workers = int(cfg['workers'])
    if workers < 1 or cfg['n_bootstrap'] < 1:
        raise ValueError('workers and n_bootstrap must be positive')
    # Gate 0 precedes all fitting. Clean R3 exact oracle; noise support checked below.
    gate = run_gate0_audit('R3', cfg['horizon'], audit_ks=(4,)).to_summary_dict()
    if gate['feedback_value'] <= 0 or not gate['must_change_opening']:
        raise ValueError('R3 failed exact Gate 0')
    noise_gate = reward_only_gate(cfg['horizon'])
    if noise_gate['voi_lower_bound'] <= 0:
        raise ValueError('noise-independent achievable information policy failed Gate 0')
    root = Path(cfg['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())['config']
        stable = lambda c: {k: v for k, v in c.items() if k != 'workers'}
        if stable(previous) != stable(cfg):
            raise ValueError('run contract changed; choose a new output_dir')
    manifest = {'config': cfg, 'git_commit': _git_commit(), 'seeds': seeds,
                'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'python': platform.python_version(), 'torch': torch.__version__,
                'numpy': np.__version__, 'gate0_clean_exact': gate,
                'gate0_noise_support': noise_gate}
    _atomic_write_json(root / 'manifest.json', manifest)
    u_seeds = seeds[:5]
    jobs = [(m, s, cfg) for m in ('rl2_ppo_691k',) + DRQN_METHODS for s in seeds]
    jobs += [(m, s, cfg) for m in NOISE_METHODS for s in u_seeds]
    paths = {(m, s): p for m, s, p in _map(_fit, jobs, workers)}
    ev = [('p3', m, s, 0., 'full', cfg, paths) for m in P3_METHODS for s in seeds]
    ev += [('u4', m, s, d, 'full', cfg, paths) for d in cfg['d_values'] for m in U4_METHODS for s in u_seeds]
    ev += [('ablation', m, s, d, c, cfg, paths) for d in (0., .6)
           for m in ('noise_mt_drqn_aux_yr', 'exp1_drqn_aux_yr') for c in CHANNELS for s in u_seeds]
    records = _map(_evaluate, ev, workers)
    summary, tables = {}, {}
    p3 = {(m, s): (md, ar) for tr, m, s, d, c, md, ar in records if tr == 'p3'}
    method_rows, contrast_rows = [], []
    # Tiny/dev runs use their actual N without claiming production N=5/N=10.
    for n in sorted(set((min(5, len(seeds)), len(seeds)))):
        rows, arrays, agg = _aggregate(p3, P3_METHODS, seeds[:n])
        method_rows.extend(rows)
        pairs = [(a, b) for a in ('rl2_ppo_691k', 'drqn_aux_yr')
                 for b in DRQN_METHODS + ('arm_ucb', 'greedy', 'bayes_optimal') if a != b]
        contrast_rows.extend(_contrasts(arrays, pairs, cfg))
        summary[f'p3_n{n}'] = agg
    tables['p3_r3_n5_n10_methods'] = method_rows
    tables['p3_r3_n5_n10_contrasts'] = contrast_rows
    method_rows, contrast_rows, channel_rows = [], [], []
    for d in cfg['d_values']:
        rec = {(m, s): (md, ar) for tr, m, s, dv, c, md, ar in records if tr == 'u4' and dv == d}
        rows, arrays, agg = _aggregate(rec, U4_METHODS, u_seeds)
        method_rows.extend(dict(d=d, **r) for r in rows)
        pairs = [(a, b) for a in NOISE_METHODS for b in U4_METHODS if a != b]
        contrast_rows.extend(dict(d=d, **r) for r in _contrasts(arrays, pairs, cfg))
        summary[f'u4_d{d}'] = agg
    for d in (0., .6):
        for c in CHANNELS:
            methods = ('noise_mt_drqn_aux_yr', 'exp1_drqn_aux_yr')
            rec = {(m, s): (md, ar) for tr, m, s, dv, ch, md, ar in records
                   if tr == 'ablation' and dv == d and ch == c}
            rows, arrays, agg = _aggregate(rec, methods, u_seeds)
            # Long-format rows include method metrics plus paired between-training contrast.
            contrast = _contrasts(arrays, [methods], cfg)[0]
            for row in rows:
                method = row['method']
                full_mat = np.stack([next(ar['total_return'] for tr, m, ss, dv, ch, md, ar in records
                            if tr == 'ablation' and m == method and ss == seed
                            and dv == d and ch == 'full') for seed in u_seeds])
                intervention = arrays[method]['total_return']
                effect = hierarchical_paired_bootstrap(full_mat, intervention,
                    practical_threshold=cfg['delta_total'], n_boot=cfg['n_bootstrap'], seed=77003)
                effect.update(student_t_ci((full_mat - intervention).mean(axis=1)))
                channel_rows.append(dict(d=d, channel=c, **row,
                    **{'between_training_' + k: v for k, v in contrast.items()},
                    **{'full_minus_channel_' + k: v for k, v in effect.items()}))
    tables['u4_noise_matched_methods'] = method_rows
    tables['u4_noise_matched_contrasts'] = contrast_rows
    tables['u4_channel_ablation'] = channel_rows
    summary.update(config=cfg, git_commit=manifest['git_commit'], seeds=seeds)
    _atomic_write_json(root / 'summary.json', summary)
    for name, rows in tables.items():
        _write_csv(root / 'tables' / f'{name}.csv', rows)
    if cfg.get('results_dir'):
        target = Path(cfg['results_dir'])
        target.mkdir(parents=True, exist_ok=True)
        for name in ('manifest.json', 'summary.json'):
            shutil.copyfile(root / name, target / name)
        for name in tables:
            dest = target / 'tables' / f'{name}.csv'
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / 'tables' / f'{name}.csv', dest)
    return summary


def reward_only_gate(horizon):
    """Exact achievable plan ignoring y, valid for every d and the latent-d mixture.

    Try each X twice until +1 identifies the type, then commit. This is a VoI
    lower bound, not an exact noisy Oracle or proof of noisy opening necessity.
    """
    returns = []
    for found in range(4):
        rewards = []
        for candidate in range(found + 1):
            rewards.extend([-2., 1. if candidate == found else -2.])
        rewards.extend([1.] * max(0, horizon - len(rewards)))
        returns.append(sum(rewards[:horizon]))
    value = float(np.mean(returns))
    return {'kind': 'exact_reward_only_achievable_lower_bound', 'value': value,
            'blind_value': .2 * horizon, 'voi_lower_bound': value - .2 * horizon,
            'positive_voi_rate_lower_bound': float(value > .2 * horizon),
            'noisy_must_change_opening_rate': 'unverified',
            'scope': 'all corruption d; mixture d hidden per episode'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.workers is not None:
        cfg['workers'] = args.workers
    run_study(cfg)


if __name__ == '__main__':
    main()
