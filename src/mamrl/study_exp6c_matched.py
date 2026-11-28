"""U2 matched online-learner training and held-out Expected SARSA transfer."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from mamrl.envs.ordinal_games import VectorizedOrdinalGameEnv
from mamrl.study_exp6_ordinal import (
    OnlinePartner, OrdinalAuxDRQN, PublicEncoder, SINGLE, feedback_variant,
    recurrent_double_dqn_targets, gate0, evaluate as ordinal_evaluate,
    _solver, _clear_dp, _json, _csv, _sha, _stats, _contrast,
    hierarchical_paired_bootstrap,
)

TRAIN_PARTNERS = ('q_alpha0.1', 'q_alpha0.3', 'q_alpha0.5', 'arm_ucb')
METHODS = ('mt_drqn_vanilla', 'mt_drqn_aux_yr', 'mt_drqn_aux_yr_masked',
           'mt_drqn_prior_only')
MEMORY_METHODS = METHODS[:2]
BASELINES = ('fixed_dp_fallback', 'arm_ucb', 'greedy')
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/exp6c_matched.json'


class ExpectedSarsaPartner(OnlinePartner):
    """Four-action softmax Expected SARSA; state is previous focal action.

    Unlike the inherited Q partner's binary F1 action support, this explicitly
    held-out algorithm has all four actions in both families, per the task brief.
    Only public counterpart reward enters the update; no terminal override is
    applied, matching the existing continuing online-Q partner convention.
    """
    def __init__(self, family, n, seed):
        super().__init__(family, n, 'expected_sarsa', seed, alpha=.25, gamma=.75)
        self.k = 4
        self.q = np.zeros((n, 4, 4))
        self.counts = np.zeros((n, 4), dtype=int)
        self.means = np.zeros((n, 4))
        self.temp = .45

    def probabilities(self, prev_x):
        logits = self.q[np.arange(self.n), prev_x] / self.temp
        p = np.exp(logits - logits.max(-1, keepdims=True))
        return p / p.sum(-1, keepdims=True)

    def act(self, prev_x):
        p = self.probabilities(prev_x)
        return (self.rng.random(self.n)[:, None] > p.cumsum(-1)).sum(-1).clip(0, 3)

    def update(self, prev_x, y, partner_reward, next_x):
        ids = np.arange(self.n)
        expected = (self.probabilities(next_x) * self.q[ids, next_x]).sum(-1)
        old = self.q[ids, prev_x, y]
        self.q[ids, prev_x, y] += self.alpha * (partner_reward + self.gamma * expected - old)


def make_partner(cfg, family, n, label, seed):
    if label == 'expected_sarsa':
        return ExpectedSarsaPartner(family, n, seed)
    if label not in TRAIN_PARTNERS:
        raise ValueError(f'unknown partner: {label}')
    return OnlinePartner(family, n, 'ucb' if label == 'arm_ucb' else 'q', seed,
                         .3 if label == 'arm_ucb' else float(label.split('alpha')[1]),
                         cfg['partner_epsilon'], cfg['partner_gamma'])


def collect(model, family, cfg, rng, epsilon, variant):
    """Independently draw one uniform ID partner per episode, never SARSA."""
    n, horizon = cfg['batch_episodes'], cfg['horizon']
    choices = rng.integers(len(TRAIN_PARTNERS), size=n)
    env = VectorizedOrdinalGameEnv(family, n, horizon, int(rng.integers(2**31)))
    obs = env.reset()
    groups = []
    for index, label in enumerate(TRAIN_PARTNERS):
        ids = np.flatnonzero(choices == index)
        if len(ids):
            groups.append((ids, make_partner(cfg, family, len(ids), label, int(rng.integers(2**31)))))
    encoder = PublicEncoder(horizon, variant, cfg['mask_k'])
    hidden = None
    xs, actions, ys, rewards = [], [], [], []
    with torch.no_grad():
        for _ in range(horizon):
            x = encoder(obs); xs.append(x)
            q, hidden, _ = model.step(torch.from_numpy(x), hidden)
            a = np.where(rng.random(n) < epsilon, rng.integers(4, size=n), q.argmax(-1).numpy())
            prev = env.prev_x.copy()
            y = np.empty(n, dtype=int)
            for ids, partner in groups:
                y[ids] = partner.act(prev[ids])
            obs, r, ro, y = env.step(a, y)
            for ids, partner in groups:
                partner.update(prev[ids], y[ids], ro[ids], a[ids])
            actions.append(a); ys.append(y); rewards.append(r)
        xs.append(encoder(obs))
    batch = (np.stack(xs, 1), np.stack(actions, 1), np.stack(ys, 1),
             np.stack(rewards, 1).astype('float32'))
    return batch, np.bincount(choices, minlength=len(TRAIN_PARTNERS))


def train_agent(cfg, family, method, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = OrdinalAuxDRQN(); target = deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    replay, curve = [], []
    variant = feedback_variant(method)
    partner_counts = np.zeros(len(TRAIN_PARTNERS), dtype=int)
    for it in range(cfg['n_iters']):
        eps = max(cfg['eps_end'], cfg['eps_start'] * (1 - it / max(1, cfg['n_iters'] - 1)))
        batch, counts = collect(model, family, cfg, rng, eps, variant)
        partner_counts += counts
        replay.append(batch); replay = replay[-cfg['replay_batches']:]
        pool = [np.concatenate([b[k] for b in replay]) for k in range(4)]
        for step in range(cfg['grad_steps_per_iter']):
            idx = rng.integers(len(pool[0]), size=cfg['minibatch_episodes'])
            x, a, y, r = [torch.from_numpy(p[idx]) for p in pool]
            q, h = model(x)
            dones = torch.zeros_like(r); dones[:, -1] = 1
            targets = recurrent_double_dqn_targets(q, target, x, r, cfg['gamma'], dones)
            td = F.smooth_l1_loss(q[:, :-1].gather(-1, a[..., None]).squeeze(-1), targets)
            aux_loss = torch.zeros(())
            if method in ('mt_drqn_aux_yr', 'mt_drqn_aux_yr_masked'):
                aux = model.auxiliary_losses(h, a, y, r)
                visible = torch.ones_like(r)
                if variant == 'masked': visible[:, :cfg['mask_k']] = 0
                aux_loss = ((aux[0] + aux[1]) * visible).mean() / 2
            loss = td + cfg['aux_weight'] * aux_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'])
            opt.step()
            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()):
                    tp.lerp_(p, cfg['polyak_tau'])
            curve.append(dict(iteration=it + 1, gradient_step=step + 1,
                offline_train_transitions=(it + 1) * cfg['batch_episodes'] * cfg['horizon'],
                mean_return=float(batch[3].sum(1).mean()), median_return=float(np.median(batch[3].sum(1))),
                td_loss=float(td.detach()), aux_loss=float(aux_loss.detach()), loss=float(loss.detach())))
    return model.eval(), curve, dict(training_partner_episode_counts=dict(zip(TRAIN_PARTNERS, map(int, partner_counts))),
        offline_train_transitions=cfg['n_iters'] * cfg['batch_episodes'] * cfg['horizon'])


def _fit_path(cfg, family, method, seed):
    return Path(cfg['output_dir']) / 'fits' / f'exp6c_{family}_{method}_seed{seed}'


def _load(path, family, method, seed):
    receipt = json.loads((path / 'receipt.json').read_text())
    if receipt['checkpoint_sha256'] != _sha(path / 'checkpoint.pt'):
        raise ValueError(f'checkpoint hash mismatch: {path}')
    payload = torch.load(path / 'checkpoint.pt', weights_only=True, map_location='cpu')
    if (payload['family'], payload['method'], payload['seed']) != (family, method, seed):
        raise ValueError('checkpoint identity mismatch')
    model = OrdinalAuxDRQN(); model.load_state_dict(payload['state_dict'])
    return model.eval()


def _fit(job):
    cfg, family, method, seed, commit = job
    torch.set_num_threads(1)
    path = _fit_path(cfg, family, method, seed)
    if (path / 'receipt.json').exists():
        _load(path, family, method, seed)
        if _sha(path / 'train_curve.csv') != json.loads((path / 'receipt.json').read_text())['train_curve_sha256']:
            raise ValueError('train curve hash mismatch')
        return
    start = time.monotonic()
    model, curve, metrics = train_agent(cfg, family, method, seed)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / 'checkpoint.pt.tmp'
    torch.save(dict(state_dict=model.state_dict(), family=family, method=method,
                    seed=seed, config=cfg, git_commit=commit), tmp)
    tmp.replace(path / 'checkpoint.pt')
    _csv(path / 'train_curve.csv', curve)
    _json(path / 'receipt.json', dict(seed=seed, config=cfg, git_commit=commit,
        family=family, method=method, wall_seconds=time.monotonic() - start,
        checkpoint_sha256=_sha(path / 'checkpoint.pt'), train_curve_sha256=_sha(path / 'train_curve.csv'), **metrics))


def evaluate(cfg, family, method, seed, label, mode='continuous', model=None, observer=None):
    """Reuse ordinal evaluation verbatim for all ID partners, including DP fallback.

    The unseen rollout mirrors that protocol with the new partner factory. An
    optional observer exposes pre-action reset state to focused contract tests.
    """
    arm = method.removeprefix('mt_').removeprefix('zs_')
    if label in TRAIN_PARTNERS and observer is None:
        partner = dict(label=label, kind='ucb' if label == 'arm_ucb' else 'q',
                       alpha=.3 if label == 'arm_ucb' else float(label.split('alpha')[1]))
        return ordinal_evaluate(cfg, family, arm, seed, cfg['horizon'], mode, model, partner)
    n, horizon = cfg['n_eval_episodes'], cfg['horizon']
    eval_seed = cfg['eval_seed_base'] + seed
    rng = np.random.default_rng(eval_seed)
    env = VectorizedOrdinalGameEnv(family, n, horizon, eval_seed)
    obs = env.reset(); snap = env.snapshot_partner_state()
    online = make_partner(cfg, family, n, label, eval_seed + 77)
    osnap = online.snapshot()
    d = _solver(family, horizon, cfg['mask_k'] if mode == 'restored' else None) if arm == 'fixed_dp_fallback' else None
    beliefs = [d.initial for _ in range(n)] if d else None
    encoder = PublicEncoder(horizon, feedback_variant(arm), cfg['mask_k'])
    counts = np.zeros((n, 4), int); means = np.zeros((n, 4)); ids = np.arange(n)
    hidden = None
    rs, ros, actions = [], [], []
    try:
        with torch.no_grad():
            for t in range(horizon):
                restored = mode == 'restored' and t == cfg['mask_k']
                if restored:
                    env.restore_partner_state(snap); online.restore(osnap)
                    if d: beliefs = [d.reset(b, t) if b else b for b in beliefs]
                x = encoder(obs, restored)
                if observer is not None: observer(t, online, x)
                if model is not None:
                    if mode == 'eval_reset_mem': hidden = None
                    q, hidden, _ = model.step(torch.from_numpy(x), hidden)
                    a = q.argmax(-1).numpy()
                elif d:
                    a = np.empty(n, int)
                    for i, b in enumerate(beliefs):
                        if b:
                            vals = d.q_values(b, horizon - t); a[i] = vals.index(max(vals))
                        else:
                            a[i] = rng.integers(4) if rng.random() < cfg['fallback_epsilon'] else means[i].argmax()
                else:
                    score = means.copy()
                    if arm == 'arm_ucb': score += np.sqrt(2 * np.log(t + 1) / np.maximum(counts, 1))
                    a = np.where(counts == 0, np.inf, score).argmax(-1)
                prev = env.prev_x.copy()
                obs, r, ro, y = env.step(a, online.act(prev))
                online.update(prev, y, ro, a)
                counts[ids, a] += 1; means[ids, a] += (r - means[ids, a]) / counts[ids, a]
                if d:
                    beliefs = [tuple(d.step(b, int(a[i])).get(int(y[i]), ())) if b else b
                               for i, b in enumerate(beliefs)]
                rs.append(r); ros.append(ro); actions.append(a)
    finally:
        _clear_dp()
    r = np.stack(rs, 1); a = np.stack(actions, 1)
    repeats = a[:, 1:] == a[:, :-1]
    return dict(totals=r.sum(1), metrics=dict(opp_return=float(np.stack(ros, 1).sum(1).mean()),
        early_auc_1_8=float(r[:, :8].mean()), rep_early_1_8=float(repeats[:, :7].mean()),
        rep_late_25_48=float(repeats[:, 24:47].mean())))


def _summarize(cfg, family, label, deployment, bundles):
    arrays = {m: np.stack([b['totals'] for b in bb]) for m, bb in bundles.items()}
    rows = []
    for method, values in arrays.items():
        interval = hierarchical_paired_bootstrap(values, np.zeros_like(values), practical_threshold=cfg['delta_return'],
            n_boot=cfg['n_bootstrap'], seed=cfg['bootstrap_seed'])
        row = dict(family=family, partner=label, method=method, horizon=cfg['horizon'], deployment=deployment,
                   **_stats(values), boot_ci_low=interval['ci_low'], boot_ci_high=interval['ci_high'],
                   role='misspecified_diagnostic' if method == 'fixed_dp_fallback' else 'unprivileged')
        row.update({key: float(np.mean([b['metrics'][key] for b in bundles[method]]))
                    for key in bundles[method][0]['metrics']})
        # Memory-reset rows retain the same paired continuous arm-UCB episodes.
        diff = values - arrays['arm_ucb']
        row.update(win_rate_vs_arm_ucb=float((diff > 1e-9).mean()), tie_rate_vs_arm_ucb=float((abs(diff) <= 1e-9).mean()))
        rows.append(row)
    pairs = [(m, 'arm_ucb') for m in arrays if m != 'arm_ucb']
    pairs += [('mt_drqn_aux_yr', m) for m in ('fixed_dp_fallback', 'mt_drqn_vanilla',
              'mt_drqn_aux_yr_masked', 'mt_drqn_prior_only', 'zs_drqn_aux_yr') if m in arrays]
    contrasts = [_contrast(cfg, arrays[a], arrays[b], dict(family=family, partner=label, horizon=cfg['horizon'],
        deployment=deployment, contrast=a + '_minus_' + b)) for a, b in dict.fromkeys(pairs) if a in arrays and b in arrays]
    return rows, contrasts, arrays


def _evaluation(cfg, models, zs_models):
    tables = {f'u2_{kind}_{table}.csv': [] for kind in ('matched', 'unseen_sarsa') for table in ('methods', 'contrasts')}
    for family in cfg['families']:
        collected = {}
        for label in (*TRAIN_PARTNERS, 'expected_sarsa'):
            collected[label] = {}
            for mode in ('continuous', 'restored', 'eval_reset_mem'):
                methods = list(METHODS if mode != 'eval_reset_mem' else MEMORY_METHODS) + list(BASELINES)
                if family in zs_models and mode != 'eval_reset_mem': methods.append('zs_drqn_aux_yr')
                bundles = {}
                for method in methods:
                    # Baselines for memory-reset controls use continuous deployment.
                    effective_mode = 'continuous' if mode == 'eval_reset_mem' and method in BASELINES else mode
                    bundles[method] = [evaluate(cfg, family, method, seed, label, effective_mode,
                        (zs_models[family][seed] if method == 'zs_drqn_aux_yr' else
                         models.get((family, method, seed)))) for seed in cfg['seeds']]
                collected[label][mode] = bundles
        # Average aligned episodes across partner strata before bootstrapping.
        # Shared random numbers couple episode i across partners: keep that cluster
        # intact instead of counting four correlated episodes as independent draws.
        collected['in_dist_avg'] = {}
        for mode in ('continuous', 'restored', 'eval_reset_mem'):
            collected['in_dist_avg'][mode] = {}
            for method in collected[TRAIN_PARTNERS[0]][mode]:
                bb = [collected[p][mode][method] for p in TRAIN_PARTNERS]
                collected['in_dist_avg'][mode][method] = [dict(
                    totals=np.stack([b[i]['totals'] for b in bb]).mean(0),
                    metrics={k: float(np.mean([b[i]['metrics'][k] for b in bb])) for k in bb[0][i]['metrics']})
                    for i in range(len(cfg['seeds']))]
        for label, modes in collected.items():
            kind = 'unseen_sarsa' if label == 'expected_sarsa' else 'matched'
            arrays = {}
            for mode, bundles in modes.items():
                rows, contrasts, arrays[mode] = _summarize(cfg, family, label, mode, bundles)
                if mode == 'eval_reset_mem': rows = [r for r in rows if r['method'] in MEMORY_METHODS]
                tables[f'u2_{kind}_methods.csv'] += rows
                tables[f'u2_{kind}_contrasts.csv'] += contrasts
            for method in MEMORY_METHODS:
                for other in ('restored', 'eval_reset_mem'):
                    tables[f'u2_{kind}_contrasts.csv'].append(_contrast(cfg, arrays['continuous'][method], arrays[other][method],
                        dict(family=family, partner=label, horizon=cfg['horizon'], deployment='continuous_vs_' + other, contrast=method)))
    return tables


def run_study(config, resume=False):
    cfg = json.loads(DEFAULT_CONFIG.read_text()); cfg.update(config)
    for key in ('workers', 'n_iters', 'batch_episodes', 'minibatch_episodes', 'n_eval_episodes',
                'n_bootstrap', 'grad_steps_per_iter', 'replay_batches'):
        if cfg[key] < 1: raise ValueError(f'{key} must be positive')
    if cfg['horizon'] != 48 or cfg['mask_k'] != 8:
        raise ValueError('U2 contract requires horizon=48 and mask_k=8')
    if not cfg['families'] or not set(cfg['families']) <= set(SINGLE) or len(set(cfg['families'])) != len(cfg['families']):
        raise ValueError('unique F1/F3 families required')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']): raise ValueError('unique seeds required')
    if set(cfg['seeds']) & {cfg['eval_seed_base'] + s for s in cfg['seeds']}: raise ValueError('train/eval overlap')
    out = Path(cfg['output_dir'])
    roots = list(dict.fromkeys([out.resolve()] + ([Path(cfg['results_dir']).resolve()] if cfg['results_dir'] else [])))
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    canonical = {k: v for k, v in cfg.items() if k not in ('workers', 'output_dir', 'results_dir')}
    fingerprint = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    source_sha = _sha(__file__)
    deps = {name: _sha(Path(__file__).parent / name) for name in
            ('study_exp6_ordinal.py', 'envs/ordinal_games.py', 'eval/automaton_dp.py', 'eval/audit_v3.py')}
    # Discover optional checkpoints before fitting; hash availability into resume identity.
    zs_paths, zs_models = {}, {}
    for family in cfg['families']:
        paths = {seed: Path(cfg['transfer_dir']) / 'fits' / f'exp6a_{family}_drqn_aux_yr_seed{seed}' / 'checkpoint.pt'
                 for seed in cfg['seeds']}
        if all(p.exists() for p in paths.values()):
            zs_models[family] = {}
            for seed, path in paths.items():
                payload = torch.load(path, map_location='cpu', weights_only=True)
                if payload['arm'] != 'drqn_aux_yr' or payload['seed'] != seed:
                    raise ValueError('zero-shot checkpoint identity mismatch')
                receipt = json.loads((path.parent / 'receipt.json').read_text())
                if receipt['checkpoint_sha256'] != _sha(path): raise ValueError('zero-shot checkpoint hash mismatch')
                model = OrdinalAuxDRQN(); model.load_state_dict(payload['state_dict'])
                zs_models[family][seed] = model.eval()
                zs_paths[f'{family}_{seed}'] = dict(path=str(path), sha256=_sha(path))
    identity = dict(config_sha256=fingerprint, git_commit=commit, source_sha256=source_sha,
                    dependency_sha256=deps, transfer_checkpoints=zs_paths)
    for root in roots:
        if root.exists() and any(root.iterdir()):
            if not resume: raise FileExistsError(f'nonempty output: {root}; use --resume')
            if not (root / 'manifest.json').exists(): raise ValueError('nonempty output without manifest')
            old = json.loads((root / 'manifest.json').read_text())
            if any(old.get(k) != v for k, v in identity.items()):
                raise ValueError('resume requires identical config, commit, source and transfer checkpoints')
    torch.set_num_threads(1)
    # Fixed-automaton Gate 0 is diagnostic only: no exact online-learner oracle claim.
    verified = [gate0(f, cfg['horizon']) for f in cfg['families']]
    manifest = dict(**identity, config=cfg, seeds=cfg['seeds'], gate0=verified,
        timestamp_utc=datetime.now(timezone.utc).isoformat(), torch=str(torch.__version__), numpy=np.__version__,
        training_partners=list(TRAIN_PARTNERS), unseen_partner='expected_sarsa',
        zero_shot_skipped_families=[f for f in cfg['families'] if f not in zs_models],
        definitions=dict(gate0='fixed-type diagnostic; not an online-learning ceiling',
            expected_sarsa='alpha=.25, gamma=.75, temp=.45; four actions; state=previous focal action',
            restored='restore initial learner, RNG and environment state before turn 9; retain focal memory/history; visible reset bit',
            in_dist_avg='equal-partner mean per aligned episode within seed; median/IQR describe partner-averaged returns; bootstrap retains cross-partner episode clusters',
            early_auc_1_8='mean reward over turns 1..8', total_return='mean episode total including all exploration cost'))
    for root in roots: _json(root / 'manifest.json', manifest)
    jobs = [(cfg, f, m, s, commit) for f in cfg['families'] for m in METHODS for s in cfg['seeds']]
    if cfg['workers'] > 1:
        with ProcessPoolExecutor(max_workers=cfg['workers'], mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(_fit, jobs))
    else:
        for job in jobs: _fit(job)
    models = {(f, m, s): _load(_fit_path(cfg, f, m, s), f, m, s)
              for f in cfg['families'] for m in METHODS for s in cfg['seeds']}
    tables = _evaluation(cfg, models, zs_models)
    for root in roots:
        for name, rows in tables.items(): _csv(root / 'tables' / name, rows)
        _json(root / 'summary.json', dict(config=cfg, git_commit=commit, seeds=cfg['seeds'], tables=tables))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.workers is not None: cfg['workers'] = args.workers
    run_study(cfg, resume=args.resume)


if __name__ == '__main__':
    main()
