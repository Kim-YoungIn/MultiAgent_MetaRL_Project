"""Resumable Exp 3B seed expansion and balanced D-031 exposure contrasts.

Training delegates to the unchanged controls loop with a private globals dictionary;
only its environment constructor is specialized (no process-global monkey patch).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields
from datetime import datetime, timezone
from functools import partial, lru_cache
import json
from pathlib import Path
import platform
import shutil
import time
from types import FunctionType

import numpy as np
import torch

from mamrl import study_exp3b_controls as controls
from mamrl.envs.semantic_games import (
    VectorizedSemanticGameEnv, CANONICAL_TRAIN_FAMILIES, _TRAIN_PERMS,
    _TEST_PERMS, permute_payoff_matrix,
)
from mamrl.study_exp3b import _atomic_write_json, _write_csv, _git_commit, _sha256_file
from mamrl.eval.audit_v3 import hierarchical_paired_bootstrap

PAIR_A = ('stag_hunt', 'dilemma_tempt')
PAIR_B = ('chicken_anticoord', 'cyclic_rps')
ALL_FAMILIES = PAIR_A + PAIR_B
SUITES = ('in_dist', 'unseen_perm', 'unseen_params', 'unseen_family')
HEADLINE = {
    'equiv_aux_yr_n4_b1': dict(arch='equivariant', hidden_dim=32),
    'onehot_aux_yr_s128_aug': dict(arch='onehot', hidden_dim=128, augment=True),
    'equiv_aux_yr_masked': dict(arch='equivariant', hidden_dim=32, feedback='masked'),
    'equiv_prior_only': dict(arch='equivariant', hidden_dim=32, feedback='prior', aux_mode='none'),
}
FACTORIAL = {f'equiv_{group}_b{budget}': (families, budget)
             for group, families in [('n2_pairA', PAIR_A), ('n2_pairB', PAIR_B), ('n4', ALL_FAMILIES)]
             for budget in (1, 2)}


class FamilySubsetEnv(VectorizedSemanticGameEnv):
    """Training-only bank using the original training permutations and payoffs."""
    def __init__(self, *, families, **kwargs):
        if kwargs.get('eval_suite', 'in_dist') != 'in_dist':
            raise ValueError('Subset environment is training-only')
        self.families = tuple(families)
        if not self.families or len(set(self.families)) != len(self.families) or not set(self.families) <= set(ALL_FAMILIES):
            raise ValueError('Expected distinct canonical training families')
        super().__init__(**kwargs)
        r1 = np.stack([permute_payoff_matrix(CANONICAL_TRAIN_FAMILIES[f], p)
                       for f in self.families for p in _TRAIN_PERMS])
        self.r1_bank = r1
        self.r2_bank = r1.transpose(0, 2, 1).copy()
        self.max_step_welfare = (r1 + self.r2_bank).max(axis=(1, 2))
        self.n_rules = len(r1)
        self.bank = dict(r1=r1, r2=self.r2_bank, max_step_welfare=self.max_step_welfare,
                         n_rules=np.int64(self.n_rules))


@lru_cache(None)
def student_t_975(df):
    if df < 1:
        raise ValueError('At least two independent seeds required')
    return controls.student_t_975(df)


def train_subset(tc, families):
    fn = controls.train_semantic_meta_agent
    namespace = dict(fn.__globals__)
    namespace['VectorizedSemanticGameEnv'] = partial(FamilySubsetEnv, families=families)
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)(tc)


def _fit(job):
    torch.set_num_threads(1)
    fit = Path(job['fit_dir']); fit.mkdir(parents=True, exist_ok=True)
    checkpoint = fit / 'checkpoint.pt'
    tc = controls.SemanticTrainConfig(**job['tc'])
    expected = dict(config=job['tc'], families=list(job['families']), git_commit=_git_commit())
    receipt_path = fit / 'receipt.json'
    if checkpoint.exists() or receipt_path.exists():
        if not (checkpoint.exists() and receipt_path.exists() and (fit / 'train_curve.csv').exists()):
            raise RuntimeError(f'Incomplete fit requires inspection: {fit}')
        old = json.loads(receipt_path.read_text())
        if any(old.get(k) != v for k, v in expected.items()) or old['checkpoint_sha256'] != _sha256_file(checkpoint):
            raise ValueError(f'Incompatible resumed fit: {fit}')
        return str(checkpoint)
    started = time.perf_counter()
    source = Path(job['source']) if job.get('source') else None
    if source and source.is_file():
        payload = torch.load(source, map_location='cpu', weights_only=False)
        original = controls.SemanticTrainConfig(**payload['config'])
        if asdict(original) != asdict(tc):
            raise ValueError(f'Existing checkpoint config mismatch: {source}')
        if not (source.parent / 'train_curve.csv').is_file():
            raise ValueError(f'Missing source training curve: {source}')
        shutil.copyfile(source, checkpoint)
        shutil.copyfile(source.parent / 'train_curve.csv', fit / 'train_curve.csv')
        transitions = tc.n_iters * tc.batch_episodes * tc.horizon
        expected.update(source_checkpoint=str(source), source_sha256=_sha256_file(source))
    else:
        model, curve, transitions = train_subset(tc, job['families'])
        tmp = fit / 'checkpoint.pt.tmp'
        torch.save(dict(state_dict=model.state_dict(), config=asdict(tc)), tmp)
        tmp.replace(checkpoint)
        _write_csv(fit / 'train_curve.csv', curve)
    _atomic_write_json(receipt_path, dict(expected, seed=tc.seed,
        offline_train_transitions=transitions, wall_seconds=time.perf_counter()-started,
        checkpoint_sha256=_sha256_file(checkpoint)))
    return str(checkpoint)


def _jobs(cfg):
    jobs = {}; aliases = {}
    for name, condition in HEADLINE.items():
        for seed in cfg['seeds_n10']:
            jobs[name, seed] = (condition, ALL_FAMILIES, 1, name,
                cfg.get('existing_exp3b_dir', '') if name == 'equiv_aux_yr_n4_b1' else cfg.get('existing_controls_dir', ''))
    for name, (families, budget) in FACTORIAL.items():
        for seed in cfg['seeds_d031']:
            canonical = 'equiv_aux_yr_n4_b1' if name == 'equiv_n4_b1' else name
            aliases[name, seed] = canonical
            if (canonical, seed) in jobs:
                continue
            source_name = {'equiv_n2_pairA_b1': 'equiv_aux_yr_n2_b1', 'equiv_n4_b2': 'equiv_aux_yr_n4_b2',
                           'equiv_n4_b1': 'equiv_aux_yr_n4_b1'}.get(name, '')
            jobs[canonical, seed] = (dict(arch='equivariant', hidden_dim=32), families, budget,
                                     source_name, cfg.get('existing_exp3b_dir', '') if source_name else '')
    result = []
    valid_fields = {f.name for f in fields(controls.SemanticTrainConfig)} - {'seed'}
    base = {k: v for k, v in cfg.items() if k in valid_fields}
    for (name, seed), (condition, families, budget, source_name, root) in jobs.items():
        tc = controls.SemanticTrainConfig(**dict(base, **condition, seed=seed,
             n_sem_train=len(families), n_iters=cfg[f'n_iters_b{budget}']))
        result.append(dict(name=name, fit_dir=str(Path(cfg['output_dir'])/'fits'/f'{name}_seed{seed}'),
            tc=asdict(tc), families=families,
            source=str(Path(root)/'fits'/f'{source_name}_seed{seed}'/'checkpoint.pt') if root and seed in range(1001, 1006) else ''))
    return result, aliases


def load_policy(cfg, name, seed):
    # All resolved checkpoints live locally, including imported fits.
    return controls.load_policy(dict(cfg, existing_dir=cfg['output_dir']), name, seed)


def evaluate(p1, p2, suite, n, horizon, seed):
    env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite=suite, batch_size=n, horizon=horizon, seed=seed)
    # Full runs balance every rule exactly; tiny dev runs use a deterministic subset.
    ids = np.arange(n) % env.n_rules
    o1, o2 = env.reset(ids); p1.reset(n, seed+13); p2.reset(n, seed+29)
    a = np.zeros((n, horizon), dtype=int); b = a.copy()
    r = np.zeros((n, horizon)); s = r.copy()
    for t in range(horizon):
        a[:, t] = p1.act(o1, t); b[:, t] = p2.act(o2, t)
        o1, o2, r[:, t], s[:, t] = env.step(a[:, t], b[:, t])
    perms = _TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS
    roles = np.asarray(perms)[ids % len(perms)]
    ra = np.take_along_axis(roles, a, axis=1); rb = np.take_along_axis(roles, b, axis=1)
    family = ids // len(perms)
    valid = ~((family == 3) & (suite != 'unseen_family'))
    eq = ((ra == 1) & (rb == 1) & (family[:, None] < 2)) | (
        (((ra == 1) & (rb == 2)) | ((ra == 2) & (rb == 1))) & (family[:, None] == 2))
    if suite == 'unseen_family':
        eq = (ra == rb) & ((ra == 1) | (ra == 2))
    rep = a[:, 1:] == a[:, :-1]
    metrics = dict(mutual_eq_rate_late=float(eq[valid, 12:].mean()),
        trap_rate=float((ra[valid] == 3).mean()), rep_early=float(rep[:, :3].mean()),
        rep_late=float(rep[:, 11:].mean()), early_auc=float(r[:, :4].mean()))
    return metrics, dict(focal_return=r.sum(1), opponent_return=s.sum(1), welfare=(r+s).sum(1))


def contrast(a, b, cfg):
    result = hierarchical_paired_bootstrap(a, b, practical_threshold=cfg.get('delta_return', .3),
        n_boot=cfg.get('n_bootstrap', 10000), seed=88001)
    means = (a-b).mean(1); n = len(means)
    critical = student_t_975(n-1)
    half = critical * means.std(ddof=1) / np.sqrt(n)
    return dict(result, t_df=n-1, t_critical=critical, t_ci_low=float(means.mean()-half),
        t_ci_high=float(means.mean()+half), seeds_positive=int((means>1e-9).sum()),
        seeds_negative=int((means< -1e-9).sum()), seeds_tied=int((abs(means)<=1e-9).sum()))


def _track(cfg, names, seeds, aliases, factorial=False):
    rows = []; contrasts = []
    for si, suite in enumerate(SUITES):
        arrays = {}
        matchups = [('ucb_vs_ucb', 'ucb', 'ucb'), ('q_vs_q', 'q_learner', 'q_learner')]
        matchups += [(f'{name}__vs_{opp}', name, opp) for name in names for opp in ('ucb', 'q_learner', 'self_xseed')]
        for label, first, opponent in matchups:
            stats = []; values = []
            for i, seed in enumerate(seeds):
                second = first if opponent == 'self_xseed' else opponent
                seed2 = seeds[(i+1) % len(seeds)] if opponent == 'self_xseed' else seed
                p1 = load_policy(cfg, aliases.get((first, seed), first), seed)
                p2 = load_policy(cfg, aliases.get((second, seed2), second), seed2)
                m, v = evaluate(p1, p2, suite, cfg['n_eval_episodes'], cfg['horizon'],
                                cfg.get('eval_seed_base', 99000)+si*1000+seed*17)
                stats.append(m); values.append(v)
            arrays[label] = {key: np.stack([v[key] for v in values]) for key in values[0]}
            row = dict(suite=suite, matchup=label, n_seeds=len(seeds), n_episodes_per_seed=cfg['n_eval_episodes'])
            row.update({k: float(np.mean([m[k] for m in stats])) for k in stats[0]})
            for key, value in arrays[label].items():
                row.update({key+'_mean': float(value.mean()), key+'_median': float(np.median(value)),
                            key+'_iqr': float(np.percentile(value,75)-np.percentile(value,25))})
            reference = arrays['ucb_vs_ucb']['focal_return']
            diff = arrays[label]['focal_return']-reference
            row.update(win_rate_vs_ucb=float((diff>1e-9).mean()), tie_rate_vs_ucb=float((abs(diff)<=1e-9).mean()))
            rows.append(row)
        if factorial:
            A1,A2,B1,B2,N1,N2 = list(FACTORIAL)
            specs = [(f'{x}_minus_{y}', [x], [y]) for x,y in
                     [(A2,A1),(B2,B1),(N2,N1),(A1,B1),(A2,B2),(N2,A1),(N2,B1),(N1,A1),(N1,B1)]]
            specs += [(f'{x}_minus_avg_pairs_b1', [x], [A1,B1]) for x in (N2,N1)]
        else:
            primary = next(iter(HEADLINE))
            specs = [(primary+'_minus_'+other, [primary], [other]) for other in list(HEADLINE)[1:]+['ucb','q_learner']]
        for opponent in ('ucb', 'self_xseed'):
            for label, left, right in specs:
                for metric in ('focal_return', 'welfare'):
                    def value(group):
                        keys = [('ucb_vs_ucb' if x=='ucb' else 'q_vs_q' if x=='q_learner' else f'{x}__vs_{opponent}') for x in group]
                        return np.mean([arrays[k][metric] for k in keys], axis=0)
                    contrasts.append(dict(suite=suite, opponent=opponent, contrast=label, metric=metric,
                                          **contrast(value(left), value(right), cfg)))
    return rows, contrasts


def run_study(cfg):
    for key in ('seeds_n10', 'seeds_d031'):
        if len(cfg[key]) < 2 or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError('Need at least two distinct training seeds per track')
    if cfg['horizon'] < 13:
        raise ValueError('Late metrics require horizon >= 13')
    torch.set_num_threads(1)
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    jobs, aliases = _jobs(cfg)
    if cfg.get('results_dir'):
        result_manifest = Path(cfg['results_dir'])/'manifest.json'
        if result_manifest.exists():
            prior = json.loads(result_manifest.read_text())
            if prior['config'] != cfg or prior['git_commit'] != _git_commit():
                raise ValueError('Refusing to overwrite incompatible results manifest')
        elif Path(cfg['results_dir']).exists() and any(Path(cfg['results_dir']).iterdir()):
            raise ValueError('Refusing to overwrite results without a manifest')
    manifest = dict(config=cfg, git_commit=_git_commit(), python=platform.python_version(),
                    torch=torch.__version__, numpy=np.__version__, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    statistical_unit='training seed; cyclic self-play pairs share partner seeds',
                    dev_partial_rule_coverage=cfg['n_eval_episodes'] % 64 != 0)
    path = out/'manifest.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['config'] != cfg or old['git_commit'] != manifest['git_commit']:
            raise ValueError('Refusing to overwrite incompatible study manifest')
        manifest = old
    else:
        _atomic_write_json(path, manifest)
    workers = int(cfg.get('workers', 6))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_fit, j) for j in jobs]
            for future in as_completed(futures):
                print(f'[fit] {future.result()}', flush=True)
    else:
        for job in jobs:
            _fit(job)
    headline = _track(cfg, list(HEADLINE), cfg['seeds_n10'], {})
    factorial = _track(cfg, list(FACTORIAL), cfg['seeds_d031'], aliases, factorial=True)
    tables = dict(zip(('n10_headline_matchups','n10_headline_contrasts','d031_factorial_matchups','d031_factorial_contrasts'),
                      (*headline, *factorial)))
    manifest['checkpoints'] = {j['name']+'_seed'+str(j['tc']['seed']):
        json.loads((Path(j['fit_dir'])/'receipt.json').read_text()) for j in jobs}
    summary = dict(tables=tables, notes=[
        'D-031 pair identity is crossed with budget; n4 is the union reference, not a third independent subset.',
        'self_xseed intervals use focal seed blocks; cyclic partner reuse induces dependence.',
        'Distribution contrasts average pair baselines within each seed and episode before resampling.'])
    destinations = [out] + ([Path(cfg['results_dir'])] if cfg.get('results_dir') else [])
    for dest in destinations:
        _atomic_write_json(dest/'manifest.json', manifest)
        _atomic_write_json(dest/'summary.json', summary)
        for name, rows in tables.items():
            _write_csv(dest/'tables'/f'{name}.csv', rows)
    return tables


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/exp3b_d031_n10.json')
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.workers is not None:
        cfg['workers'] = args.workers
    run_study(cfg)


if __name__ == '__main__':
    main()
