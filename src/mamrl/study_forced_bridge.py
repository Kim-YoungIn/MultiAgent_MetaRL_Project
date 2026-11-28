"""Zero-retrain bridge diagnostics; no optimizer or fitting path exists here.

Private raw opponent symbols are distinct from consistent local observations.
Only the latter is a coordinate change. Equivariance is diagonal S4, and
pathwise invariance additionally needs physically coupled tie-breaking.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from functools import lru_cache
from fractions import Fraction
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from mamrl import study_forensic_audit as audit
from mamrl import study_exp3b_controls as controls
from mamrl.agents.equivariant_drqn import EquivariantRecurrentQNet, TOKEN_FEAT_DIM
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.agents.ppo_rl2 import RecurrentActorCritic
from mamrl.agents.baselines_v3 import NeuralRL2PolicyV3
from mamrl.study_exp2b import SymmetricRecurrentQNet, SymNeuralDRQNPolicy, SymUCBPolicy, SYM_OBS_DIM
from mamrl.envs.semantic_games import (
    CANONICAL_TRAIN_FAMILIES, CANONICAL_UNSEEN_FAMILY, _TEST_PERMS,
    VectorizedSemanticGameEnv,
)
from mamrl.envs.delayed_response import (
    VectorizedDelayedResponseEnv, build_response_table, build_focal_reward_table,
)
from mamrl.eval.exact_dp import ExactDelayedDP
from mamrl.study_p3_u4_r3 import corrupt_symbols

TABLES = ('exp3b_forced_symmetry_methods', 'exp3b_forced_symmetry_contrasts',
          'r3_forced_probe_methods', 'r3_forced_probe_contrasts',
          'similarity_lambda_sweep', 'similarity_lambda_contrasts')
SEM_METHODS = ('equiv_aux_yr_n4_b1', 'onehot_aux_yr_s128_aug')
SWEEP_METHODS = ('equiv_n2_pairA_b1',) + SEM_METHODS + ('ucb',)
CONDITIONS = ('baseline_shared_labels', 'forced_turn1_high_eq_cue',
              'stochastic_turn1_tiebreak', 'independent_partner_labels',
              'relabeled_partner_asymmetric_obs', 'shared_obs_asymmetric_seed')
R3_CONDITIONS = ('free_rollout', 'forced_oracle_probe_k4')


class Checkpoints:
    """Receipt-verified loads, cached models, and before/after weight/file checks."""
    def __init__(self, cfg):
        self.cfg, self.inventory, self.cache = cfg, {}, {}

    def load(self, kind, method, seed):
        if method == 'ucb':
            return SymUCBPolicy(beta=1.0)
        key = (kind, method, seed)
        if key in self.cache:
            return self.cache[key][0]
        root = self.cfg['semantic_fits_dir' if kind == 'semantic' else 'r3_fits_dir']
        name = method if kind == 'semantic' else 'R3_' + method
        path = Path(root) / f'{name}_seed{seed}' / 'checkpoint.pt'
        payload = audit.verified_payload(path, self.inventory)
        c = payload.get('config') if kind == 'semantic' else payload.get('trainer_config', payload.get('drqn_config'))
        if not c or c['seed'] != seed or c['horizon'] != 24:
            raise ValueError(f'checkpoint identity/horizon mismatch: {path}')
        if kind == 'semantic':
            expected = 'equivariant' if method.startswith('equiv') else 'onehot'
            if c['arch'] != expected or c.get('feedback', 'full') != 'full':
                raise ValueError(f'wrong semantic architecture/feedback: {path}')
            if expected == 'equivariant':
                net = EquivariantRecurrentQNet(TOKEN_FEAT_DIM, c['hidden_dim'], 4)
                policy = controls.ControlEquivariantPolicy(net, name=method, horizon=24)
            else:
                net = SymmetricRecurrentQNet(SYM_OBS_DIM, c['hidden_dim'], 4)
                policy = SymNeuralDRQNPolicy(net, name=method, variant='rl2', horizon=24)
        else:
            if c['regime'] != 'R3' or c['variant'] != 'rl2':
                raise ValueError(f'wrong R3 regime/feedback: {path}')
            if method == 'rl2_ppo_691k':
                net = RecurrentActorCritic(hidden_dim=c['hidden_dim'])
                policy = NeuralRL2PolicyV3(net, variant='rl2', horizon=24, deterministic=self.cfg.get('ppo_deterministic', False))
            else:
                net = RecurrentQNet(hidden_dim=c['hidden_dim'])
                policy = NeuralDRQNPolicyV3(net, name=method, variant='rl2', horizon=24)
        net.load_state_dict(payload['state_dict']); net.eval(); net.requires_grad_(False)
        fingerprint = audit.weights_digest(net)
        self.inventory[str(path)].update(method=method, seed=seed, weights_before=fingerprint)
        self.cache[key] = (policy, fingerprint, str(path))
        return policy

    def verify(self):
        for policy, before, path in self.cache.values():
            after = audit.weights_digest(policy.model)
            if before != after or audit.digest(path) != self.inventory[path]['sha256']:
                raise RuntimeError(f'frozen checkpoint changed: {path}')
            self.inventory[path].update(weights_after=after, frozen_verified=True)


def remap_obs(obs, physical_to_local):
    out = {k: v.copy() for k, v in obs.items()}
    for key in ('prev_self_action', 'prev_opp_action'):
        valid = out[key] >= 0
        out[key][valid] = physical_to_local[np.arange(len(valid))[valid], out[key][valid]]
    return out


@torch.no_grad()
def consistent_act(policy, physical_obs, step, local_to_physical):
    """Conjugate BOTH channels; physical RNG coupling preserves baseline ties.

    For the equivariant net compute token/hidden slots in fixed physical order.
    This is algebraically the local-coordinate recurrence conjugated by the
    permutation, and avoids floating reduction-order drift. No payoff is used.
    One-hot recurrence must actually consume local indices.
    """
    inverse = np.argsort(local_to_physical, axis=1)
    local_obs = remap_obs(physical_obs, inverse)
    if isinstance(policy.model, EquivariantRecurrentQNet):
        x = controls.encode_control_tokens(local_obs, horizon=24, step_t=step, feedback='full')
        x = np.take_along_axis(x, inverse[:, :, None], axis=1)
        q, policy._h = policy.model.step(torch.from_numpy(x), policy._h)
        scores = q.numpy() + policy._rng.uniform(0, 1e-7, size=q.shape)
        physical = scores.argmax(1)
        local = inverse[np.arange(len(physical)), physical]
    else:
        local = policy.act(local_obs, step)
    return local_to_physical[np.arange(len(local)), local]


def private_maps(n):
    """P2's role numbering is the next held-out permutation, always a derangement."""
    ids = np.arange(n) % 8
    roles1 = np.asarray(_TEST_PERMS)[ids]
    roles2 = np.asarray(_TEST_PERMS)[(ids + 1) % 8]
    inverse = np.argsort(roles1, axis=1)
    local_to_physical = np.take_along_axis(inverse, roles2, axis=1)
    if np.any(roles1 == roles2):
        raise AssertionError('private numbering must change every index role')
    return roles1, local_to_physical


def semantic_rollout(p, q, matrix, n, seed, condition='baseline_shared_labels'):
    if condition not in CONDITIONS:
        raise ValueError('unknown semantic condition')
    before = [audit.weights_digest(x.model) if hasattr(x, 'model') else None for x in (p, q)]
    env = VectorizedSemanticGameEnv(eval_suite='unseen_family', batch_size=n, horizon=24, seed=seed)
    roles, mapping = private_maps(n)
    env.r1_bank = np.stack([matrix[np.ix_(perm, perm)] for perm in _TEST_PERMS])
    env.r2_bank = env.r1_bank.transpose(0, 2, 1).copy()
    o1, o2 = env.reset(np.arange(n) % 8)
    p.reset(n, seed + 13); q.reset(n, seed + 29)
    rngs = [np.random.default_rng(seed + offset) for offset in (701, 709)]
    actions = np.empty((n, 24), int); opponents = actions.copy()
    rewards = np.empty((n, 24)); other_rewards = rewards.copy()
    inverse = np.argsort(mapping, axis=1); ids = np.arange(n)
    for t in range(24):
        a = p.act(o1, t)
        if condition == 'relabeled_partner_asymmetric_obs':
            b = consistent_act(q, o2, t, mapping)
        elif condition == 'independent_partner_labels':
            # Private local own index + RAW partner symbol: no shared semantics.
            local = {k: v.copy() for k, v in o2.items()}
            valid = local['prev_self_action'] >= 0
            local['prev_self_action'][valid] = inverse[ids[valid], local['prev_self_action'][valid]]
            b_local = q.act(local, t)
            b = mapping[ids, b_local]
            # P1 receives P2's raw private symbol on the next turn.
        else:
            b = q.act(o2, t)
        if condition == 'forced_turn1_high_eq_cue' and t == 0:
            a = (roles == 1).argmax(1); b = a.copy()
        if condition == 'stochastic_turn1_tiebreak' and t < 2:
            a, b = [np.where(rng.random(n) < .25, rng.integers(4, size=n), old)
                    for rng, old in zip(rngs, (a, b))]
        actions[:, t], opponents[:, t] = a, b
        o1, o2, rewards[:, t], other_rewards[:, t] = env.step(a, b)
        if condition == 'independent_partner_labels':
            o1['prev_opp_action'] = inverse[ids, b]
    for policy, fingerprint in zip((p, q), before):
        if fingerprint is not None and audit.weights_digest(policy.model) != fingerprint:
            raise RuntimeError('semantic policy weights changed')
    metrics, _ = audit.role_metrics(actions, opponents, rewards, other_rewards, roles)
    return metrics, dict(actions=actions, opponents=opponents, rewards=rewards, opp_rewards=other_rewards)


@lru_cache(None)
def oracle_prefix_table():
    dp = ExactDelayedDP('R3', 24)
    table = {}
    for t in range(4):
        for q in range(8):
            for mask in range(1, 16):
                values = dp.opening_q_values(24-t, q, mask)
                table[t, q, mask] = max(values, key=lambda a: (values[a], -a))
    return table


def update_posterior(post, q, a, y, reward, d):
    """Exact finite-type likelihood of the OBSERVED channel and real reward."""
    f = build_response_table('R3')[:, q].T
    likelihood = np.where(f == y[:, None], 1-d, d/3)
    rt = build_focal_reward_table()[q[:, None], a[:, None], f]
    updated = post * likelihood * np.isclose(rt, reward[:, None], atol=1e-9)
    den = updated.sum(1, keepdims=True)
    if np.any(den == 0):
        raise ValueError('impossible observed R3 history')
    return updated / den


def r3_rollout(policy, n, seed, d, condition):
    if condition not in R3_CONDITIONS:
        raise ValueError('unknown R3 condition')
    before = audit.weights_digest(policy.model)
    theta = np.tile(np.arange(4), n // 4)
    env = VectorizedDelayedResponseEnv('R3', n, 24, seed)
    obs = env.reset(theta=theta); policy.reset(n, seed + 13)
    rng = np.random.default_rng(seed + 503)
    post = np.full((n, 4), .25); q = np.zeros(n, int)
    aa = np.empty((n, 24), int); rr = np.empty((n, 24)); ro = rr.copy()
    table = oracle_prefix_table() if condition == R3_CONDITIONS[1] else None
    for t in range(24):
        # Always advance frozen recurrent state, including every forced turn.
        a = policy.act(obs, t)
        if t < 4 and table is not None:
            # Exact clean DP on clean posterior support. With noise, use tied MAP
            # support as a declared clean-DP projection, NOT noise-optimal DP.
            masks = ((post >= post.max(1, keepdims=True) - 1e-14) * (1 << np.arange(4))).sum(1)
            if d == 0:
                masks = ((post > 0) * (1 << np.arange(4))).sum(1)
            a = np.array([table[t, int(qq), int(m)] for qq, m in zip(q, masks)])
        obs, r, other, y_true = env.step(a)
        y = corrupt_symbols(y_true, d, rng) if d else y_true
        obs['prev_opp_action'] = y.copy()
        if t < 4:
            post = update_posterior(post, q, a, y, r, d)
        q = a.copy(); aa[:, t] = a; rr[:, t] = r; ro[:, t] = other
    identified = (post > 0).sum(1) == 1
    if d == 0 and table is not None and not identified.all():
        raise AssertionError('clean forced DP prefix did not identify all types')
    if audit.weights_digest(policy.model) != before:
        raise RuntimeError('R3 policy weights changed')
    metrics = dict(total_return=rr.sum(1), post_k4_return=rr[:, 4:].sum(1),
        post_k4_match_rate=(aa[:, 4:] == (theta + 4)[:, None]).mean(1),
        post_k4_safe_rate=(aa[:, 4:] == 0).mean(1),
        post_k4_wrong_exploit_rate=np.isclose(rr[:, 4:], -2).mean(1),
        k4_rule_id_rate=identified.astype(float), counterpart_return=ro.sum(1),
        early_auc=rr[:, :4].mean(1))
    return metrics, dict(actions=aa, rewards=rr, opp_rewards=ro, posterior=post)


def best_responses(matrix):
    return [set(np.flatnonzero(np.isclose(matrix[:, j], matrix[:, j].max(), rtol=0, atol=1e-12)))
            for j in range(4)]


def pure_nash(matrix):
    br = best_responses(matrix)
    # R2[i,j] = M[j,i]; P2's BR against i is br[i].
    return {(i, j) for i in range(4) for j in range(4) if i in br[j] and j in br[i]}


def nash_transitions(target):
    """Analytic rational crossing candidates, retaining only NE-set changes."""
    stag = CANONICAL_TRAIN_FAMILIES['stag_hunt']
    start = [[Fraction(str(x)) for x in row] for row in stag]
    delta = [[Fraction(str(target[i,j]))-start[i][j] for j in range(4)] for i in range(4)]
    candidates = {Fraction(0), Fraction(1)}
    for j in range(4):
        for i in range(4):
            for k in range(i):
                slope = delta[i][j]-delta[k][j]
                if slope:
                    root = (start[k][j]-start[i][j])/slope
                    if 0 < root < 1:
                        candidates.add(root)
    def ne(lam):
        matrix = [[start[i][j]+lam*delta[i][j] for j in range(4)] for i in range(4)]
        br = [{i for i in range(4) if matrix[i][j] == max(matrix[k][j] for k in range(4))} for j in range(4)]
        return sorted((i,j) for i in range(4) for j in range(4) if i in br[j] and j in br[i])
    roots = sorted(candidates); changes = []
    for index, root in enumerate(roots):
        at = ne(root)
        left = ne((roots[index-1]+root)/2) if index else at
        right = ne((root+roots[index+1])/2) if index+1 < len(roots) else at
        if left != at or right != at:
            changes.append(dict(lambda_exact=str(root), lambda_value=float(root),
                                pure_ne_before=left, pure_ne_at=at, pure_ne_after=right))
    return changes


def structural_metrics(matrix):
    stag = CANONICAL_TRAIN_FAMILIES['stag_hunt']
    ne, ref = pure_nash(matrix), pure_nash(stag)
    return dict(payoff_cosine_to_stag=float(np.vdot(matrix, stag) / (np.linalg.norm(matrix)*np.linalg.norm(stag))),
        pure_ne_overlap_with_stag=len(ne & ref) / len(ne | ref) if ne | ref else 1.,
        best_response_agreement_with_stag=float(np.mean([bool(x & y) for x, y in zip(best_responses(matrix), best_responses(stag))])),
        pure_nash_cells=json.dumps(sorted(ne)))


def aggregate(records):
    return {key: np.stack([row[key] for row in records]) for key in records[0]}


def method_row(values, primary, **labels):
    row = dict(labels, n_seeds=len(values[primary]))
    row.update({k: float(np.mean([audit.estimate(x) for x in v])) for k, v in values.items()})
    row[primary + '_median'] = float(np.median(values[primary]))
    row['t_ci_low'], row['t_ci_high'] = audit.interval(values[primary].mean(1))
    if primary == 'welfare':
        for key in ('welfare', 'focal', 'opp'):
            row[key + '_mean'] = row.pop(key)
        row['focal_median'] = float(np.median(values['focal']))
        row['opp_median'] = float(np.median(values['opp']))
    return row


def add_contrasts(tables, name, left, right, cfg, **labels):
    for key in left:
        tables[name].append(dict(labels, metric=key, **audit.contrast(left[key], right[key], cfg)))


def part_a(cfg, store, tables):
    arrays = {}
    seeds = cfg['seeds_a']
    for method in SEM_METHODS:
        for condition in CONDITIONS:
            records = []
            for i, seed in enumerate(seeds):
                p = store.load('semantic', method, seed)
                q = store.load('semantic', method, seeds[(i+1) % len(seeds)])
                m, _ = semantic_rollout(p, q, CANONICAL_UNSEEN_FAMILY['dual_eq_battle'],
                    cfg['n_eval_episodes'], cfg['semantic_eval_seed_base'] + 3000 + seed*17, condition)
                records.append(m)
            values = aggregate(records); arrays[method, condition] = values
            tables[TABLES[0]].append(method_row(values, 'welfare', method=method, condition=condition,
                matchup='equiv_vs_self_xseed' if method == SEM_METHODS[0] else 'onehot_s128_aug_vs_self_xseed'))
        baseline = arrays[method, CONDITIONS[0]]
        for condition in CONDITIONS[1:]:
            add_contrasts(tables, TABLES[1], arrays[method, condition], baseline, cfg,
                method=method, contrast=condition+' - baseline_shared_labels')
        for row in tables[TABLES[0]]:
            if row['method'] == method:
                delta = arrays[method, row['condition']]['focal'] - baseline['focal']
                row.update(win_rate_vs_baseline=float((delta > 1e-9).mean()), tie_rate_vs_baseline=float((abs(delta) <= 1e-9).mean()))
    for condition in CONDITIONS:
        add_contrasts(tables, TABLES[1], arrays[SEM_METHODS[0], condition], arrays[SEM_METHODS[1], condition], cfg,
            condition=condition, contrast='equiv - onehot')


def part_b(cfg, store, tables):
    tracks = [('clean', method, 0., cfg['seeds_a']) for method in ('rl2_ppo_691k', 'drqn_vanilla', 'drqn_aux_yr')]
    tracks += [('noise', method, d, cfg['seeds_bc']) for method in ('drqn_aux_yr', 'noise_mt_drqn_aux_yr') for d in cfg['d_values']]
    for track, method, d, seeds in tracks:
        arrays = {}
        for condition in R3_CONDITIONS:
            records = []
            for seed in seeds:
                policy = store.load('r3', method, seed)
                base = cfg['r3_eval_seed_base'] if track == 'clean' else cfg['noise_eval_seed_base'] + cfg['d_values'].index(d)*1000
                es = base + seed * (1009 if track == 'clean' else 17)
                metrics, _ = r3_rollout(policy, cfg['n_eval_episodes'], es, d, condition)
                records.append(metrics)
            values = aggregate(records); arrays[condition] = values
            tables[TABLES[2]].append(method_row(values, 'total_return', track=track, method=method, d=d, condition=condition))
        for row in tables[TABLES[2]]:
            if (row['track'], row['method'], row['d']) == (track, method, d):
                delta = arrays[row['condition']]['total_return'] - arrays[R3_CONDITIONS[0]]['total_return']
                row.update(win_rate_vs_free=float((delta > 1e-9).mean()), tie_rate_vs_free=float((abs(delta) <= 1e-9).mean()))
        add_contrasts(tables, TABLES[3], arrays[R3_CONDITIONS[1]], arrays[R3_CONDITIONS[0]], cfg,
            track=track, method=method, d=d, contrast='forced_oracle_probe_k4 - free_rollout')


def part_c(cfg, store, tables):
    seeds = cfg['seeds_bc']; stag = CANONICAL_TRAIN_FAMILIES['stag_hunt']
    for trajectory, target in [('stag_to_dual_eq', CANONICAL_UNSEEN_FAMILY['dual_eq_battle']),
                               ('stag_to_chicken', CANONICAL_TRAIN_FAMILIES['chicken_anticoord'])]:
        for lam in cfg['lambda_values']:
            matrix = (1-lam)*stag + lam*target
            for partner in ('ucb', 'self_xseed'):
                arrays = {}
                for method in SWEEP_METHODS:
                    records = []
                    for i, seed in enumerate(seeds):
                        p = store.load('semantic', method, seed)
                        q = store.load('semantic', method if partner == 'self_xseed' else 'ucb',
                                       seeds[(i+1) % len(seeds)] if partner == 'self_xseed' else seed)
                        values, trace = semantic_rollout(p, q, matrix, cfg['n_eval_episodes'], cfg['semantic_eval_seed_base']+seed*17)
                        # Dual-eq role endpoints do not describe arbitrary interpolated games.
                        records.append({k: values[k] for k in ('welfare', 'focal', 'opp', 'early_auc')})
                    arrays[method] = aggregate(records)
                    tables[TABLES[4]].append(method_row(arrays[method], 'welfare', trajectory=trajectory,
                        lambda_value=lam, partner=partner, method='ucb_vs_ucb' if method == 'ucb' else method,
                        **structural_metrics(matrix)))
                for row in tables[TABLES[4]]:
                    if (row['trajectory'], row['lambda_value'], row['partner']) == (trajectory, lam, partner):
                        method = 'ucb' if row['method'] == 'ucb_vs_ucb' else row['method']
                        delta = arrays[method]['focal']-arrays['ucb']['focal']
                        row.update(win_rate_vs_ucb=float((delta > 1e-9).mean()), tie_rate_vs_ucb=float((abs(delta) <= 1e-9).mean()))
                for other in (SEM_METHODS[1], SWEEP_METHODS[0]):
                    add_contrasts(tables, TABLES[5], arrays[SEM_METHODS[0]], arrays[other], cfg,
                        trajectory=trajectory, lambda_value=lam, partner=partner, contrast=SEM_METHODS[0]+' - '+other)


def validate(cfg):
    for key in ('seeds_a', 'seeds_bc'):
        if len(cfg[key]) < 2 or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError('need >=2 distinct training seeds')
    if not set(cfg['seeds_bc']) <= set(cfg['seeds_a']):
        raise ValueError('five-seed track must be a subset of the headline track')
    if cfg['n_eval_episodes'] < 8 or cfg['n_eval_episodes'] % 8:
        raise ValueError('episodes must balance all eight held-out permutations and four types')
    if cfg['n_bootstrap'] < 1 or cfg['d_values'] != [0., .3, .6]:
        raise ValueError('invalid bootstrap/noise grid')
    if not cfg['lambda_values'] or any(not 0 <= x <= 1 for x in cfg['lambda_values']):
        raise ValueError('invalid interpolation grid')
    if cfg.get('horizon', 24) != 24:
        raise ValueError('bridge requires T=24')


def run_study(config):
    cfg = dict(config); validate(cfg)
    out = Path(cfg['results_dir'])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('results_dir already populated; choose a fresh destination')
    torch.set_num_threads(1)
    store = Checkpoints(cfg); tables = {name: [] for name in TABLES}
    # Verify every required checkpoint before any evaluation.
    for method in SWEEP_METHODS[:-1]:
        for seed in cfg['seeds_a'] if method in SEM_METHODS else cfg['seeds_bc']:
            store.load('semantic', method, seed)
    for method in ('rl2_ppo_691k', 'drqn_vanilla', 'drqn_aux_yr', 'noise_mt_drqn_aux_yr'):
        for seed in cfg['seeds_bc'] if method.startswith('noise') else cfg['seeds_a']:
            store.load('r3', method, seed)
    for part in (part_a, part_b, part_c):
        part(cfg, store, tables)
    store.verify()
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False).stdout.strip()
    notes = [
        'Forced prefixes are diagnostic Forced-Observation Utilization Probes; OOD-prefix caveats apply, especially PPO. No causal in-distribution exploitation claim.',
        'At d=0 the forced R3 controller is exact adaptive Bayes DP; d>0 uses that clean DP on tied MAP posterior support, not a noise-optimal policy. All controllers see only noisy public feedback and rewards, never theta or clean symbols.',
        'R3 rule ID uses exact noisy-symbol/reward likelihood conditional on imposed actions; injected actions are treated as interventions, not additional evidence.',
        'Equivariance is diagonal S4 only. Raw independent symbols change observation semantics; consistent local remapping is a coordinate control with both channels converted.',
        'Consistent-remapping equivariant recurrence uses physical slot computation order and physical coupled random tie-breaks. Pathwise invariance does not follow from independent RNG labels.',
        'shared_obs_asymmetric_seed reproduces the cyclic cross-seed baseline as an explicit control.',
        'Seed CIs for self-xseed rings are descriptive: partner checkpoint reuse induces dependence.',
        'Equilibrium switches include departures/reentries after first high/low equilibrium. Time to first equilibrium is conditional on reaching; never-reached rate is also reported.',
        'Early semantic window is turns 1..8, late 9..24; lambda sweep uses focal early AUC 1..8. lambda=0 shares stag payoffs but uses held-out permutations.',
    ]
    manifest = dict(config=cfg, git_commit=git, utc=datetime.now(timezone.utc).isoformat(),
        zero_retrain=True, offline_train_transitions=0, checkpoints=store.inventory,
        frozen_weights_verified=True, implementation_sha256=audit.digest(__file__),
        nash_transitions={name: nash_transitions(target) for name, target in
            [('stag_to_dual_eq', CANONICAL_UNSEEN_FAMILY['dual_eq_battle']),
             ('stag_to_chicken', CANONICAL_TRAIN_FAMILIES['chicken_anticoord'])]},
        numpy_version=np.__version__, torch_version=str(torch.__version__), notes=notes)
    # No output is written until evaluation and integrity verification succeed.
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('destination populated during evaluation')
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row))
        buf = io.StringIO(); writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader(); writer.writerows([audit.clean_json(row) for row in rows])
        audit.atomic_text(out/'tables'/f'{name}.csv', buf.getvalue())
    audit.atomic_text(out/'summary.json', json.dumps(audit.clean_json(dict(tables=tables, notes=notes)), indent=2, allow_nan=False))
    audit.atomic_text(out/'manifest.json', json.dumps(audit.clean_json(manifest), indent=2, allow_nan=False))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/forced_bridge.json')
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()))


if __name__ == '__main__':
    main()
