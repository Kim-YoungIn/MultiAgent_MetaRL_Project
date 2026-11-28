"""Review audits: native public-history replay, frozen trajectories, VoI and shared data.

A/B/C never fit. D fits fresh offline models on one immutable public buffer.
Cross-policy replay is a secondary distribution-shift diagnostic, not a causal
mixed-prefix-neutral-exploiter experiment. No checkpoint fallback or retraining.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from mamrl import study_forensic_audit as audit
from mamrl import study_exp6_ordinal as ordinal
from mamrl import study_exp6c_matched as matched
from mamrl import study_exp4_multibarrier as mb
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.agents.ppo_rl2 import RecurrentActorCritic
from mamrl.agents.baselines_v3 import NeuralRL2PolicyV3, BayesOptimalPolicyV3
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv, build_response_table
from mamrl.envs.ordinal_games import VectorizedOrdinalGameEnv
from mamrl.envs.multi_barrier import build_mb_focal_reward_table, build_mb_response_table

TABLES = ('layer2_r3_matrix', 'layer2_r3_decomposition', 'layer2_exp6_matrix',
          'layer2_exp6_decomposition', 'exp6_turn_trajectories',
          'exp6_prior_vs_adapt_summary', 'unified_voi_eta_table', 'exp4_same_replay_audit')
R3_METHODS = ('oracle_dp', 'drqn_aux_yr', 'drqn_vanilla', 'drqn_aux_yr_masked', 'rl2_ppo_691k')
ORD_METHODS = ('drqn_aux_yr', 'drqn_vanilla', 'drqn_aux_yr_masked', 'drqn_prior_only')
FAMILIES = ('trust_ladder', 'stag_escalation')


class OrdinalPolicy:
    def __init__(self, model, method, horizon=48, mask_k=8):
        self.model, self.method = model, method
        self.encoder = ordinal.PublicEncoder(horizon, ordinal.feedback_variant(method), mask_k)

    def reset(self, batch_size, seed):
        self.hidden = None
        self.counts = np.zeros((batch_size, 4), int)
        self.means = np.zeros((batch_size, 4))

    @torch.no_grad()
    def act(self, obs, step_t):
        if self.model is not None:
            if 'mem_reset' in self.method: self.hidden = None
            q, self.hidden, _ = self.model.step(torch.from_numpy(self.encoder(obs)), self.hidden)
            return q.argmax(-1).numpy()
        if step_t:
            ids, a, r = np.arange(len(self.counts)), obs['prev_self_action'], obs['prev_self_reward']
            self.counts[ids, a] += 1
            self.means[ids, a] += (r - self.means[ids, a]) / self.counts[ids, a]
        score = self.means + np.sqrt(2 * np.log(step_t + 1) / np.maximum(self.counts, 1))
        return np.where(self.counts == 0, np.inf, score).argmax(-1)


class Checkpoints:
    """Load only the specified roots and verify receipt, identity, native feedback."""
    def __init__(self, cfg):
        self.cfg, self.inventory, self.cache = cfg, {}, {}
        self.oracles = {}

    def load(self, kind, family, method, seed):
        key = kind, family, method, seed
        if key in self.cache: return self.cache[key][0]
        h, k = (24, 4) if kind == 'r3' else (48, 8)
        if method == 'oracle_dp':
            if key not in self.oracles: self.oracles[key] = BayesOptimalPolicyV3('R3', h)
            return self.oracles[key]
        if method == 'arm_ucb': return OrdinalPolicy(None, method, h, k)
        base = method.removesuffix('_mem_reset')
        if method.endswith('_mem_reset'): base = method.replace('_mem_reset', '')
        root = Path(self.cfg[kind + '_fits_dir'])
        prefix = 'R3' if kind == 'r3' else ('6a_' + family if kind == 'exp6' else 'exp6c_' + family)
        path = root / f'{prefix}_{base}_seed{seed}' / 'checkpoint.pt'
        payload = audit.verified_payload(path, self.inventory)
        if kind == 'r3':
            c = payload.get('trainer_config', payload.get('drqn_config'))
            variant = 'rl2_masked' if 'masked' in method else 'rl2'
            if not c or (c['seed'], c['horizon'], c['regime'], c['variant']) != (seed, h, 'R3', variant):
                raise ValueError(f'R3 identity/feedback mismatch: {path}')
            if c.get('mask_k', k) != k: raise ValueError('mask mismatch')
            if method == 'rl2_ppo_691k':
                net = RecurrentActorCritic(hidden_dim=c['hidden_dim'])
                p = NeuralRL2PolicyV3(net, variant=variant, horizon=h,
                                     deterministic=self.cfg.get('ppo_deterministic', False))
            else:
                net = RecurrentQNet(hidden_dim=c['hidden_dim'])
                p = NeuralDRQNPolicyV3(net, name=method, variant=variant, horizon=h, mask_k=k)
        else:
            c = payload['config']
            if payload['seed'] != seed or c['horizon'] != h or c['mask_k'] != k:
                raise ValueError(f'ordinal identity mismatch: {path}')
            if kind == 'exp6c':
                if (payload['family'], payload['method']) != (family, base): raise ValueError('ordinal method mismatch')
            elif payload['arm'] != base: raise ValueError('ordinal arm mismatch')
            net = ordinal.OrdinalAuxDRQN(hidden_dim=payload['state_dict']['gru.weight_hh_l0'].shape[1])
            p = OrdinalPolicy(net, method, h, k)
        net.load_state_dict(payload['state_dict']); net.eval(); net.requires_grad_(False)
        before = audit.weights_digest(net)
        self.inventory[str(path)].update(weights_before=before, method=base, seed=seed)
        self.cache[key] = p, before, str(path)
        return p

    def verify(self):
        for p, before, path in self.cache.values():
            after = audit.weights_digest(p.model)
            if before != after or audit.digest(path) != self.inventory[path]['sha256']:
                raise RuntimeError(f'frozen weights/file changed: {path}')
            self.inventory[path].update(weights_after=after, frozen_verified=True)


def rollout(env, collector, exploiter=None, k=0, seed=0, online=None):
    """Continue the very same env; replay observations 0..K-1, then consume obs K.

    Replayed actions are discarded. The history always contains collector actions,
    including for Bayesian updates. Neither policy receives env/type/state objects.
    Calling act during replay also advances a stochastic policy's native RNG.
    """
    obs = env.reset(); n = len(obs['is_start'])
    collector.reset(n, seed)
    history, actions, rewards, opp = [], [], [], []
    p = collector
    for t in range(env.horizon):
        if exploiter is not None and t == k:
            p = exploiter; p.reset(n, seed)
            for u, old in enumerate(history): p.act(deepcopy(old), u)
        history.append(deepcopy(obs))
        a = p.act(deepcopy(obs), t)
        if online is None: obs, r, ro, _ = env.step(a)
        else:
            prev = obs['prev_self_action'].copy()
            obs, r, ro, y = env.step(a, online.act(prev))
            online.update(prev, y, ro, a)
        actions.append(a.copy()); rewards.append(r.copy()); opp.append(ro.copy())
    return dict(actions=np.stack(actions, 1), rewards=np.stack(rewards, 1),
                opp=np.stack(opp, 1), history=history)


def r3_prefix_beliefs(record, k):
    f = build_response_table('R3'); n = len(record['actions'])
    masks = np.full(n, 15, int)
    for t in range(k):
        q = record['history'][t]['prev_self_action']
        y = record['history'][t + 1]['prev_opp_action']
        for i in range(n):
            masks[i] &= sum(1 << th for th in range(4) if f[th, q[i]] == y[i])
    return masks


def stats(x):
    x = np.asarray(x, float)
    lo, hi = ordinal._t_interval(x.mean(1))
    return dict(mean=float(x.mean()), median=float(np.median(x)), t_ci_low=lo, t_ci_high=hi)


def layer2(cfg, store, tables, kind, family, methods, seeds):
    h, k = (24, 4) if kind == 'r3' else (48, 8)
    n = cfg['n_eval_episodes']; cells = {}; records = {}
    for a in methods:
        for b in methods:
            batches = []
            for seed in seeds:
                env_seed = cfg['eval_seed_base'] + seed
                env = (VectorizedDelayedResponseEnv('R3', n, h, env_seed) if kind == 'r3'
                       else VectorizedOrdinalGameEnv(family, n, h, env_seed))
                r = rollout(env, store.load(kind, family, a, seed),
                            store.load(kind, family, b, seed), k, env_seed + 13)
                batches.append(r)
            records[a, b] = batches
            cells[a, b] = np.stack([r['rewards'][:, k:].sum(1) for r in batches])
    table = 'layer2_r3' if kind == 'r3' else 'layer2_exp6'
    for (a, b), post in cells.items():
        rec = records[a, b]
        prefix = np.stack([r['rewards'][:, :k].sum(1) for r in rec])
        rew = np.stack([r['rewards'] for r in rec]); acts = np.stack([r['actions'] for r in rec])
        row = dict(family=family, collector=a, exploiter=b, n_seeds=len(seeds),
                   post_k_return=float(post.mean()), post_k_median=float(np.median(post)),
                   prefix_return=float(prefix.mean()), total_return=float((post + prefix).mean()),
                   total_median=float(np.median(post + prefix)), early_auc=float(rew[:, :, :k].mean()),
                   counterpart_return=float(np.stack([r['opp'].sum(1) for r in rec]).mean()),
                   post_k_match_rate=float((rew[:, :, k:] > (.9 if kind == 'r3' else .2)).mean()),
                   post_k_safe_rate=float((acts[:, :, k:] == 0).mean()))
        row.update({f'post_k_{z}': v for z, v in stats(post).items() if z.startswith('t_ci')})
        if kind == 'r3':
            masks = np.stack([r3_prefix_beliefs(r, k) for r in rec])
            row['k4_rule_id_rate'] = float(np.isin(masks, [1, 2, 4, 8]).mean())
            row['oracle_continuation_gap'] = float((cells[a, 'oracle_dp'] - post).mean())
            dp = store.load(kind, family, 'oracle_dp', seeds[0]).dp
            exact = np.array([[float(dp.adaptive_value(h-k, int(r['history'][k]['prev_self_action'][i]), int(m)))
                               for i, m in enumerate(ms)] for r, ms in zip(rec, masks)])
            row['exact_bayes_value_minus_realized_return'] = float((exact - post).mean())
        tables[table + '_matrix'].append(row)
    # All pairwise paired row/column contrasts; independent unit remains seed.
    for fixed in methods:
        for i, a in enumerate(methods):
            for b in methods[i+1:]:
                for axis in ('collector', 'exploiter'):
                    left, right = ((cells[a, fixed], cells[b, fixed]) if axis == 'collector'
                                   else (cells[fixed, a], cells[fixed, b]))
                    tables[table + '_decomposition'].append(dict(family=family, effect=axis,
                        fixed=fixed, first=a, second=b, metric='post_k_return', **audit.contrast(left, right, cfg)))


def trajectories(cfg, store, tables):
    for kind, regime in [('exp6', 'fixed'), ('exp6c', 'unseen_expected_sarsa')]:
        prefix = 'mt_' if kind == 'exp6c' else ''
        methods = [prefix + m for m in ORD_METHODS] + [prefix + 'drqn_aux_yr_mem_reset', 'arm_ucb']
        for family in cfg['families']:
            data = {}
            for method in methods:
                rs = []; ros = []; acts = []
                for seed in cfg['seeds_exp6']:
                    es = cfg['eval_seed_base'] + seed
                    env = VectorizedOrdinalGameEnv(family, cfg['n_eval_episodes'], 48, es)
                    partner = matched.ExpectedSarsaPartner(family, cfg['n_eval_episodes'], es + 77) if kind == 'exp6c' else None
                    r = rollout(env, store.load(kind, family, method, seed), seed=es+13, online=partner)
                    rs.append(r['rewards']); ros.append(r['opp']); acts.append(r['actions'])
                data[method] = np.stack(rs), np.stack(ros), np.stack(acts)
            prior = data[prefix + 'drqn_prior_only'][0]
            memory = data[prefix + 'drqn_aux_yr_mem_reset'][0]
            baseline = data['arm_ucb'][0].sum(2)
            for method, (r, ro, act) in data.items():
                curve = r.mean((0, 1)); cum = curve.cumsum()
                for t in range(48):
                    tables['exp6_turn_trajectories'].append(dict(regime=regime, family=family, method=method, turn=t,
                        mean_reward=float(curve[t]), cum_reward=float(cum[t]), mean_action_intensity=float(act[:, :, t].mean()),
                        mean_opp_reward=float(ro[:, :, t].mean()), delta_vs_prior_only=float((r-prior)[:, :, t].mean()),
                        delta_vs_mem_reset=float((r-memory)[:, :, t].mean())))
                for name, start, stop in [('Early', 0, 8), ('Mid', 8, 24), ('Late', 24, 48), ('Total', 0, 48)]:
                    total, p, mem = [x[:, :, start:stop].sum(2) for x in (r, prior, memory)]
                    row = dict(regime=regime, family=family, method=method, window=name, n_seeds=len(r),
                               J_prior_only=float(p.mean()), J_full=float(total.mean()), J_mem_reset=float(mem.mean()), **stats(total),
                               total_return=float(total.mean()), prior_share=float(p.mean()/total.mean()) if total.mean() else None,
                               adapt_lift_vs_prior=float((total-p).mean()), memory_lift=float((total-mem).mean()),
                               early_adaptation_auc=float(r[:, :, :8].mean()), counterpart_return=float(ro[:, :, start:stop].sum(2).mean()),
                               total_win_rate_vs_arm_ucb=float((r.sum(2) > baseline + 1e-9).mean()),
                               total_tie_rate_vs_arm_ucb=float((abs(r.sum(2)-baseline) <= 1e-9).mean()))
                    for label, values in [('adapt_lift', total-p), ('memory_lift', total-mem)]:
                        lo, hi = ordinal._t_interval(values.mean(1)); row[label+'_t_ci_low'], row[label+'_t_ci_high'] = lo, hi
                    ratios = np.divide(p.mean(1), total.mean(1), out=np.full(len(p), np.nan), where=total.mean(1) != 0)
                    lo, hi = audit.interval(ratios); row.update(prior_share_seed_ratio_t_ci_low=lo, prior_share_seed_ratio_t_ci_high=hi)
                    tables['exp6_prior_vs_adapt_summary'].append(row)


def csv_rows(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))


def eta_row(benchmark, method, blind, bayes, policy, oracle_type='exact', **extra):
    voi = bayes-blind if blind is not None else None
    return dict(benchmark=benchmark, method=method, J_blind_opt=blind, J_bayes_opt=bayes,
                voi=voi, J_policy=policy, voi_realization_eta=(policy-blind)/voi if voi is not None and voi > 0 else None,
                oracle_ratio=policy/bayes if bayes else None, oracle_type=oracle_type, **extra)


def unified_voi(cfg):
    """Read sealed values, never substitute learned prior-only for blind optimum."""
    root = Path(cfg.get('results_root', 'results')); rows = []
    gates = json.loads((root/'gate0_exact_dp.json').read_text())['regimes']
    ogates = json.loads((root/'gate0_ordinal_games.json').read_text())['results']
    def add(label, source, selected, blind, bayes, typ='exact', blind_type='exact_blind_optimum'):
        for r in selected:
            value = float(r.get('total_mean', r.get('mean_return')))
            rows.append(eta_row(label, r['method'], blind, bayes, value, typ,
                                blind_type=blind_type, source=str(source)))
        neural = [r for r in selected if 'drqn' in r['method'] or 'ppo' in r['method']]
        if neural:
            best = max(neural, key=lambda r: float(r.get('total_mean', r.get('mean_return'))))
            rows.append(eta_row(label, 'best_neural', blind, bayes,
                float(best.get('total_mean', best.get('mean_return'))), typ,
                blind_type=blind_type, selected_method=best['method'], selection='posthoc_sealed_mean', source=str(source)))
    source = root/'core_v3_sealed/tables/methods.csv'; core = csv_rows(source)
    for regime in ('R0', 'R1'):
        g = gates[regime]; add(regime, source, [r for r in core if r['regime'] == regime], g['blind_value'], g['bayes_optimal_value'])
    source = root/'p3_u4_r3/tables/p3_r3_n5_n10_methods.csv'
    add('R3_N10', source, [r for r in csv_rows(source) if int(r['n_seeds']) == 10], gates['R3']['blind_value'], gates['R3']['bayes_optimal_value'])
    source = root/'p3_u4_r3/tables/u4_noise_matched_methods.csv'; noise = csv_rows(source)
    ng = csv_rows(root/'exp5a_gate0_and_surprise/tables/diag1a_r3_corrupted_gate0.csv')
    for g in ng:
        d = float(g['noise_d']); add(f'U4_d={d}', source, [r for r in noise if float(r['d']) == d],
            float(g['blind_floor']), float(g['pbvi_bayes_opt_lb']), 'exact' if d == 0 else 'PBVI_lb')
    # MultiBarrier has deterministic public q under any blind action sequence.
    # Certify that no unconditional (q,a) reward exceeds S before using its floor.
    response, reward = build_mb_response_table(), build_mb_focal_reward_table()
    expected = np.stack([reward[np.arange(22), :, response[th]] for th in range(8)]).mean(0)
    static_safe_optimal = bool(np.all(expected <= expected[0, 0] + 1e-12))
    # Stage-Lock has history-dependent hidden progress; its safe floor does NOT
    # certify the blind optimum. Leave exact eta unavailable, expose a proxy.
    for label, folder, gatefile, gatekey, horizon, table in [
        ('Stage-Lock_P2', 'exp4b_compact_multibarrier', 'summary.json', 'gate0_stage_lock', 48, 'stage_lock_methods.csv'),
        ('Exp4_MultiBarrier', 'exp4_multibarrier_aux_discovery', 'manifest.json', 'gate0', 64, 'methods.csv')]:
        g = json.loads((root/folder/gatefile).read_text())[gatekey][f'T={horizon}']
        source = root/folder/'tables'/table
        certified = label == 'Exp4_MultiBarrier' and static_safe_optimal
        add(label, source, csv_rows(source), g['tier0_ceiling'] if certified else None, g['bayes_optimal'],
            blind_type='certified_static_safe_optimum' if certified else 'unavailable_in_sealed_evidence')
        if not certified:
            for row in rows:
                if row['benchmark'] == label:
                    row['J_safe_floor'] = g['tier0_ceiling']
                    row['safe_floor_eta_proxy'] = (row['J_policy']-g['tier0_ceiling'])/(g['bayes_optimal']-g['tier0_ceiling'])
    source = root/'exp6_ordinal/tables/exp6a_methods.csv'; data = csv_rows(source)
    for family in FAMILIES:
        g = ogates[family]['48']
        add('Exp6A_'+family, source, [r for r in data if r['family'] == family and r['horizon'] == '48' and r['deployment'] == 'continuous'],
            float(Fraction(g['best_blind_open_loop'])), float(Fraction(g['bayes_optimal'])))
    return rows


def buffer_digest(buffer):
    h = hashlib.sha256()
    for key in sorted(buffer):
        x = buffer[key]
        h.update(key.encode()); h.update(x.dtype.str.encode()); h.update(str(x.shape).encode()); h.update(x.tobytes(order='C'))
    return h.hexdigest()


def warmup_buffer(c, seed):
    """One fresh uniform-action warm-up buffer, public fields only; no archived claim.

    Matches the 70x48x64 collection budget. Original online warm-up interleaves
    optimization/RNG draws, so this is not a reconstruction of archived replay.
    """
    rng = np.random.default_rng(seed+31)
    env = mb.VectorizedMultiBarrierEnv(c['batch_episodes'], c['horizon'], seed+17)
    pieces = {key: [] for key in ('obs', 'q', 'a', 'y', 'r')}
    for _ in range(c['warmup_iters']):
        obs = env.reset(); batch = {key: [] for key in pieces}
        for t in range(c['horizon']):
            x = mb.encode_mb_obs_batch(obs, horizon=c['horizon'], step_t=t)
            q = obs['prev_self_action'].copy()
            a = rng.integers(0, mb.MB_N_ACTIONS, c['batch_episodes'])
            obs, r, _, y = env.step(a)
            for key, value in zip(batch, (x, q, a, y, r.astype(np.float32))): batch[key].append(value)
        for key in pieces: pieces[key].append(np.stack(batch[key], 1))
    buffer = {key: np.ascontiguousarray(np.concatenate(v)) for key, v in pieces.items()}
    for x in buffer.values(): x.setflags(write=False)
    return buffer


class StructuralPlanner:
    """Unlabelled episode EM response clusters plus empirical public reward table."""
    def __init__(self, buffer, horizon, seed, restarts=6, em_steps=40):
        self.buffer_sha256 = buffer_digest(buffer); self.horizon = horizon
        q, a, y, r = [buffer[k] for k in ('q', 'a', 'y', 'r')]
        n, t = q.shape
        sums = np.zeros((22, 22, 3)); counts = sums.copy()
        np.add.at(sums, (q, a, y), r); np.add.at(counts, (q, a, y), 1)
        self.rhat = sums/np.maximum(counts, 1)
        ep = np.zeros((n, 22, 3)); np.add.at(ep, (np.repeat(np.arange(n), t), q.ravel(), y.ravel()), 1)
        best = -np.inf
        for restart in range(restarts):
            rng = np.random.default_rng(seed+991*(restart+1)); pi = np.full(8, 1/8)
            p = rng.dirichlet(np.ones(3), size=(8, 22))
            for _ in range(em_steps):
                ll = np.log(pi)[None] + np.einsum('eqy,mqy->em', ep, np.log(np.clip(p, 1e-9, 1)))
                top = ll.max(1, keepdims=True); norm = top+np.log(np.exp(ll-top).sum(1, keepdims=True))
                resp = np.exp(ll-norm); pi = (resp.sum(0)+.01)/(n+.08)
                w = np.einsum('em,eqy->mqy', resp, ep)+.001; p = w/w.sum(-1, keepdims=True)
            if norm.sum() > best: best = norm.sum(); self.fhat = p.argmax(-1)
        if self.buffer_sha256 != buffer_digest(buffer): raise RuntimeError('planner mutated replay')
        # Local cache avoids persistent references to planners between seeds.
        self.value = lru_cache(None)(self._value)

    def splits(self, q, mask):
        groups = {}
        for m in range(8):
            if mask & (1 << m):
                y = int(self.fhat[m, q]); groups[y] = groups.get(y, 0) | (1 << m)
        return groups

    def qvalues(self, rem, q, mask):
        if not mask: return np.zeros(22)
        splits = self.splits(q, mask)
        return np.array([sum(sm.bit_count()/mask.bit_count() *
            (self.rhat[q, a, y]+self.value(rem-1, a, sm)) for y, sm in splits.items()) for a in range(22)])

    def _value(self, rem, q, mask):
        return float(self.qvalues(rem, q, mask).max()) if rem > 0 else 0.

    def reset(self, batch_size, seed):
        self.masks = np.full(batch_size, 255, int); self.prev_q = np.zeros(batch_size, int)

    def act(self, obs, step_t):
        q = obs['prev_self_action']
        if step_t:
            for i, y in enumerate(obs['prev_opp_action']):
                self.masks[i] = self.splits(int(self.prev_q[i]), int(self.masks[i])).get(int(y), 0)
        self.prev_q = q.copy()
        return np.array([self.qvalues(self.horizon-step_t, int(qi), int(m)).argmax() if m else 0 for qi, m in zip(q, self.masks)])


def train_offline(buffer, method, c, seed):
    """No environment access. Both arms use identical initialization/minibatch RNG."""
    consumed_sha = buffer_digest(buffer)
    torch.manual_seed(seed); rng = np.random.default_rng(seed+909)
    net = mb.MultiBarrierQNet(hidden_dim=c['hidden_dim']); target = deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=c['lr'])
    for _ in range(c['warmup_iters']*c['grad_steps_per_iter']):
        ids = rng.integers(len(buffer['a']), size=c['minibatch_episodes'])
        x, a, y, r = [torch.from_numpy(buffer[key][ids]) for key in ('obs', 'a', 'y', 'r')]
        q, hidden = net(x)
        with torch.no_grad():
            tq, _ = target(x); next_a = q[:, 1:].argmax(-1, keepdim=True)
            truth = r.clone(); truth[:, :-1] += c['gamma']*tq[:, 1:].gather(-1, next_a).squeeze(-1)
        loss = F.mse_loss(q.gather(-1, a.unsqueeze(-1)).squeeze(-1), truth)
        if method == 'drqn_aux_yr':
            ha = torch.cat((hidden, F.one_hot(a, 22).float()), -1)
            ly = F.cross_entropy(net.pred_y(ha).reshape(-1, 3), y.reshape(-1))
            lr = 10*F.mse_loss(net.pred_r(ha).squeeze(-1), r/10)
            loss += c['aux_scale']*(.65*ly+.35*lr)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step()
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()): tp.lerp_(p, c['polyak_tau'])
    if consumed_sha != buffer_digest(buffer): raise RuntimeError('offline learner mutated replay')
    return net.eval(), consumed_sha


def same_replay(cfg):
    c = json.loads(Path(cfg['exp4_config']).read_text()); c.update(cfg.get('exp4_overrides', {}))
    source = Path(cfg.get('results_root', 'results'))/'exp4_multibarrier_aux_discovery/tables/methods.csv'
    ref = next(float(r['total_mean']) for r in csv_rows(source) if r['method'] == 'drqn_vanilla')
    rows = []
    for seed in cfg['seeds_exp6']:
        buffer = warmup_buffer(c, seed); sha = buffer_digest(buffer)
        planner = StructuralPlanner(buffer, c['horizon'], seed, c.get('em_restarts', 6), c.get('em_steps', 40))
        policies = [('structural_planner', planner, planner.buffer_sha256)]
        for method in ('drqn_vanilla', 'drqn_aux_yr'):
            net, consumed = train_offline(buffer, method, c, seed)
            policies.append((method, mb._MBNeuralPolicy(net, 'rl2', c['horizon'], c['mask_k']), consumed))
        evals = {m: mb.rollout_mb_policy(p, n_episodes=cfg['n_eval_episodes'], horizon=c['horizon'],
                 seed=cfg['eval_seed_base']+seed) for m, p, _ in policies}
        success = (buffer['q'] == buffer['a']) & (buffer['y'] == 1) & (buffer['r'] > 2)
        for method, _, consumed in policies:
            if consumed != sha or sha != buffer_digest(buffer): raise RuntimeError('same replay identity failed')
            metrics, arrays = evals[method]; base = evals['drqn_vanilla'][1]['total_return']
            rows.append(dict(seed=seed, method=method, buffer_sha256=consumed,
                warmup_transitions=int(buffer['a'].size), gradient_steps=0 if method == 'structural_planner' else c['warmup_iters']*c['grad_steps_per_iter'],
                tier3_success_events=int(success.sum()), all_8_tier3_covered=len(np.unique(buffer['a'][success])) == 8,
                sealed_drqn_vanilla_mean=ref, replay_origin='fresh_shared_uniform_warmup_not_archived',
                win_rate_vs_offline_vanilla=float((arrays['total_return'] > base+1e-9).mean()), **metrics))
        planner.value.cache_clear()
    return rows


def run_study(config):
    cfg = deepcopy(config); out = Path(cfg['output_dir'])
    if any((out/name).exists() for name in ('manifest.json', 'summary.json')) or any(
            (out/'tables'/(name+'.csv')).exists() for name in TABLES):
        raise FileExistsError('choose a fresh output directory; no silent overwrite')
    torch.set_num_threads(1); started = time.monotonic()
    tables = {name: [] for name in TABLES}; store = Checkpoints(cfg)
    # Fail closed on every required source/receipt before costly audit work.
    tables['unified_voi_eta_table'] = unified_voi(cfg)
    for seed in cfg['seeds_r3']:
        for method in cfg.get('r3_methods', R3_METHODS): store.load('r3', 'R3', method, seed)
    for kind in ('exp6', 'exp6c'):
        for family in cfg['families']:
            for seed in cfg['seeds_exp6']:
                for method in ORD_METHODS + ('drqn_aux_yr_mem_reset',):
                    store.load(kind, family, ('mt_' if kind == 'exp6c' else '')+method, seed)
    layer2(cfg, store, tables, 'r3', 'R3', cfg.get('r3_methods', R3_METHODS), cfg['seeds_r3'])
    for family in cfg['families']:
        layer2(cfg, store, tables, 'exp6', family, cfg.get('ordinal_methods', ORD_METHODS), cfg['seeds_exp6'])
    trajectories(cfg, store, tables)
    store.verify()  # D alone is allowed to fit, and uses only its fresh replay.
    tables['exp4_same_replay_audit'] = same_replay(cfg)
    store.verify()
    root = Path(cfg.get('results_root', 'results'))
    sources = {Path(r['source']) for r in tables['unified_voi_eta_table']}
    sources.update(root/p for p in ('gate0_exact_dp.json', 'gate0_ordinal_games.json',
        'exp5a_gate0_and_surprise/tables/diag1a_r3_corrupted_gate0.csv',
        'exp4b_compact_multibarrier/summary.json', 'exp4_multibarrier_aux_discovery/manifest.json'))
    sources.add(Path(cfg['exp4_config']))
    inputs = {str(p): audit.digest(p) for p in sorted(sources)}
    manifest = dict(config=cfg, git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        timestamp_utc=datetime.now(timezone.utc).isoformat(), checkpoints=store.inventory,
        sealed_table_sha256=inputs, wall_seconds=time.monotonic()-started,
        zero_retrain_parts=['A', 'B', 'C'], offline_training_part='D',
        limitations=['Cross-policy replay can be out of distribution; not a trained neutral-exploiter causal test.',
                    'Stage-Lock exact blind optimum absent from sealed evidence: exact eta NA; safe-floor proxy separate.',
                    'Part D shares fresh literal buffer bytes; does not reconstruct archived online replay.'])
    for name, rows in tables.items():
        fields = list(dict.fromkeys(k for row in rows for k in row)); buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields); writer.writeheader()
        writer.writerows([audit.clean_json(r) for r in rows])
        audit.atomic_text(out/'tables'/(name+'.csv'), buf.getvalue())
    for name, obj in [('manifest', manifest), ('summary', tables)]:
        audit.atomic_text(out/(name+'.json'), json.dumps(audit.clean_json(obj), indent=2, allow_nan=False))
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/review_reinforcements.json')
    args = parser.parse_args(); run_study(json.loads(Path(args.config).read_text()))


if __name__ == '__main__': main()
