"""Stage 2 follow-up reinforcements (zero-retrain F1 audit + R3 CCS N=10 expansion).

Part A — Zero-Retrain Exp 6A F1 (`trust_ladder`) Trajectory & Opponent-Restored Audit:
  Loads the sealed Stage 2 checkpoints (`runs/ccs_utilization/track3_exp6/trust_ladder_*`,
  seeds 1001..1005, SHA-256 verified) and evaluates each policy under both:
    1. Continuous deployment (standard episode t=0..47), and
    2. Opponent-Restored deployment (at turn K=8, restores the partner's internal trust
       state and prev_x to their initial values while preserving focal's GRU hidden state).
  Breaks down returns, medians, counterpart returns, unlock rates, and action profiles
  across all 8 hidden partner types (t in {1,2,3,4}, l in {1,2}) to test whether the
  median/counterpart shift in `ccs_difftd`/`aux_yr` reflects opponent-state shaping or
  policy-level type abandonment / payoff concentration.

Part B — R3 CCS N=5 -> N=10 Paired Seed Expansion:
  Verifies and reuses sealed Stage 2 DRQN checkpoints for seeds 1001..1005 and trains
  5 additional independent seeds (1006..1010) under the exact identical R3 DRQN config
  and 691,200-transition budget, resolving the N=5 INCONCLUSIVE contrasts at N=10 (df=9).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch

from mamrl import study_ccs_utilization as ccs
from mamrl import study_exp6_ordinal as ordinal
from mamrl import study_review_reinforcements as rev
from mamrl.agents.baselines_v3 import BayesOptimalPolicyV3
from mamrl.agents.drqn_rl2 import NeuralDRQNPolicyV3, RecurrentQNet
from mamrl.agents.ppo_rl2 import N_ACTIONS, OBS_DIM
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv
from mamrl.envs.ordinal_games import FAMILIES, VectorizedOrdinalGameEnv
from mamrl.study_p3_u4_r3 import student_t_ci
from mamrl.study_reliability_sweep import _atomic_write_json, _git_commit, _write_csv
from mamrl.study_u3b_maml_vs_incontext import _atomic_torch, _digest, _fingerprint

F1_METHODS = ccs.EXP6_METHODS
F1_CONTRASTS = (
    ('exp6_ccs_difftd', 'exp6_vanilla'),
    ('exp6_ccs_mi', 'exp6_vanilla'),
    ('exp6_aux_yr', 'exp6_vanilla'),
    ('exp6_ccs_difftd', 'exp6_ccs_mi'),
)
R3_N10_METHODS = ccs.R3_DRQN_METHODS
R3_N10_CONTRASTS = (
    ('r3_drqn_ccs_difftd', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_mi', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_both', 'r3_drqn_vanilla'),
    ('r3_drqn_ccs_difftd', 'r3_drqn_aux_yr'),
    ('r3_drqn_ccs_mi', 'r3_drqn_aux_yr'),
    ('r3_drqn_ccs_both', 'r3_drqn_aux_yr'),
)


def _paired_seed_scalar_contrast(left_vals: np.ndarray, right_vals: np.ndarray, cfg: dict) -> dict:
    """Paired Student-t + seed-level bootstrap CI for per-seed scalar statistics (e.g., medians)."""
    diffs = np.asarray(left_vals, dtype=np.float64) - np.asarray(right_vals, dtype=np.float64)
    t_info = student_t_ci(diffs)
    rng = np.random.default_rng(int(cfg['bootstrap_seed']))
    n_s = len(diffs)
    idx = rng.integers(0, n_s, size=(int(cfg['n_bootstrap']), n_s))
    boot = diffs[idx].mean(axis=1)
    lo_b, hi_b = np.percentile(boot, [2.5, 97.5])
    lo = min(float(lo_b), t_info['t_ci_low'])
    hi = max(float(hi_b), t_info['t_ci_high'])
    delta = float(cfg['delta_return'])
    verdict = (
        'SUPPORTED_POS' if lo > delta else
        'SUPPORTED_NEG' if hi < -delta else
        'RESOLVED_NULL' if (lo >= -delta and hi <= delta) else
        'INCONCLUSIVE'
    )
    pos = int((diffs > 1e-12).sum())
    neg = int((diffs < -1e-12).sum())
    tie = int(n_s - pos - neg)
    return dict(
        mean_difference=float(diffs.mean()),
        bootstrap_ci_low=float(lo_b),
        bootstrap_ci_high=float(hi_b),
        **t_info,
        positive_seeds=pos, negative_seeds=neg, tie_seeds=tie,
        sign_count=f'{pos}/{n_s}',
        verdict=verdict,
        independent_unit='training_seed',
    )


# ---------------------------------------------------------------------------
# Part A: Zero-Retrain Exp 6A F1 (`trust_ladder`) Trajectory & Restored Audit
# ---------------------------------------------------------------------------

def rollout_f1_deployment(
    net: ordinal.OrdinalAuxDRQN,
    *,
    horizon: int,
    mask_k: int,
    n_episodes: int,
    env_seed: int,
    restore_partner_at_k: bool,
) -> dict[str, np.ndarray]:
    """Deterministic rollout on `trust_ladder` with optional partner-state restoration at turn K."""
    env = VectorizedOrdinalGameEnv('trust_ladder', batch_size=n_episodes, horizon=horizon, seed=env_seed)
    obs = env.reset()
    init_snap = env.snapshot_partner_state()
    type_ids = env.type_ids.copy()

    pol = rev.OrdinalPolicy(net, 'drqn_vanilla', horizon=horizon, mask_k=mask_k)
    pol.reset(n_episodes, env_seed + 13)

    actions = np.empty((n_episodes, horizon), dtype=np.int64)
    opp_actions = np.empty((n_episodes, horizon), dtype=np.int64)
    rewards = np.empty((n_episodes, horizon), dtype=np.float64)
    opp_rewards = np.empty((n_episodes, horizon), dtype=np.float64)
    partner_states = np.empty((n_episodes, horizon), dtype=np.int64)

    for t in range(horizon):
        if restore_partner_at_k and t == mask_k:
            # Restore partner's internal trust state & prev_x to initial values,
            # preserving focal's GRU hidden state (tests opponent-state shaping vs policy).
            env.restore_partner_state(init_snap)
        partner_states[:, t] = env.states.copy()
        act = pol.act(obs, t)
        obs, rf, ro, y = env.step(act)
        actions[:, t] = act
        opp_actions[:, t] = y
        rewards[:, t] = rf
        opp_rewards[:, t] = ro

    return dict(
        type_ids=type_ids,
        actions=actions,
        opp_actions=opp_actions,
        rewards=rewards,
        opp_rewards=opp_rewards,
        partner_states=partner_states,
    )


def _load_verified_f1_checkpoint(base_runs: Path, method: str, seed: int, xcfg: dict) -> ordinal.OrdinalAuxDRQN:
    folder = base_runs / 'track3_exp6' / f'trust_ladder_{method}_seed{seed}'
    ckpt, rcpt = folder / 'checkpoint.pt', folder / 'receipt.json'
    if not rcpt.exists() or not ckpt.exists():
        raise FileNotFoundError(f'Missing sealed F1 checkpoint/receipt: {folder}')
    saved = json.loads(rcpt.read_text())
    if saved['checkpoint_sha256'] != _digest(ckpt):
        raise ValueError(f'F1 checkpoint SHA mismatch: {ckpt}')
    payload = torch.load(ckpt, map_location='cpu', weights_only=False)
    if payload.get('family') != 'trust_ladder' or payload.get('method') != method or int(payload.get('seed', -1)) != seed:
        raise ValueError(f'F1 checkpoint metadata mismatch: {ckpt}')
    if payload.get('config') != xcfg:
        raise ValueError(f'F1 checkpoint config mismatch: {ckpt}')
    net = ordinal.OrdinalAuxDRQN(hidden_dim=int(xcfg['hidden_dim']))
    net.load_state_dict(payload['state_dict'])
    net.eval()
    return net


def run_f1_audit(cfg: dict, base_cfg: dict) -> tuple[list[dict], list[dict], list[dict]]:
    base_runs = Path(cfg['base_runs_dir'])
    xcfg = base_cfg['exp6']
    h, k = int(xcfg['horizon']), int(xcfg['mask_k'])
    n_eval = int(cfg['n_eval_episodes'])
    seeds = [int(s) for s in cfg['f1_seeds']]
    types = FAMILIES['trust_ladder']

    # Collect per-(deployment, method, seed) episode arrays
    records: dict[tuple[str, str, int], dict[str, np.ndarray]] = {}
    for method in F1_METHODS:
        for seed in seeds:
            net = _load_verified_f1_checkpoint(base_runs, method, seed, xcfg)
            env_seed = int(cfg['eval_seed_base']) + 4000 + seed
            for dep, restore in (('continuous', False), ('opponent_restored', True)):
                records[dep, method, seed] = rollout_f1_deployment(
                    net, horizon=h, mask_k=k, n_episodes=n_eval,
                    env_seed=env_seed, restore_partner_at_k=restore,
                )

    summary_rows, by_type_rows, contrast_rows = [], [], []
    for dep in ('continuous', 'opponent_restored'):
        for method in F1_METHODS:
            grp = [records[dep, method, s] for s in seeds]
            tot = np.stack([g['rewards'].sum(axis=1) for g in grp])
            post = np.stack([g['rewards'][:, k:].sum(axis=1) for g in grp])
            opp_tot = np.stack([g['opp_rewards'].sum(axis=1) for g in grp])
            opp_post = np.stack([g['opp_rewards'][:, k:].sum(axis=1) for g in grp])
            acts_early = np.concatenate([g['actions'][:, :k] for g in grp], axis=0)
            acts_post = np.concatenate([g['actions'][:, k:] for g in grp], axis=0)
            y_post = np.concatenate([g['opp_actions'][:, k:] for g in grp], axis=0)
            seed_meds = np.median(tot, axis=1)
            t_tot = student_t_ci(tot.mean(axis=1))
            t_post = student_t_ci(post.mean(axis=1))
            t_opp = student_t_ci(opp_post.mean(axis=1))
            qs = np.percentile(tot, [10, 25, 50, 75, 90])

            row = dict(
                deployment=dep, method=method, n_seeds=len(seeds), n_eval_episodes=int(tot.size),
                total_mean=float(tot.mean()), total_median=float(np.median(tot)),
                seed_median_mean=float(seed_meds.mean()),
                total_t_ci_low=t_tot['t_ci_low'], total_t_ci_high=t_tot['t_ci_high'],
                p10=float(qs[0]), p25=float(qs[1]), p50=float(qs[2]), p75=float(qs[3]), p90=float(qs[4]),
                post_k_mean=float(post.mean()), post_k_median=float(np.median(post)),
                post_k_t_ci_low=t_post['t_ci_low'], post_k_t_ci_high=t_post['t_ci_high'],
                counterpart_total_mean=float(opp_tot.mean()),
                counterpart_post_k_mean=float(opp_post.mean()),
                counterpart_post_k_t_ci_low=t_opp['t_ci_low'], counterpart_post_k_t_ci_high=t_opp['t_ci_high'],
                unlock_rate_post_k=float((y_post == 1).mean()),
                post_k_action_entropy=float(np.mean([ccs.marginal_action_entropy_np(g['actions'], 4, start_t=k) for g in grp])),
            )
            for a_id in range(4):
                row[f'early_x{a_id}_rate'] = float((acts_early == a_id).mean())
                row[f'post_k_x{a_id}_rate'] = float((acts_post == a_id).mean())
            summary_rows.append(row)

            # Per-partner-type (t, l) breakdown
            for tid, (thr, steps_l) in enumerate(types):
                f_tot_s, f_post_s, o_tot_s, o_post_s, unl_s, safe_s, opt_s = [], [], [], [], [], [], []
                n_ep_type = 0
                opt_act = thr if thr < 4 else 0
                for g in grp:
                    m = g['type_ids'] == tid
                    if not np.any(m):
                        continue
                    n_ep_type += int(m.sum())
                    f_tot_s.append(float(g['rewards'][m].sum(axis=1).mean()))
                    f_post_s.append(float(g['rewards'][m, k:].sum(axis=1).mean()))
                    o_tot_s.append(float(g['opp_rewards'][m].sum(axis=1).mean()))
                    o_post_s.append(float(g['opp_rewards'][m, k:].sum(axis=1).mean()))
                    unl_s.append(float((g['opp_actions'][m, k:] == 1).mean()))
                    safe_s.append(float((g['actions'][m, k:] == 0).mean()))
                    opt_s.append(float((g['actions'][m, k:] == opt_act).mean()))
                by_type_rows.append(dict(
                    deployment=dep, method=method, type_id=tid,
                    threshold_t=thr, steps_l=steps_l, n_episodes=n_ep_type,
                    focal_total_mean=float(np.mean(f_tot_s)),
                    focal_post_k_mean=float(np.mean(f_post_s)),
                    counterpart_total_mean=float(np.mean(o_tot_s)),
                    counterpart_post_k_mean=float(np.mean(o_post_s)),
                    unlock_rate_post_k=float(np.mean(unl_s)),
                    safe_rate_post_k=float(np.mean(safe_s)),
                    opt_action_rate_post_k=float(np.mean(opt_s)),
                ))

        # Paired cross-method contrasts within each deployment
        for left, right in F1_CONTRASTS:
            l_tot = np.stack([records[dep, left, s]['rewards'].sum(axis=1) for s in seeds])
            r_tot = np.stack([records[dep, right, s]['rewards'].sum(axis=1) for s in seeds])
            l_post = np.stack([records[dep, left, s]['rewards'][:, k:].sum(axis=1) for s in seeds])
            r_post = np.stack([records[dep, right, s]['rewards'][:, k:].sum(axis=1) for s in seeds])
            l_opp = np.stack([records[dep, left, s]['opp_rewards'][:, k:].sum(axis=1) for s in seeds])
            r_opp = np.stack([records[dep, right, s]['opp_rewards'][:, k:].sum(axis=1) for s in seeds])
            l_med = np.median(l_tot, axis=1)
            r_med = np.median(r_tot, axis=1)

            contrast_rows.append(dict(
                deployment=dep, metric='total_return', contrast=f'{left} - {right}',
                **ccs._paired_contrast(l_tot, r_tot, cfg),
            ))
            contrast_rows.append(dict(
                deployment=dep, metric='post_k_return', contrast=f'{left} - {right}',
                **ccs._paired_contrast(l_post, r_post, cfg),
            ))
            contrast_rows.append(dict(
                deployment=dep, metric='seed_median_total_return', contrast=f'{left} - {right}',
                **_paired_seed_scalar_contrast(l_med, r_med, cfg),
            ))
            contrast_rows.append(dict(
                deployment=dep, metric='counterpart_post_k_return', contrast=f'{left} - {right}',
                **ccs._paired_contrast(l_opp, r_opp, cfg),
            ))

    # Within-method restored minus continuous contrasts (tests whether partner restoration changes behavior)
    for method in F1_METHODS:
        rest_post = np.stack([records['opponent_restored', method, s]['rewards'][:, k:].sum(axis=1) for s in seeds])
        cont_post = np.stack([records['continuous', method, s]['rewards'][:, k:].sum(axis=1) for s in seeds])
        rest_opp = np.stack([records['opponent_restored', method, s]['opp_rewards'][:, k:].sum(axis=1) for s in seeds])
        cont_opp = np.stack([records['continuous', method, s]['opp_rewards'][:, k:].sum(axis=1) for s in seeds])
        contrast_rows.append(dict(
            deployment='restored_vs_continuous', metric='post_k_return',
            contrast=f'{method}(restored - continuous)',
            **ccs._paired_contrast(rest_post, cont_post, cfg),
        ))
        contrast_rows.append(dict(
            deployment='restored_vs_continuous', metric='counterpart_post_k_return',
            contrast=f'{method}(restored - continuous)',
            **ccs._paired_contrast(rest_opp, cont_opp, cfg),
        ))

    return summary_rows, by_type_rows, contrast_rows


# ---------------------------------------------------------------------------
# Part B: R3 CCS N=5 -> N=10 Paired Seed Expansion
# ---------------------------------------------------------------------------

def _eval_r3_drqn_net(net: RecurrentQNet, cfg: dict, base_cfg: dict, method: str, seed: int, transitions: int) -> dict:
    rcfg = base_cfg['r3']
    h, k = int(rcfg['horizon']), int(rcfg['mask_k'])
    n_eval = int(cfg['n_eval_episodes'])
    policy = NeuralDRQNPolicyV3(net, name=method, variant='rl2', horizon=h, mask_k=k)
    oracle = BayesOptimalPolicyV3('R3', h)
    env_seed = int(cfg['eval_seed_base']) + seed

    env_nat = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    nat = rev.rollout(env_nat, policy, exploiter=None, k=0, seed=env_seed + 13)
    env_orc = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    orc_to_pol = rev.rollout(env_orc, oracle, exploiter=policy, k=k, seed=env_seed + 13)
    env_ref = VectorizedDelayedResponseEnv('R3', batch_size=n_eval, horizon=h, seed=env_seed)
    orc_to_orc = rev.rollout(env_ref, oracle, exploiter=oracle, k=k, seed=env_seed + 13)

    nat_tot = nat['rewards'].sum(axis=1)
    post_pol = orc_to_pol['rewards'][:, k:].sum(axis=1)
    post_orc = orc_to_orc['rewards'][:, k:].sum(axis=1)
    return dict(
        track='r3_n10', method=method, seed=seed, transitions=transitions,
        native_returns=nat_tot.tolist(),
        oracle_post_k_returns=post_pol.tolist(),
        oracle_continuation_gaps=(post_orc - post_pol).tolist(),
        native_mean=float(nat_tot.mean()), native_median=float(np.median(nat_tot)),
        native_early_auc=float(nat['rewards'][:, :k].mean()),
        native_counterpart=float(nat['opp'].sum(axis=1).mean()),
        native_post_k_match=float((nat['rewards'][:, k:] > 0.9).mean()),
        native_post_k_safe=float((nat['actions'][:, k:] == 0).mean()),
        native_action_entropy=ccs.marginal_action_entropy_np(nat['actions'], N_ACTIONS, start_t=k),
        oracle_post_k_mean=float(post_pol.mean()),
        oracle_post_k_median=float(np.median(post_pol)),
        oracle_continuation_gap=float((post_orc - post_pol).mean()),
        oracle_post_k_match=float((orc_to_pol['rewards'][:, k:] > 0.9).mean()),
        oracle_post_k_safe=float((orc_to_pol['actions'][:, k:] == 0).mean()),
    )


def _fit_or_load_r3_n10(job: tuple[dict, dict, str, int, dict]) -> dict:
    cfg, base_cfg, method, seed, prov = job
    torch.set_num_threads(1)
    rcfg = base_cfg['r3']
    base_seeds = set(int(s) for s in cfg['r3_base_seeds'])

    if seed in base_seeds:
        folder = Path(cfg['base_runs_dir']) / 'track1_r3' / f'{method}_seed{seed}'
        ckpt, rcpt = folder / 'checkpoint.pt', folder / 'receipt.json'
        if not rcpt.exists() or not ckpt.exists():
            raise FileNotFoundError(f'Missing sealed base R3 checkpoint/receipt: {folder}')
        saved = json.loads(rcpt.read_text())
        if saved['checkpoint_sha256'] != _digest(ckpt):
            raise ValueError(f'Base R3 checkpoint SHA mismatch: {ckpt}')
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        if payload.get('config') != rcfg or payload.get('method') != method or int(payload.get('seed', -1)) != seed:
            raise ValueError(f'Base R3 checkpoint config/meta mismatch: {ckpt}')
        net = RecurrentQNet(OBS_DIM, int(rcfg['hidden_dim']), N_ACTIONS)
        net.load_state_dict(payload['state_dict'])
        net.eval()
        transitions = int(saved['transitions'])
        source_tag = 'sealed_base_n5'
    else:
        folder = Path(cfg['output_dir']) / 'r3_n10' / f'{method}_seed{seed}'
        ckpt, rcpt = folder / 'checkpoint.pt', folder / 'receipt.json'
        contract = _fingerprint(dict(config=rcfg, method=method, seed=seed, prov=prov))
        if rcpt.exists():
            saved = json.loads(rcpt.read_text())
            if saved['contract_sha256'] != contract or saved['checkpoint_sha256'] != _digest(ckpt):
                raise ValueError(f'Extra R3 integrity mismatch: {folder}')
            payload = torch.load(ckpt, map_location='cpu', weights_only=False)
            net = RecurrentQNet(OBS_DIM, int(rcfg['hidden_dim']), N_ACTIONS)
            net.load_state_dict(payload['state_dict'])
            net.eval()
            transitions = int(saved['transitions'])
        else:
            folder.mkdir(parents=True, exist_ok=True)
            net, curve, transitions = ccs.train_r3_drqn_ccs(rcfg, method, seed)
            _atomic_torch(ckpt, dict(state_dict=net.state_dict(), config=rcfg, seed=seed, method=method))
            _write_csv(folder / 'train_curve.csv', curve)
            _atomic_write_json(rcpt, dict(
                contract_sha256=contract, checkpoint_sha256=_digest(ckpt),
                seed=seed, method=method, transitions=transitions, git_commit=prov['git_commit'],
            ))
        source_tag = 'followup_extra_n5'

    out = _eval_r3_drqn_net(net, cfg, base_cfg, method, seed, transitions)
    out['checkpoint_source'] = source_tag
    return out


def _aggregate_r3_n10(rows: list[dict], cfg: dict, all_seeds: list[int]) -> tuple[list[dict], list[dict], list[dict]]:
    gates = json.loads((Path('results') / 'gate0_exact_dp.json').read_text())['regimes']['R3']
    blind, bayes = float(gates['blind_value']), float(gates['bayes_optimal_value'])
    lookup = {(r['method'], r['seed']): r for r in rows}
    methods_out, contrasts_out, per_seed_out = [], [], []

    for method in R3_N10_METHODS:
        grp = [lookup[method, s] for s in all_seeds]
        nat = np.stack([g['native_returns'] for g in grp])
        ref = np.stack([lookup['r3_drqn_vanilla', s]['native_returns'] for s in all_seeds])
        post = np.stack([g['oracle_post_k_returns'] for g in grp])
        t_nat = student_t_ci(nat.mean(axis=1))
        t_post = student_t_ci(post.mean(axis=1))
        mean_val = float(nat.mean())
        methods_out.append(dict(
            track='r3_n10', method=method, n_seeds=len(all_seeds),
            n_eval_episodes=int(nat.size), transitions=int(grp[0]['transitions']),
            native_mean=mean_val, native_median=float(np.median(nat)),
            native_t_ci_low=t_nat['t_ci_low'], native_t_ci_high=t_nat['t_ci_high'],
            voi_eta=float((mean_val - blind) / (bayes - blind)),
            win_rate_vs_vanilla=float((nat > ref + 1e-9).mean()),
            tie_rate_vs_vanilla=float((np.abs(nat - ref) <= 1e-9).mean()),
            native_early_auc=float(np.mean([g['native_early_auc'] for g in grp])),
            native_counterpart=float(np.mean([g['native_counterpart'] for g in grp])),
            native_post_k_match=float(np.mean([g['native_post_k_match'] for g in grp])),
            native_post_k_safe=float(np.mean([g['native_post_k_safe'] for g in grp])),
            native_action_entropy=float(np.mean([g['native_action_entropy'] for g in grp])),
            oracle_post_k_mean=float(post.mean()),
            oracle_post_k_median=float(np.median(post)),
            oracle_post_k_t_ci_low=t_post['t_ci_low'], oracle_post_k_t_ci_high=t_post['t_ci_high'],
            oracle_continuation_gap=float(np.mean([g['oracle_continuation_gap'] for g in grp])),
            oracle_post_k_match=float(np.mean([g['oracle_post_k_match'] for g in grp])),
            oracle_post_k_safe=float(np.mean([g['oracle_post_k_safe'] for g in grp])),
        ))
        for g in grp:
            per_seed_out.append(dict(
                method=method, seed=g['seed'], checkpoint_source=g['checkpoint_source'],
                native_mean=g['native_mean'], native_median=g['native_median'],
                oracle_post_k_mean=g['oracle_post_k_mean'],
                oracle_continuation_gap=g['oracle_continuation_gap'],
                oracle_post_k_match=g['oracle_post_k_match'],
                oracle_post_k_safe=g['oracle_post_k_safe'],
            ))

    for left, right in R3_N10_CONTRASTS:
        for metric_key, metric_name in (('native_returns', 'native_total_return'), ('oracle_post_k_returns', 'oracle_post_k_return')):
            l_arr = np.stack([lookup[left, s][metric_key] for s in all_seeds])
            r_arr = np.stack([lookup[right, s][metric_key] for s in all_seeds])
            contrasts_out.append(dict(
                track='r3_n10', metric=metric_name, contrast=f'{left} - {right}',
                **ccs._paired_contrast(l_arr, r_arr, cfg),
            ))
    return methods_out, contrasts_out, per_seed_out


def run_study(config: dict, workers: int | None = None, part: str = 'all') -> dict:
    defaults = json.loads((Path(__file__).resolve().parents[2] / 'configs/ccs_followup.json').read_text())
    cfg = {**defaults, **config}
    if workers is not None:
        cfg['workers'] = workers
    if part not in ('all', 'f1', 'r3'):
        raise ValueError(f'unknown part: {part}')
    torch.set_num_threads(1)

    base_cfg = json.loads(Path(cfg['base_config']).read_text())
    if not (Path('results') / 'gate0_exact_dp.json').exists():
        raise FileNotFoundError('Missing Gate 0 file: results/gate0_exact_dp.json')

    root = Path(cfg['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        git_commit=_git_commit(),
        source_sha256=_digest(__file__),
        ccs_source_sha256=_digest(Path(ccs.__file__)),
        base_config_sha256=_digest(Path(cfg['base_config'])),
    )
    contract = _fingerprint(dict(config={k: v for k, v in cfg.items() if k != 'workers'}, **provenance))
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('contract_sha256') != contract:
            raise ValueError(f'manifest contract mismatch; choose fresh output_dir: {manifest_path}')
    else:
        manifest = dict(
            config=cfg, base_r3_config=base_cfg['r3'], base_exp6_config=base_cfg['exp6'],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            contract_sha256=contract, **provenance,
        )
        _atomic_write_json(manifest_path, manifest)

    t0 = time.perf_counter()
    tables: dict[str, list[dict]] = {}
    per_seed_dir = root / 'eval_per_seed'
    per_seed_dir.mkdir(parents=True, exist_ok=True)

    if part in ('all', 'f1'):
        f1_sum, f1_type, f1_con = run_f1_audit(cfg, base_cfg)
        tables['f1_audit_summary'] = f1_sum
        tables['f1_audit_by_type'] = f1_type
        tables['f1_audit_contrasts'] = f1_con

    if part in ('all', 'r3'):
        all_seeds = [int(s) for s in cfg['r3_base_seeds']] + [int(s) for s in cfg['r3_extra_seeds']]
        jobs = [(cfg, base_cfg, m, s, provenance) for m in R3_N10_METHODS for s in all_seeds]
        if int(cfg['workers']) == 1:
            r3_rows = list(map(_fit_or_load_r3_n10, jobs))
        else:
            with ProcessPoolExecutor(int(cfg['workers']), mp_context=mp.get_context('spawn')) as pool:
                r3_rows = list(pool.map(_fit_or_load_r3_n10, jobs))
        _atomic_write_json(per_seed_dir / 'r3_n10_per_seed_raw.json', r3_rows)
        m_r3, c_r3, ps_r3 = _aggregate_r3_n10(r3_rows, cfg, all_seeds)
        tables['r3_n10_methods'] = m_r3
        tables['r3_n10_contrasts'] = c_r3
        tables['r3_n10_per_seed'] = ps_r3

    dest = Path(cfg['results_dir'])
    (dest / 'tables').mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        p = dest / 'tables' / f'{name}.csv'
        tmp = p.with_suffix('.tmp')
        _write_csv(tmp, table)
        tmp.replace(p)

    summary = dict(config=cfg, tables=tables, wall_seconds=time.perf_counter() - t0)
    _atomic_write_json(root / 'summary.json', summary)
    _atomic_write_json(dest / 'manifest.json', manifest)
    _atomic_write_json(dest / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ccs_followup.json')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--part', choices=('all', 'f1', 'r3'), default='all')
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()), args.workers, args.part)


if __name__ == '__main__':
    main()
