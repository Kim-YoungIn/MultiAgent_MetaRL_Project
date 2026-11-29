"""Stage 1 study: Equiv-Untie MAML2 and private-label 2x2 mechanism audit.

Part A (zero-retrain):
    Evaluates the 4 sealed 2x2 mechanism-ablation architectures
    (`equiv_shared_pool`, `equiv_shared_nopool`, `slot_unshared_pool_aug`,
    `onehot_s128_aug`) under shared labels, independent private partner labels,
    and 1-turn high-equilibrium cueing on unseen `dual_eq_battle`.

Part B (matched 184,320-transition MAML2 comparison):
    Tests `equiv_untie_maml2` (strictly S4-equivariant outer meta-initialization
    with per-action-slot untied inner-loop gradient adaptation; zero extra outer
    parameters) and `equiv_untie_head_maml2` (head-only untied inner loop)
    against sealed `equiv_maml2`, sealed `onehot_maml2`, and `slot_unshared_maml2`
    (untied outer + untied inner control).

No privileged task/payoff metadata is exposed to any model or adaptation loss.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from mamrl.agents.equivariant_drqn import (
    TOKEN_FEAT_DIM, encode_equivariant_tokens_batch)
from mamrl.envs.semantic_games import (
    VectorizedSemanticGameEnv, build_semantic_bank, _TRAIN_PERMS, _TEST_PERMS)
from mamrl.study_exp2b import encode_sym_obs_batch
from mamrl.study_u3b_maml_vs_incontext import (
    PublicDRQN, ddqn_targets, public_loss, adapt_parameters, maml_meta_step,
    split_replay, _digest, _fingerprint, _atomic_torch)
from mamrl.study_equiv_maml_ablation import (
    ABLATIONS, SUITES, EquivariantMAMLNet, UnsharedSlotPoolQNet, Player,
    _encode, _options, _merge, _contrast, _gate0, transition_budget,
    make_model as _base_make_model)
from mamrl.study_reliability_sweep import _atomic_write_json, _write_csv, _git_commit

PART_A_CONDITIONS = (
    'baseline_shared_labels',
    'independent_partner_labels',
    'forced_turn1_high_eq_cue',
)
PART_A_PAIRS = (
    ('slot_unshared_pool_aug', 'equiv_shared_pool'),
    ('slot_unshared_pool_aug', 'onehot_s128_aug'),
    ('equiv_shared_pool', 'onehot_s128_aug'),
    ('equiv_shared_pool', 'equiv_shared_nopool'),
)

NEW_MAML_METHODS = (
    'equiv_untie_maml2',
    'equiv_untie_head_maml2',
    'slot_unshared_maml2',
)
ALL_MAML_METHODS = (
    'equiv_untie_maml2',
    'equiv_untie_head_maml2',
    'equiv_maml2',
    'slot_unshared_maml2',
    'onehot_maml2',
)
MAML_CONTRAST_PAIRS = (
    ('equiv_untie_maml2', 'equiv_maml2'),
    ('equiv_untie_maml2', 'onehot_maml2'),
    ('equiv_untie_maml2', 'slot_unshared_maml2'),
    ('equiv_untie_maml2', 'equiv_untie_head_maml2'),
    ('equiv_untie_head_maml2', 'equiv_maml2'),
    ('slot_unshared_maml2', 'equiv_maml2'),
    ('slot_unshared_maml2', 'onehot_maml2'),
)
SELFPLAY_CONDITIONS = (
    'baseline_shared_labels',
    'independent_partner_labels',
)
SLOT_PREFIXES = ('gru_cell', 'q_head', 'pred_opp_head', 'pred_r_head')
HEAD_PREFIXES = ('q_head', 'pred_opp_head', 'pred_r_head')


class UnsharedSlotPoolMAMLNet(UnsharedSlotPoolQNet):
    """Functional-call compatible per-action unshared slot Q / public aux net."""

    def forward(self, x_seq, a=None):
        q, h = super().forward(x_seq)
        if a is None:
            return q
        y, r = self.predict_aux(h[:, :a.shape[1]], a)
        return q, y, r


def make_untie_model(method: str, cfg: dict) -> nn.Module:
    if method in ('equiv_untie_maml2', 'equiv_untie_head_maml2', 'equiv_maml2'):
        return EquivariantMAMLNet(TOKEN_FEAT_DIM, cfg['hidden_dim'], 4)
    if method == 'slot_unshared_maml2':
        return UnsharedSlotPoolMAMLNet(TOKEN_FEAT_DIM, cfg['hidden_dim'], 4)
    return _base_make_model(method, cfg)


def untie_mode_for(method: str) -> str | None:
    if method == 'equiv_untie_maml2':
        return 'full'
    if method == 'equiv_untie_head_maml2':
        return 'head'
    return None


def _split_param_key(key: str) -> tuple[str, str]:
    prefix, rest = key.split('.', 1)
    if prefix not in SLOT_PREFIXES:
        raise KeyError(f'unexpected equivariant parameter prefix: {key}')
    return prefix, rest


def untie_equiv_params(
    shared_params: OrderedDict[str, torch.Tensor],
    *,
    n_actions: int = 4,
    mode: str = 'full',
) -> OrderedDict[str, torch.Tensor]:
    """Differentiably untie shared S_N parameters into per-slot fast tensors.

    mode == 'full': untie GRU + Q/aux heads across all action slots.
    mode == 'head': keep GRU strictly tied across slots; untie only Q/aux heads.
    """
    if mode not in ('full', 'head'):
        raise ValueError(f'unsupported untie mode: {mode}')
    fast: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, param in shared_params.items():
        prefix, rest = _split_param_key(key)
        if mode == 'head' and prefix == 'gru_cell':
            fast[key] = param.clone()
        else:
            for slot in range(n_actions):
                fast[f'{prefix}.{slot}.{rest}'] = param.clone()
    return fast


def _is_untied_key(key: str) -> bool:
    parts = key.split('.')
    prefix = parts[0]
    if prefix == 'gru_cell':
        return len(parts) == 3
    if prefix in HEAD_PREFIXES:
        return len(parts) == 4
    raise KeyError(f'unexpected equivariant parameter key: {key}')


def expand_fast_for_slot_call(
    fast_params: OrderedDict[str, torch.Tensor],
    *,
    n_actions: int = 4,
) -> OrderedDict[str, torch.Tensor]:
    """Map tied+untied fast dict onto UnsharedSlotPoolMAMLNet parameter names."""
    expanded: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, param in fast_params.items():
        prefix, rest = _split_param_key(key)
        if _is_untied_key(key):
            expanded[key] = param
        else:
            for slot in range(n_actions):
                expanded[f'{prefix}.{slot}.{rest}'] = param
    return expanded


def slot_weight_divergence(
    params: OrderedDict[str, torch.Tensor],
    *,
    n_actions: int = 4,
) -> dict[str, float]:
    """Mean pairwise L2 divergence across action slots (0 iff exactly S_N tied)."""
    expanded = expand_fast_for_slot_call(params, n_actions=n_actions)
    gru_vecs = [[] for _ in range(n_actions)]
    head_vecs = [[] for _ in range(n_actions)]
    for key, tensor in expanded.items():
        prefix, rest = _split_param_key(key)
        slot_str, _ = rest.split('.', 1)
        slot = int(slot_str)
        flat = tensor.detach().reshape(-1).to(torch.float64)
        if prefix == 'gru_cell':
            gru_vecs[slot].append(flat)
        else:
            head_vecs[slot].append(flat)

    def _mean_pair_l2(vecs_per_slot: list[list[torch.Tensor]]) -> float:
        if not vecs_per_slot[0]:
            return 0.0
        cats = [torch.cat(v) for v in vecs_per_slot]
        dists = []
        for i in range(n_actions):
            for j in range(i + 1, n_actions):
                dists.append(float((cats[i] - cats[j]).norm().item()))
        return float(np.mean(dists))

    total_vecs = [g + h for g, h in zip(gru_vecs, head_vecs)]
    return {
        'slot_gru_divergence': _mean_pair_l2(gru_vecs),
        'slot_head_divergence': _mean_pair_l2(head_vecs),
        'slot_total_divergence': _mean_pair_l2(total_vecs),
    }


def _ddqn_targets_untie(
    slot_template: UnsharedSlotPoolMAMLNet,
    target_net: nn.Module,
    batch: dict[str, torch.Tensor],
    expanded_params: OrderedDict[str, torch.Tensor],
    gamma: float = 1.0,
) -> torch.Tensor:
    with torch.no_grad():
        online = functional_call(slot_template, expanded_params, (batch['x'],))
        tq = target_net(batch['x'])
        nxt = tq[:, 1:].gather(-1, online[:, 1:].argmax(-1, keepdim=True)).squeeze(-1)
        live = torch.ones_like(batch['r'])
        live[:, -1] = 0.0
        return batch['r'] + gamma * live * nxt


def adapt_untie_parameters(
    shared_model: EquivariantMAMLNet,
    target_net: EquivariantMAMLNet,
    slot_template: UnsharedSlotPoolMAMLNet,
    support: dict[str, torch.Tensor],
    *,
    untie_mode: str = 'full',
    inner_steps: int = 2,
    inner_lr: float = 0.01,
    second_order: bool = False,
    max_inner_grad_norm: float = 5.0,
    gamma: float = 1.0,
    lambda_y: float = 1.5,
    lambda_r: float = 1.0,
    reward_scale: float = 1.0,
) -> OrderedDict[str, torch.Tensor]:
    """Run K-step smooth-clipped inner SGD in the untied per-slot parameter space."""
    if inner_steps < 1 or inner_lr <= 0 or max_inner_grad_norm <= 0:
        raise ValueError('positive inner steps, learning rate and clip norm required')
    n_actions = shared_model.n_actions
    shared_params = OrderedDict(shared_model.named_parameters())
    fast = untie_equiv_params(shared_params, n_actions=n_actions, mode=untie_mode)
    # Targets at K=0 are computed from the shared (equivariant) model + target net.
    targets = ddqn_targets(shared_model, target_net, support, gamma=gamma)
    for _ in range(inner_steps):
        call_params = expand_fast_for_slot_call(fast, n_actions=n_actions)
        loss = public_loss(
            slot_template, call_params, support, targets,
            lambda_y=lambda_y, lambda_r=lambda_r, reward_scale=reward_scale,
        )
        grads = torch.autograd.grad(
            loss, tuple(fast.values()), create_graph=second_order, allow_unused=True
        )
        grads = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(fast.values(), grads))
        sq = sum(g.square().sum() for g in grads)
        coef = (1.0 + sq / (max_inner_grad_norm ** 2)).rsqrt()
        fast = OrderedDict(
            (k, p - inner_lr * g * coef) for (k, p), g in zip(fast.items(), grads)
        )
        if not second_order:
            fast = OrderedDict((k, p.detach().requires_grad_()) for k, p in fast.items())
    return fast


def untie_maml_meta_step(
    shared_model: EquivariantMAMLNet,
    target_net: EquivariantMAMLNet,
    slot_template: UnsharedSlotPoolMAMLNet,
    task_batches: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]],
    *,
    untie_mode: str = 'full',
    second_order: bool = True,
    inner_steps: int = 2,
    inner_lr: float = 0.01,
    max_inner_grad_norm: float = 5.0,
    gamma: float = 1.0,
    lambda_y: float = 1.5,
    lambda_r: float = 1.0,
    reward_scale: float = 1.0,
    optimizer: torch.optim.Optimizer | None = None,
    tau: float = 0.05,
) -> dict:
    """Compute exact 2nd-order (or 1st-order projected) outer gradients onto shared_model."""
    if next(shared_model.parameters()).device.type != 'cpu' or not task_batches:
        raise ValueError('CPU and nonempty task batch required')
    n_actions = shared_model.n_actions
    shared_params = OrderedDict(shared_model.named_parameters())
    accumulated = {k: torch.zeros_like(p) for k, p in shared_params.items()}
    losses = []
    for support, query in task_batches:
        fast = adapt_untie_parameters(
            shared_model, target_net, slot_template, support,
            untie_mode=untie_mode, inner_steps=inner_steps, inner_lr=inner_lr,
            second_order=second_order, max_inner_grad_norm=max_inner_grad_norm,
            gamma=gamma, lambda_y=lambda_y, lambda_r=lambda_r, reward_scale=reward_scale,
        )
        call_params = expand_fast_for_slot_call(fast, n_actions=n_actions)
        targets = _ddqn_targets_untie(slot_template, target_net, query, call_params, gamma=gamma)
        loss = public_loss(
            slot_template, call_params, query, targets,
            lambda_y=lambda_y, lambda_r=lambda_r, reward_scale=reward_scale,
        )
        if second_order:
            grads = torch.autograd.grad(loss, tuple(shared_params.values()), allow_unused=True)
            for k, p, g in zip(shared_params, shared_params.values(), grads):
                accumulated[k] += (torch.zeros_like(p) if g is None else g.detach()) / len(task_batches)
        else:
            fgrads = torch.autograd.grad(loss, tuple(fast.values()), allow_unused=True)
            for fk, fp, fg in zip(fast, fast.values(), fgrads):
                g_val = torch.zeros_like(fp) if fg is None else fg.detach()
                prefix, rest = _split_param_key(fk)
                sk = f'{prefix}.{rest.split(".", 1)[1]}' if _is_untied_key(fk) else fk
                accumulated[sk] += g_val / len(task_batches)
        losses.append(loss.item())

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        for k, p in shared_params.items():
            p.grad = accumulated[k].clone()
        nn.utils.clip_grad_norm_(shared_model.parameters(), 5.0)
        optimizer.step()
        with torch.no_grad():
            for p, tp in zip(shared_model.parameters(), target_net.parameters()):
                tp.lerp_(p, tau)
    return {'loss': float(np.mean(losses)), 'grads': accumulated}


def _private_maps_for_tasks(tasks: np.ndarray, suite: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic derangement partner labeling matching study_forced_bridge.py."""
    perms = np.asarray(_TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS)
    m = len(perms)
    ids = np.asarray(tasks, dtype=np.int64) % m
    roles1 = perms[ids]
    roles2 = perms[(ids + 1) % m]
    inv1 = np.argsort(roles1, axis=1)
    local_to_physical = np.take_along_axis(inv1, roles2, axis=1)
    if np.any(roles1 == roles2):
        raise AssertionError('private partner numbering must be a derangement')
    physical_to_local = np.argsort(local_to_physical, axis=1)
    return roles1, local_to_physical, physical_to_local


def collect_pair_condition(
    model1: nn.Module | None,
    model2: nn.Module | None,
    suite: str,
    tasks: list[int] | np.ndarray,
    cfg: dict,
    seed: int,
    epsilon: float = 0.0,
    players: tuple[Player, Player] | None = None,
    condition: str = 'baseline_shared_labels',
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Live paired rollout supporting shared labels, private partner labels, and 1-turn cue.

    Each player's returned batch contains strictly its own public coordinate-frame
    observations and action/partner symbols.
    """
    if condition not in PART_A_CONDITIONS:
        raise ValueError(f'unknown condition: {condition}')
    tasks_arr = np.asarray(tasks, dtype=np.int64)
    n, horizon = len(tasks_arr), cfg['horizon']
    env = VectorizedSemanticGameEnv(n_sem_train=4, eval_suite=suite, batch_size=n, horizon=horizon, seed=seed)
    obs1, obs2 = env.reset(tasks_arr)
    perms = np.asarray(_TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS)
    roles1 = perms[tasks_arr % len(perms)]
    if condition == 'independent_partner_labels':
        roles1, local_to_phys, phys_to_local = _private_maps_for_tasks(tasks_arr, suite)
    else:
        local_to_phys = phys_to_local = None
    idx = np.arange(n)

    players = players or (Player(model1, n, seed + 13), Player(model2, n, seed + 29))
    for p in players:
        p.reset_hidden(n)

    batches = [dict(x=[], a=[], y=[], r=[], a_phys=[], y_phys=[]) for _ in range(2)]
    with torch.no_grad():
        for t in range(horizon):
            # Build each player's public observation in its own coordinate frame.
            o1_view = obs1
            if condition == 'independent_partner_labels':
                o2_view = {k: v.copy() for k, v in obs2.items()}
                valid = o2_view['prev_self_action'] >= 0
                o2_view['prev_self_action'][valid] = phys_to_local[idx[valid], o2_view['prev_self_action'][valid]]
            else:
                o2_view = obs2

            a1_local = players[0].act(o1_view, t, horizon, epsilon)
            a2_local = players[1].act(o2_view, t, horizon, epsilon)

            if condition == 'independent_partner_labels':
                a1_phys = a1_local
                a2_phys = local_to_phys[idx, a2_local]
            else:
                a1_phys = a1_local
                a2_phys = a2_local

            if condition == 'forced_turn1_high_eq_cue' and t == 0:
                a1_phys = (roles1 == 1).argmax(axis=1).astype(np.int64)
                a2_phys = a1_phys.copy()
                a1_local = a1_phys
                a2_local = a2_phys

            nxt1, nxt2, r1, r2 = env.step(a1_phys, a2_phys)
            if condition == 'independent_partner_labels':
                # P1 observes P2's raw private symbol (no shared semantics).
                nxt1 = {**nxt1, 'prev_opp_action': a2_local.copy()}

            views = (o1_view, o2_view)
            own_acts = (a1_local, a2_local)
            opp_syms = (a2_local, a1_local) if condition == 'independent_partner_labels' else (a2_phys, a1_phys)
            phys_acts = (a1_phys, a2_phys)
            phys_opps = (a2_phys, a1_phys)
            for i, (model, o_view, r_i) in enumerate(zip((model1, model2), views, (r1, r2))):
                x = (_encode(model, o_view, horizon, t) if model is not None else
                     torch.as_tensor(encode_sym_obs_batch(o_view, horizon=horizon, step_t=t)))
                batches[i]['x'].append(x)
                batches[i]['a'].append(torch.as_tensor(own_acts[i], dtype=torch.int64))
                batches[i]['y'].append(torch.as_tensor(opp_syms[i], dtype=torch.int64))
                batches[i]['r'].append(torch.as_tensor(r_i, dtype=x.dtype))
                batches[i]['a_phys'].append(torch.as_tensor(phys_acts[i], dtype=torch.int64))
                batches[i]['y_phys'].append(torch.as_tensor(phys_opps[i], dtype=torch.int64))

            obs1, obs2 = nxt1, nxt2

        # Terminal observation for full-history DDQN targets.
        o1_term = obs1
        if condition == 'independent_partner_labels':
            o2_term = {k: v.copy() for k, v in obs2.items()}
            valid = o2_term['prev_self_action'] >= 0
            o2_term['prev_self_action'][valid] = phys_to_local[idx[valid], o2_term['prev_self_action'][valid]]
        else:
            o2_term = obs2

        for i, (model, o_term) in enumerate(zip((model1, model2), (o1_term, o2_term))):
            x = (_encode(model, o_term, horizon, horizon) if model is not None else
                 torch.as_tensor(encode_sym_obs_batch(o_term, horizon=horizon, step_t=horizon)))
            batches[i]['x'].append(x)
            players[i].last = o_term

    return tuple({k: torch.stack(v, 1) for k, v in batch.items()} for batch in batches)


def _load_part_a_ablation(cfg: dict, method: str, seed: int) -> tuple[nn.Module, str]:
    sealed = method in (ABLATIONS[0], ABLATIONS[3])
    name = {ABLATIONS[0]: 'equiv_aux_yr_n4_b1', ABLATIONS[3]: 'onehot_aux_yr_s128_aug'}.get(method, method)
    folder = Path(cfg['sealed_dir'] if sealed else cfg['ablation_dir']) / 'fits' / f'{name}_seed{seed}'
    checkpoint = folder / 'checkpoint.pt'
    receipt = json.loads((folder / 'receipt.json').read_text())
    digest = _digest(checkpoint)
    if receipt.get('checkpoint_sha256') != digest or receipt.get('seed') != seed:
        raise ValueError(f'Part A checkpoint integrity mismatch: {checkpoint}')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    payload_seed = payload.get('seed', (payload.get('config') or {}).get('seed'))
    if payload_seed != seed:
        raise ValueError(f'Part A payload seed mismatch: {checkpoint}')
    rc = receipt.get('config') or {}
    pc = payload.get('config') or {}
    a = cfg['ablation']
    if sealed:
        expected = dict(
            arch='equivariant' if method == ABLATIONS[0] else 'onehot',
            hidden_dim=32 if method == ABLATIONS[0] else 128,
            n_sem_train=4, feedback='full', augment=method == ABLATIONS[3], horizon=cfg['horizon'],
            **{k: a[k] for k in (
                'n_iters', 'warmup_iters', 'batch_episodes', 'replay_capacity',
                'grad_steps_per_iter', 'minibatch_episodes', 'lr', 'gamma',
                'polyak_tau', 'aux_opp_weight', 'aux_r_weight',
            )},
        )
        norm = lambda d: {'augment': False, 'feedback': 'full', **d}
        if norm(pc) != norm(rc):
            raise ValueError(f'Part A sealed payload/receipt config mismatch: {checkpoint}')
        for k, v in expected.items():
            if norm(rc).get(k) != v:
                raise ValueError(f'Part A sealed contract mismatch on {k}: {checkpoint}')
    else:
        if pc != rc:
            raise ValueError(f'Part A ablation payload/receipt config mismatch: {checkpoint}')
        if rc.get('horizon') != cfg['horizon'] or rc.get('hidden_dim') != cfg['hidden_dim']:
            raise ValueError(f'Part A ablation horizon/hidden_dim mismatch: {checkpoint}')
        ra = rc.get('ablation') or {}
        for k in ('n_iters', 'warmup_iters', 'batch_episodes', 'replay_capacity',
                  'grad_steps_per_iter', 'minibatch_episodes', 'lr', 'gamma',
                  'polyak_tau', 'aux_opp_weight', 'aux_r_weight'):
            if ra.get(k) != a[k]:
                raise ValueError(f'Part A ablation contract mismatch on ablation.{k}: {checkpoint}')
    model = _base_make_model(method, cfg)
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model, digest


def _load_maml_model(cfg: dict, method: str, seed: int) -> tuple[nn.Module, nn.Module, str]:
    base_dir = cfg['output_dir'] if method in NEW_MAML_METHODS else cfg['ablation_dir']
    folder = Path(base_dir) / 'fits' / f'{method}_seed{seed}'
    checkpoint = folder / 'checkpoint.pt'
    receipt = json.loads((folder / 'receipt.json').read_text())
    digest = _digest(checkpoint)
    if receipt.get('checkpoint_sha256') != digest or receipt.get('seed') != seed:
        raise ValueError(f'MAML checkpoint integrity mismatch: {checkpoint}')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('seed') != seed:
        raise ValueError(f'MAML payload seed mismatch: {checkpoint}')
    if 'target_state_dict' not in payload:
        raise ValueError(f'MAML checkpoint missing mandatory target_state_dict: {checkpoint}')
    rc = receipt.get('config') or {}
    pc = payload.get('config') or {}
    if pc != rc:
        raise ValueError(f'MAML payload/receipt config mismatch: {checkpoint}')
    required_keys = (
        'horizon', 'hidden_dim', 'onehot_hidden_dim', 'maml_iterations',
        'maml_warmup_iters', 'meta_batch_tasks', 'support_episodes',
        'query_episodes', 'replay_capacity', 'inner_steps', 'inner_lr',
        'outer_lr', 'max_inner_grad_norm', 'lambda_y', 'lambda_r', 'gamma', 'tau',
    )
    for k in required_keys:
        if rc.get(k) != cfg[k]:
            raise ValueError(f'MAML contract mismatch on {k}: got {rc.get(k)} != {cfg[k]} ({checkpoint})')
    if receipt.get('offline_train_transitions') != transition_budget(cfg):
        raise ValueError(f'MAML transition budget mismatch: {checkpoint}')
    model = make_untie_model(method, cfg)
    target = deepcopy(model)
    model.load_state_dict(payload['state_dict'])
    target.load_state_dict(payload['target_state_dict'])
    model.eval()
    target.eval()
    return model, target, digest


def _fit_new_maml(job: tuple[dict, str, int, dict]) -> dict:
    cfg, method, seed, provenance = job
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    folder = Path(cfg['output_dir']) / 'fits' / f'{method}_seed{seed}'
    checkpoint, receipt_path = folder / 'checkpoint.pt', folder / 'receipt.json'
    contract = _fingerprint(dict(
        config={k: v for k, v in cfg.items() if k != 'workers'},
        method=method, seed=seed, provenance=provenance,
    ))
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['contract_sha256'] != contract or not checkpoint.exists() or
                receipt['checkpoint_sha256'] != _digest(checkpoint) or
                receipt['curve_sha256'] != _digest(folder / 'train_curve.csv')):
            raise ValueError(f'fit integrity mismatch: {folder}')
        return dict(method=method, resumed=True, **receipt)
    if checkpoint.exists():
        raise ValueError(f'unreceipted checkpoint: {checkpoint}')

    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    model = make_untie_model(method, cfg)
    target = deepcopy(model)
    untie_mode = untie_mode_for(method)
    slot_template = UnsharedSlotPoolMAMLNet(TOKEN_FEAT_DIM, cfg['hidden_dim'], 4) if untie_mode else None

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['outer_lr'])
    rng = np.random.default_rng(seed)
    pools: dict[int, dict[str, torch.Tensor]] = {}
    curve, task_stream = [], []
    transitions, hessian = 0, 0.0

    for it in range(cfg['maml_iterations']):
        eps = 1.0 if it < cfg['maml_warmup_iters'] else max(
            0.05,
            0.85 * (1.0 - (it - cfg['maml_warmup_iters']) / max(1.0, 0.8 * (cfg['maml_iterations'] - cfg['maml_warmup_iters']))),
        )
        tasks = rng.integers(64, size=cfg['meta_batch_tasks'])
        task_stream.append(tasks.tolist())
        batches, returns = [], []
        for j, task in enumerate(tasks):
            n = cfg['support_episodes'] + cfg['query_episodes']
            batch, _ = collect_pair_condition(
                model, None, 'in_dist', [int(task)] * n, cfg,
                seed * 100000 + it * cfg['meta_batch_tasks'] + j, eps,
                condition='baseline_shared_labels',
            )
            pub_batch = {k: batch[k] for k in ('x', 'a', 'y', 'r')}
            transitions += pub_batch['a'].numel()
            returns.extend(pub_batch['r'].sum(-1).tolist())
            t_key = int(task)
            pools[t_key] = {
                k: torch.cat((pools[t_key][k], v))[-cfg['replay_capacity']:] if t_key in pools else v
                for k, v in pub_batch.items()
            }
            support, query, _, _ = split_replay(pools[t_key], cfg['support_episodes'], cfg['query_episodes'], rng)
            batches.append((support, query))

        loss_value = 0.0
        if it >= cfg['maml_warmup_iters']:
            if untie_mode is not None:
                assert isinstance(model, EquivariantMAMLNet) and isinstance(target, EquivariantMAMLNet)
                assert slot_template is not None
                if it % cfg['diagnostic_every'] == 0:
                    exact = untie_maml_meta_step(
                        model, target, slot_template, batches,
                        untie_mode=untie_mode, second_order=True, **_options(cfg),
                    )
                    first = untie_maml_meta_step(
                        model, target, slot_template, batches,
                        untie_mode=untie_mode, second_order=False, **_options(cfg),
                    )
                    hessian = float(torch.cat([
                        (exact['grads'][k] - first['grads'][k]).flatten() for k in exact['grads']
                    ]).norm())
                loss_value = untie_maml_meta_step(
                    model, target, slot_template, batches,
                    untie_mode=untie_mode, second_order=True, optimizer=optimizer,
                    tau=cfg['tau'], **_options(cfg),
                )['loss']
            else:
                if it % cfg['diagnostic_every'] == 0:
                    exact = maml_meta_step(model, target, batches, second_order=True, **_options(cfg))
                    first = maml_meta_step(model, target, batches, second_order=False, **_options(cfg))
                    hessian = float(torch.cat([
                        (exact['grads'][k] - first['grads'][k]).flatten() for k in exact['grads']
                    ]).norm())
                loss_value = maml_meta_step(
                    model, target, batches, second_order=True, optimizer=optimizer,
                    tau=cfg['tau'], **_options(cfg),
                )['loss']

        curve.append(dict(
            iteration=it, transitions=transitions, loss=loss_value, epsilon=eps,
            mean_return=float(np.mean(returns)), median_return=float(np.median(returns)),
            hessian_grad_diff_norm=hessian,
        ))

    assert transitions == transition_budget(cfg)
    _atomic_torch(checkpoint, dict(
        state_dict=model.state_dict(), target_state_dict=target.state_dict(),
        config=cfg, seed=seed, git_commit=provenance['git_commit'],
    ))
    tmp = folder / 'train_curve.tmp'
    _write_csv(tmp, curve)
    tmp.replace(folder / 'train_curve.csv')
    receipt = dict(
        config=cfg, seed=seed, git_commit=provenance['git_commit'],
        contract_sha256=contract, checkpoint_sha256=_digest(checkpoint),
        curve_sha256=_digest(folder / 'train_curve.csv'),
        offline_train_transitions=transitions, wall_seconds=time.perf_counter() - start,
        task_stream_sha256=_fingerprint(task_stream),
        hessian_grad_diff_norm=hessian,
        outer_parameter_count=sum(p.numel() for p in model.parameters()),
    )
    _atomic_write_json(receipt_path, receipt)
    return dict(method=method, resumed=False, **receipt)


def _role_stats(a_phys: np.ndarray, b_phys: np.ndarray, roles: np.ndarray, horizon: int) -> tuple[float, float, float]:
    aa = np.take_along_axis(roles, a_phys, 1)
    bb = np.take_along_axis(roles, b_phys, 1)
    late = slice(12, None) if horizon > 12 else slice(None)
    high = float(((aa[:, late] == 1) & (bb[:, late] == 1)).mean())
    mutual = float(((aa[:, late] == bb[:, late]) & np.isin(aa[:, late], [1, 2])).mean())
    miscoord = float((((aa[:, :8] == 1) & (bb[:, :8] == 2)) | ((aa[:, :8] == 2) & (bb[:, :8] == 1))).mean())
    return high, mutual, miscoord


def _eval_part_a(job: tuple[dict, int]) -> list[dict]:
    cfg, seed = job
    torch.set_num_threads(1)
    seeds = cfg['seeds']
    seed2 = seeds[(seeds.index(seed) + 1) % len(seeds)]
    loaded, deps = {}, {}
    for s in (seed, seed2):
        for method in ABLATIONS:
            m, dig = _load_part_a_ablation(cfg, method, s)
            loaded[method, s] = m
            deps[f'{method}_{s}'] = dig

    path = Path(cfg['output_dir']) / 'eval' / f'part_a_seed{seed}.json'
    receipt_path = path.with_suffix('.receipt.json')
    contract = _fingerprint(dict(
        config={k: v for k, v in cfg.items() if k != 'workers'},
        part='part_a', seed=seed, dependencies=deps,
    ))
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if not path.exists() or saved['sha256'] != _digest(path) or saved['contract_sha256'] != contract:
            raise ValueError(f'Part A eval integrity mismatch: {path}')
        return json.loads(path.read_text())['rows']
    if path.exists():
        raise ValueError(f'unreceipted eval: {path}')

    n = cfg['n_eval_episodes']
    suite = 'unseen_family'
    n_rules = build_semantic_bank(eval_suite=suite)['n_rules']
    if n % n_rules:
        raise ValueError('n_eval_episodes must divide unseen_family rule count')
    tasks = np.tile(np.arange(n_rules), n // n_rules)
    roles = np.asarray(_TEST_PERMS)[tasks % len(_TEST_PERMS)]
    rows = []
    for ci, condition in enumerate(PART_A_CONDITIONS):
        crn = cfg['eval_seed_base'] + seed * 1000000 + ci * 100000
        for method in ABLATIONS + ('ucb',):
            m1 = None if method == 'ucb' else loaded[method, seed]
            m2 = None if method == 'ucb' else loaded[method, seed2]
            b1, b2 = collect_pair_condition(m1, m2, suite, tasks, cfg, crn, epsilon=0.0, condition=condition)
            r1, r2 = b1['r'].numpy(), b2['r'].numpy()
            p1, p2 = r1.sum(-1), r2.sum(-1)
            welfare = p1 + p2
            high, mutual, miscoord = _role_stats(b1['a_phys'].numpy(), b2['a_phys'].numpy(), roles, cfg['horizon'])
            rows.append(dict(
                part='part_a', condition=condition, suite=suite, seed=seed, partner_seed=seed2,
                instance=0, method=method, K=0,
                query_returns=welfare.tolist(), query_mean_return=float(welfare.mean()),
                query_median=float(np.median(welfare)),
                p1_return=float(p1.mean()), p2_return=float(p2.mean()),
                welfare_mean=float(welfare.mean()), welfare_median=float(np.median(welfare)),
                welfare_returns=welfare.tolist(),
                early_adaptation_auc=float(r1[:, :4].mean()),
                high_eq_late_rate=high, mutual_eq_late_rate=mutual, miscoord_early_rate=miscoord,
                online_eval_transitions=n * cfg['horizon'],
            ))

    _atomic_write_json(path, dict(config=cfg, seed=seed, git_commit=_git_commit(), dependencies=deps, rows=rows))
    _atomic_write_json(receipt_path, dict(
        sha256=_digest(path), contract_sha256=contract, dependencies=deps,
        seed=seed, git_commit=_git_commit(), config=cfg,
    ))
    return rows


def evaluate_untie_instance(
    model1: nn.Module | None,
    target1: nn.Module | None,
    model2: nn.Module | None,
    target2: nn.Module | None,
    method: str,
    k: int,
    cfg: dict,
    seed: int,
    suite: str,
    task: int,
    *,
    selfplay: bool = False,
    condition: str = 'baseline_shared_labels',
) -> dict:
    """Live K-shot support collection + independent inner adaptation + CRN query eval."""
    untie_mode = untie_mode_for(method)
    models = [deepcopy(model1), deepcopy(model2)]
    players = (Player(models[0], 1, seed + 13), Player(models[1], 1, seed + 29))
    support: list[list[dict[str, torch.Tensor]]] = [[], []]
    for episode in range(k):
        pair = collect_pair_condition(
            models[0], models[1], suite, [task], cfg, seed + episode,
            epsilon=cfg['eval_adapt_eps'], players=players, condition=condition,
        )
        for i in range(2):
            support[i].append({key: pair[i][key] for key in ('x', 'a', 'y', 'r')})

    deltas = [0.0, 0.0]
    divs = [
        {'slot_gru_divergence': 0.0, 'slot_head_divergence': 0.0, 'slot_total_divergence': 0.0},
        {'slot_gru_divergence': 0.0, 'slot_head_divergence': 0.0, 'slot_total_divergence': 0.0},
    ]
    eval_models: list[nn.Module | None] = [models[0], models[1]]
    for i, (orig_m, tgt) in enumerate(zip((model1, model2), (target1, target2))):
        if orig_m is None:
            continue
        if k > 0 and method != 'ucb_vs_ucb':
            merged = _merge(support[i])
            if untie_mode is not None:
                assert isinstance(orig_m, EquivariantMAMLNet) and isinstance(tgt, EquivariantMAMLNet)
                slot_net = UnsharedSlotPoolMAMLNet(TOKEN_FEAT_DIM, cfg['hidden_dim'], 4)
                fast = adapt_untie_parameters(
                    orig_m, tgt, slot_net, merged, untie_mode=untie_mode, **_options(cfg, evaluation=True),
                )
                expanded = expand_fast_for_slot_call(fast, n_actions=4)
                slot_net.load_state_dict({kk: vv.detach() for kk, vv in expanded.items()})
                slot_net.eval()
                eval_models[i] = slot_net
                players[i].model = slot_net
                base_expanded = expand_fast_for_slot_call(
                    untie_equiv_params(OrderedDict(orig_m.named_parameters()), n_actions=4, mode='full'),
                    n_actions=4,
                )
                deltas[i] = float(sum(
                    (expanded[kk].detach() - base_expanded[kk].detach()).square().sum() for kk in expanded
                ).sqrt().item())
                divs[i] = slot_weight_divergence(fast, n_actions=4)
            else:
                adapted = deepcopy(orig_m)
                fast = adapt_parameters(adapted, tgt, merged, **_options(cfg, evaluation=True))
                adapted.load_state_dict({kk: vv.detach() for kk, vv in fast.items()})
                adapted.eval()
                eval_models[i] = adapted
                players[i].model = adapted
                deltas[i] = float(sum(
                    (p.detach() - q.detach()).square().sum()
                    for p, q in zip(adapted.parameters(), orig_m.parameters())
                ).sqrt().item())
                if isinstance(adapted, (EquivariantMAMLNet, UnsharedSlotPoolMAMLNet)):
                    divs[i] = slot_weight_divergence(OrderedDict(adapted.named_parameters()), n_actions=4)
        else:
            if isinstance(orig_m, (EquivariantMAMLNet, UnsharedSlotPoolMAMLNet)):
                divs[i] = slot_weight_divergence(OrderedDict(orig_m.named_parameters()), n_actions=4)

    # Snapshot post-support player state (including UCB stats) so every query episode
    # evaluates from the exact post-support state without cross-query UCB drift.
    post_support_players = deepcopy(players)
    support_unique_p1 = (
        float(len(set(torch.cat([b['a'].reshape(-1) for b in support[0]]).tolist()))) / 4.0
        if k > 0 else 0.0
    )

    rewards, counterparts, early, high, mutual, miscoord = [], [], [], [], [], []
    query_seeds = [seed + 50000 + j for j in range(cfg['eval_query_episodes'])]
    perms = np.asarray(_TRAIN_PERMS if suite == 'in_dist' else _TEST_PERMS)
    roles = perms[int(task) % len(perms)][None, :]
    for qseed in query_seeds:
        q_players = deepcopy(post_support_players)
        for i, player in enumerate(q_players):
            player.rng = np.random.default_rng(qseed + (13 if i == 0 else 29))
            if player.model is None:
                player.policy._rng = np.random.default_rng(qseed + (13 if i == 0 else 29))
        p1, p2 = collect_pair_condition(
            eval_models[0], eval_models[1], suite, [task], cfg, qseed,
            epsilon=0.0, players=q_players, condition=condition,
        )
        rewards.extend(p1['r'].sum(-1).tolist())
        counterparts.extend(p2['r'].sum(-1).tolist())
        early.extend(p1['r'][:, :4].mean(-1).tolist())
        hi, mu, mi = _role_stats(p1['a_phys'].numpy(), p2['a_phys'].numpy(), roles, cfg['horizon'])
        high.append(hi)
        mutual.append(mu)
        miscoord.append(mi)

    s1 = sum(float(b['r'].sum()) for b in support[0])
    s2 = sum(float(b['r'].sum()) for b in support[1])
    welfare = (np.asarray(rewards) + np.asarray(counterparts)).tolist()
    return dict(
        query_returns=welfare if selfplay else rewards,
        p1_returns=rewards, p2_returns=counterparts,
        welfare_mean=float(np.mean(welfare)), welfare_median=float(np.median(welfare)),
        welfare_returns=welfare,
        p1_return=float(np.mean(rewards)), p2_return=float(np.mean(counterparts)),
        query_mean_return=float(np.mean(welfare if selfplay else rewards)),
        query_median=float(np.median(welfare if selfplay else rewards)),
        cumulative_cost_inclusive_return=s1 + sum(rewards),
        cumulative_cost_inclusive_welfare=s1 + s2 + sum(welfare),
        early_adaptation_auc=float(np.mean(early)),
        high_eq_late_rate=float(np.mean(high)),
        mutual_eq_late_rate=float(np.mean(mutual)),
        miscoord_early_rate=float(np.mean(miscoord)),
        param_delta_l2=deltas[0], p2_param_delta_l2=deltas[1],
        slot_gru_divergence=divs[0]['slot_gru_divergence'],
        slot_head_divergence=divs[0]['slot_head_divergence'],
        slot_total_divergence=divs[0]['slot_total_divergence'],
        support_action_coverage=support_unique_p1,
        online_eval_transitions=(k + cfg['eval_query_episodes']) * cfg['horizon'],
    )


def _eval_part_b(job: tuple[dict, int]) -> list[dict]:
    cfg, seed = job
    torch.set_num_threads(1)
    seeds = cfg['seeds']
    seed2 = seeds[(seeds.index(seed) + 1) % len(seeds)]
    loaded, deps = {}, {}
    for s in (seed, seed2):
        for method in ALL_MAML_METHODS:
            m, t, dig = _load_maml_model(cfg, method, s)
            loaded[method, s] = (m, t)
            deps[f'{method}_{s}'] = dig

    path = Path(cfg['output_dir']) / 'eval' / f'part_b_seed{seed}.json'
    receipt_path = path.with_suffix('.receipt.json')
    contract = _fingerprint(dict(
        config={k: v for k, v in cfg.items() if k != 'workers'},
        part='part_b', seed=seed, dependencies=deps,
    ))
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if not path.exists() or saved['sha256'] != _digest(path) or saved['contract_sha256'] != contract:
            raise ValueError(f'Part B eval integrity mismatch: {path}')
        return json.loads(path.read_text())['rows']
    if path.exists():
        raise ValueError(f'unreceipted eval: {path}')

    rows = []
    # 1) vs UCB on 3 held-out suites (unseen_perm, unseen_params, unseen_family)
    for si, suite in enumerate(SUITES[1:]):
        n_rules = build_semantic_bank(eval_suite=suite)['n_rules']
        rng = np.random.default_rng(cfg['eval_seed_base'] + si)
        tasks = np.resize(rng.permutation(n_rules), cfg['eval_task_instances'])
        crn_base = cfg['eval_seed_base'] + seed * 1000000 + si * 100000
        for method in ALL_MAML_METHODS + ('ucb_vs_ucb',):
            m1, t1 = (None, None) if method == 'ucb_vs_ucb' else loaded[method, seed]
            for instance, task in enumerate(tasks):
                for k in cfg['k_shots']:
                    metrics = evaluate_untie_instance(
                        m1, t1, None, None, method, k, cfg, crn_base + instance * 1000,
                        suite, int(task), selfplay=False, condition='baseline_shared_labels',
                    )
                    rows.append(dict(
                        part='part_b', regime='vs_ucb', condition='baseline_shared_labels',
                        suite=suite, seed=seed, partner_seed=seed2,
                        instance=instance, method=method, K=k, **metrics,
                    ))

    # 2) Cross-seed self-play on unseen_family under BOTH shared & private partner labels
    suite = 'unseen_family'
    n_rules = build_semantic_bank(eval_suite=suite)['n_rules']
    rng = np.random.default_rng(cfg['eval_seed_base'] + 2)
    tasks = np.resize(rng.permutation(n_rules), cfg['eval_task_instances'])
    for ci, condition in enumerate(SELFPLAY_CONDITIONS):
        crn_base = cfg['eval_seed_base'] + seed * 1000000 + (10 + ci) * 100000
        for method in ALL_MAML_METHODS + ('ucb_vs_ucb',):
            m1, t1 = (None, None) if method == 'ucb_vs_ucb' else loaded[method, seed]
            m2, t2 = (None, None) if method == 'ucb_vs_ucb' else loaded[method, seed2]
            for instance, task in enumerate(tasks):
                for k in cfg['k_shots']:
                    metrics = evaluate_untie_instance(
                        m1, t1, m2, t2, method, k, cfg, crn_base + instance * 1000,
                        suite, int(task), selfplay=True, condition=condition,
                    )
                    rows.append(dict(
                        part='part_b', regime='self_xseed', condition=condition,
                        suite=suite, seed=seed, partner_seed=seed2,
                        instance=instance, method=method, K=k, **metrics,
                    ))

    # 3) K=0 forced 1-turn HighEq cue check on unseen_family self-play
    crn_cue = cfg['eval_seed_base'] + seed * 1000000 + 20 * 100000
    for method in ALL_MAML_METHODS + ('ucb_vs_ucb',):
        m1, t1 = (None, None) if method == 'ucb_vs_ucb' else loaded[method, seed]
        m2, t2 = (None, None) if method == 'ucb_vs_ucb' else loaded[method, seed2]
        for instance, task in enumerate(tasks):
            metrics = evaluate_untie_instance(
                m1, t1, m2, t2, method, 0, cfg, crn_cue + instance * 1000,
                suite, int(task), selfplay=True, condition='forced_turn1_high_eq_cue',
            )
            rows.append(dict(
                part='part_b', regime='self_xseed', condition='forced_turn1_high_eq_cue',
                suite=suite, seed=seed, partner_seed=seed2,
                instance=instance, method=method, K=0, **metrics,
            ))

    _atomic_write_json(path, dict(config=cfg, seed=seed, git_commit=_git_commit(), dependencies=deps, rows=rows))
    _atomic_write_json(receipt_path, dict(
        sha256=_digest(path), contract_sha256=contract, dependencies=deps,
        seed=seed, git_commit=_git_commit(), config=cfg,
        online_eval_transitions=sum(r['online_eval_transitions'] for r in rows),
    ))
    return rows


def _aggregate_part_a(rows: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    lookup = {(r['condition'], r['seed'], r['method']): r for r in rows}
    methods_out, contrasts_out = [], []
    for condition in PART_A_CONDITIONS:
        for method in ABLATIONS + ('ucb',):
            group = [r for r in rows if r['condition'] == condition and r['method'] == method]
            vals = np.concatenate([r['query_returns'] for r in group])
            ref = np.concatenate([lookup[condition, r['seed'], 'ucb']['query_returns'] for r in group])
            methods_out.append(dict(
                condition=condition, suite='unseen_family', regime='self_xseed', method=method,
                n_seeds=len(cfg['seeds']), n_episodes=len(vals),
                welfare_mean=float(vals.mean()), welfare_median=float(np.median(vals)),
                win_rate_vs_ucb=float((vals > ref).mean()), tie_rate_vs_ucb=float((vals == ref).mean()),
                p1_return=float(np.mean([r['p1_return'] for r in group])),
                p2_return=float(np.mean([r['p2_return'] for r in group])),
                early_adaptation_auc=float(np.mean([r['early_adaptation_auc'] for r in group])),
                high_eq_late_rate=float(np.mean([r['high_eq_late_rate'] for r in group])),
                mutual_eq_late_rate=float(np.mean([r['mutual_eq_late_rate'] for r in group])),
                miscoord_early_rate=float(np.mean([r['miscoord_early_rate'] for r in group])),
            ))
        for left, right in PART_A_PAIRS:
            diffs = np.asarray([[
                np.asarray(lookup[condition, s, left]['query_returns']) -
                np.asarray(lookup[condition, s, right]['query_returns'])
            ] for s in cfg['seeds']])
            contrasts_out.append(dict(
                condition=condition, suite='unseen_family', regime='self_xseed',
                contrast=f'{left} - {right}',
                **_contrast(diffs, {**cfg, '_regime': 'self_xseed'}),
            ))
    return methods_out, contrasts_out


def _aggregate_part_b(rows: list[dict], cfg: dict, regime: str) -> tuple[list[dict], list[dict]]:
    sub = [r for r in rows if r['regime'] == regime]
    lookup = {(r['condition'], r['suite'], r['seed'], r['instance'], r['method'], r['K']): r for r in sub}
    methods_out, contrasts_out = [], []
    combos = list(dict.fromkeys((r['condition'], r['suite']) for r in sub))
    for condition, suite in combos:
        ks = sorted(set(r['K'] for r in sub if r['condition'] == condition and r['suite'] == suite))
        instances = sorted(set(r['instance'] for r in sub if r['condition'] == condition and r['suite'] == suite))
        for k in ks:
            for method in ALL_MAML_METHODS + ('ucb_vs_ucb',):
                group = [
                    lookup[condition, suite, s, i, method, k]
                    for s in cfg['seeds'] for i in instances
                    if (condition, suite, s, i, method, k) in lookup
                ]
                if not group:
                    continue
                vals = np.concatenate([r['query_returns'] for r in group])
                ref = np.concatenate([lookup[condition, suite, r['seed'], r['instance'], 'ucb_vs_ucb', k]['query_returns'] for r in group])
                welfare = np.concatenate([r['welfare_returns'] for r in group])
                gains = [
                    r['query_mean_return'] - lookup[condition, suite, r['seed'], r['instance'], method, 0]['query_mean_return']
                    for r in group
                ]
                metric_names = (
                    'p1_return', 'p2_return', 'welfare_mean', 'early_adaptation_auc',
                    'high_eq_late_rate', 'mutual_eq_late_rate', 'miscoord_early_rate',
                    'cumulative_cost_inclusive_return', 'cumulative_cost_inclusive_welfare',
                    'param_delta_l2', 'p2_param_delta_l2',
                    'slot_gru_divergence', 'slot_head_divergence', 'slot_total_divergence',
                    'support_action_coverage',
                )
                methods_out.append(dict(
                    condition=condition, suite=suite, regime=regime, K=k, method=method,
                    n_seeds=len(cfg['seeds']), n_query_episodes=len(vals),
                    query_mean_return=float(vals.mean()), query_median=float(np.median(vals)),
                    win_rate_vs_baseline=float((vals > ref).mean()),
                    tie_rate_vs_baseline=float((vals == ref).mean()),
                    adapt_gain_k_minus_0=float(np.mean(gains)),
                    welfare_median=float(np.median(welfare)),
                    **{m: float(np.mean([r[m] for r in group])) for m in metric_names},
                ))
            for left, right in MAML_CONTRAST_PAIRS:
                diffs = np.asarray([[
                    np.asarray(lookup[condition, suite, s, i, left, k]['query_returns']) -
                    np.asarray(lookup[condition, suite, s, i, right, k]['query_returns'])
                    for i in instances
                ] for s in cfg['seeds']])
                contrasts_out.append(dict(
                    condition=condition, suite=suite, regime=regime, K=k,
                    contrast=f'{left} - {right}',
                    **_contrast(diffs, {**cfg, '_regime': regime}),
                ))
    return methods_out, contrasts_out


def run_study(config: dict, workers: int | None = None, part: str = 'all') -> dict:
    defaults = json.loads((Path(__file__).resolve().parents[2] / 'configs/equiv_untie_maml.json').read_text())
    cfg = {**defaults, **config, 'ablation': {**defaults['ablation'], **config.get('ablation', {})}}
    if workers is not None:
        cfg['workers'] = workers
    if part not in ('all', 'part_a', 'part_b'):
        raise ValueError(f'unknown part: {part}')
    torch.set_num_threads(1)

    root = Path(cfg['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        git_commit=_git_commit(),
        source_sha256=_digest(__file__),
        dependencies_sha256={
            name: _digest(Path(__file__).parent / name)
            for name in (
                'study_equiv_maml_ablation.py', 'study_u3b_maml_vs_incontext.py',
                'agents/equivariant_drqn.py', 'envs/semantic_games.py',
            )
        },
    )
    contract = _fingerprint(dict(config={k: v for k, v in cfg.items() if k != 'workers'}, **provenance))
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['contract_sha256'] != contract:
            raise ValueError('manifest contract mismatch; choose fresh output_dir')
    else:
        manifest = dict(
            config=cfg, seeds=cfg['seeds'], timestamp_utc=datetime.now(timezone.utc).isoformat(),
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            contract_sha256=contract, **provenance,
            gate0={
                **_gate0(cfg),
                'study_scope_note': (
                    'Semantic games evaluate representation/equivariance and symmetry breaking, '
                    'not active-probing Gate 0 claims (verified separately on R3). '
                    'forced_turn1_high_eq_cue is a privileged diagnostic intervention.'
                ),
            },
            query_protocol='opponent_restored_post_support_crn',
        )
        _atomic_write_json(manifest_path, manifest)

    tables: dict[str, list[dict]] = {}
    fits: list[dict] = []

    if part in ('all', 'part_a'):
        eval_a_jobs = [(cfg, s) for s in cfg['seeds']]
        if cfg['workers'] == 1:
            eval_a = list(map(_eval_part_a, eval_a_jobs))
        else:
            with ProcessPoolExecutor(cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
                eval_a = list(pool.map(_eval_part_a, eval_a_jobs))
        rows_a = [r for grp in eval_a for r in grp]
        ma, ca = _aggregate_part_a(rows_a, cfg)
        tables['ablation_private_label_methods'] = ma
        tables['ablation_private_label_contrasts'] = ca

    if part in ('all', 'part_b'):
        fit_jobs = [(cfg, m, s, provenance) for m in NEW_MAML_METHODS for s in cfg['seeds']]
        eval_b_jobs = [(cfg, s) for s in cfg['seeds']]
        if cfg['workers'] == 1:
            fits = list(map(_fit_new_maml, fit_jobs))
            eval_b = list(map(_eval_part_b, eval_b_jobs))
        else:
            with ProcessPoolExecutor(cfg['workers'], mp_context=mp.get_context('spawn')) as pool:
                fits = list(pool.map(_fit_new_maml, fit_jobs))
                eval_b = list(pool.map(_eval_part_b, eval_b_jobs))
        rows_b = [r for grp in eval_b for r in grp]
        for regime, prefix in (('vs_ucb', 'untie_maml_vs_ucb'), ('self_xseed', 'untie_maml_selfplay')):
            mb, cb = _aggregate_part_b(rows_b, cfg, regime)
            tables[f'{prefix}_methods'] = mb
            tables[f'{prefix}_contrasts'] = cb

    dest = Path(cfg['results_dir'])
    (dest / 'tables').mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        p = dest / 'tables' / f'{name}.csv'
        tmp = p.with_suffix('.tmp')
        _write_csv(tmp, table)
        tmp.replace(p)

    summary = dict(
        config=cfg, fits=fits, tables=tables,
        maml_offline_transitions_per_trained_method=transition_budget(cfg),
        selfplay_inference_caveat='Cyclic cross-seed pairs overlap; intervals are descriptive',
    )
    _atomic_write_json(root / 'summary.json', summary)
    _atomic_write_json(dest / 'manifest.json', manifest)
    _atomic_write_json(dest / 'summary.json', summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/equiv_untie_maml.json')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--part', choices=('all', 'part_a', 'part_b'), default='all')
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()), args.workers, args.part)


if __name__ == '__main__':
    main()
