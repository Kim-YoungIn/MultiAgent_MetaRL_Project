"""U3-A: exact bilevel auxiliary discovery with paired public-policy evaluation.

Virtual SGD diagnostics measure post-inner held-out TD loss; real updates use Adam.
"""
from collections import OrderedDict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from mamrl.study_exp4b_compact import compute_recurrent_double_dqn_targets
from mamrl.study_exp6_ordinal import HEADS, recurrent_double_dqn_targets


class FunctionalAuxAdapter(nn.Module):
    """Expose the network and candidate heads through one functional forward."""
    def __init__(self, model, track):
        super().__init__()
        if track not in ('r3', 'ordinal'):
            raise ValueError('unknown track')
        self.model, self.track = model, track

    def forward(self, batch):
        q, h = self.model(batch['x'])
        a, y, r = batch['a'], batch['y'], batch['r']
        if self.track == 'r3':
            ha = torch.cat((h, F.one_hot(a, self.model.n_actions).to(h.dtype)), -1)
            n = self.model.n_symbols
            ce = lambda p, z: F.cross_entropy(p.reshape(-1, n), z.reshape(-1), reduction='none').reshape_as(z)
            losses = [ce(self.model.pred_y(ha), y),
                      (self.model.pred_r(ha).squeeze(-1) - r / self.model.r_scale).square() * self.model.r_scale,
                      ce(self.model.pred_noise1(ha), batch['z1']),
                      (self.model.pred_noise2(ha).squeeze(-1) - batch['z2']).square()]
        else:
            ha = torch.cat((h[:, :-1], F.one_hot(a, 4).to(h.dtype)), -1)
            p = [getattr(self.model, name)(ha) for name in HEADS]
            ce = lambda z, v: F.cross_entropy(z.transpose(1, 2), v, reduction='none')
            next_r, next_y = F.pad(r[:, 1:], (0, 1)), F.pad(y[:, 1:], (0, 1))
            valid = torch.ones_like(r); valid[:, -1] = 0
            losses = [ce(p[0], y), (p[1].squeeze(-1) - r / 3).square(),
                      (p[2].squeeze(-1) - (r + next_r) / 6).square() * valid,
                      F.binary_cross_entropy_with_logits(p[3].squeeze(-1), (next_y != y).to(r.dtype), reduction='none') * valid,
                      F.binary_cross_entropy_with_logits(p[4].squeeze(-1), batch['z_bern'], reduction='none'),
                      ce(p[5], y[batch['z_shuf_idx']])]
        return q, h, torch.stack(losses, -1)


def split_indices(size, batch_size, rng, same_batch=False):
    """Sample episode indices without replacement; require sufficient replay."""
    n = batch_size if same_batch else 2 * batch_size
    if size < n or batch_size < 1:
        raise ValueError('insufficient replay for requested split')
    idx = rng.choice(size, n, replace=False)
    return idx[:batch_size], idx[:batch_size].copy() if same_batch else idx[batch_size:]


def sample_ordinal_distractors(batch, generator=None):
    """Draw once; pass the returned labels unchanged to every virtual step."""
    r = batch['r']
    return dict(z_bern=torch.bernoulli(torch.full_like(r, .5), generator=generator),
                z_shuf_idx=torch.randperm(r.shape[0], generator=generator, device=r.device))


def _targets(adapter, target, batch, gamma):
    with torch.no_grad():
        q, _ = adapter.model(batch['x'])
        if adapter.track == 'r3':
            return compute_recurrent_double_dqn_targets(q, target, batch['x'], batch['r'], gamma)
        dones = torch.zeros_like(batch['r']); dones[:, -1] = 1
        return recurrent_double_dqn_targets(q, target, batch['x'], batch['r'], gamma, dones)


def _td(q, batch, targets, track):
    if track == 'ordinal':
        q = q[:, :-1]
    return F.smooth_l1_loss(q.gather(-1, batch['a'].unsqueeze(-1)).squeeze(-1), targets)


def bilevel_meta_step(adapter, target, train, val, meta, *, inner_steps=1, inner_lr=.01,
                      aux_scale=1., max_inner_grad_norm=5., gamma=1., floor=1e-4,
                      optimizer=None, create_graph=True):
    """Return exact outer loss and gradients, optionally applying a meta optimizer.

    `meta` is a 1-D logits Parameter or a DynamicGate. No meta-parameter is in
    the inner parameter dictionary. Targets and distractor labels are fixed.
    """
    if inner_steps not in (1, 2):
        raise ValueError('inner_steps must be 1 or 2')
    if next(adapter.parameters()).device.type != 'cpu':
        raise ValueError('CPU is required for GRU higher-order derivatives')
    params = OrderedDict((k, p) for k, p in adapter.named_parameters() if not k.startswith('model.gate.'))
    meta_params = (meta,) if isinstance(meta, nn.Parameter) else tuple(meta.parameters())
    if {id(p) for p in params.values()} & {id(p) for p in meta_params}:
        raise ValueError('inner and meta parameters must be disjoint')
    tr_target, val_target = _targets(adapter, target, train, gamma), _targets(adapter, target, val, gamma)
    with torch.no_grad():
        initial_q, _ = adapter.model(val['x'])
        before = _td(initial_q, val, val_target, adapter.track).item()
    fast = params
    weights = None
    for step in range(inner_steps):
        q, h, aux = functional_call(adapter, fast, (train,), strict=False)
        if isinstance(meta, nn.Parameter):
            n = meta.numel()
            weights = floor + (1 - n * floor) * meta.softmax(-1)
        else:
            weights = meta(h[:, :-1] if adapter.track == 'ordinal' else h)
        loss = _td(q, train, tr_target, adapter.track) + aux_scale * (aux * weights).sum(-1).mean()
        # The optional truncated variant exists solely to audit the HVP.
        grads = torch.autograd.grad(loss, tuple(fast.values()), create_graph=create_graph or step > 0, allow_unused=True)
        present = [g for g in grads if g is not None]
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in present]))
        coef = (max_inner_grad_norm / (norm + 1e-12)).clamp(max=1.)
        fast = OrderedDict((k, p if g is None else p - inner_lr * g * coef)
                           for (k, p), g in zip(fast.items(), grads))
    q_val, _, _ = functional_call(adapter, fast, (val,), strict=False)
    outer = _td(q_val, val, val_target, adapter.track)
    meta_grads = torch.autograd.grad(outer, meta_params, allow_unused=False)
    grad_norm = torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in meta_grads])).item()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        for p, g in zip(meta_params, meta_grads):
            p.grad = g.detach().clone()
        nn.utils.clip_grad_norm_(meta_params, 5.)
        optimizer.step()
        if isinstance(meta, nn.Parameter):
            with torch.no_grad(): meta.clamp_(-6., 6.)
    return dict(meta_loss=outer.detach(), meta_grads=tuple(g.detach() for g in meta_grads),
                val_td_loss_before=before, val_td_loss_after=outer.item(),
                val_td_delta=outer.item() - before, meta_grad_norm=grad_norm,
                learned_weights=weights.detach())


# Study orchestration deliberately reuses the original collectors and evaluators.
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import platform

from mamrl import study_exp4b_compact as r3
from mamrl import study_exp6_ordinal as ordinal
from mamrl.eval.exact_dp import ExactDelayedDP, run_gate0_audit

R3_BASE = ('drqn_vanilla', 'drqn_aux_yr', 'drqn_aux_uniform', 'drqn_aux_discovery')
R3_NEW = ('bilevel_global_m1', 'bilevel_global_m2', 'bilevel_samebatch_m1')
ORD_BASE = ('aux_yr', 'uniform', 'global_gate', 'dyn_gate', 'masked', 'prior_only')
ORD_NEW = ('bilevel_global_m1', 'bilevel_global_m2', 'bilevel_dyn_m1', 'bilevel_dyn_m1_samebatch')
FAMILIES = tuple(ordinal.FAMILIES)  # F2 is grim_public_goods in the actual Exp 6B contract.


def _weights(meta, h, floor):
    if isinstance(meta, nn.Parameter):
        return floor + (1 - meta.numel() * floor) * meta.softmax(-1)
    return meta(h)


def inner_parameters(model):
    """Dynamic gate is updated exclusively by the outer optimizer."""
    return [p for name, p in model.named_parameters() if not name.startswith('gate.')]


def _r3_spec(cfg, arm, seed):
    strategy = dict(zip(R3_BASE, ('none', 'yr', 'uniform', 'discovery'))).get(arm, 'uniform')
    return r3.TrainSpec(env_kind='r3', method=arm, variant='rl2', aux_strategy=strategy,
                        mask_k=4, seed=seed, **cfg)


def _collect_r3(model, cfg, rng, epsilon, env):
    b, tlen = cfg['batch_episodes'], cfg['horizon']
    obs = env.reset(); hidden = torch.zeros(1, b, cfg['hidden_dim'])
    xs, acts, ys, rs = [], [], [], []
    # Match original distractor draws and collection RNG order.
    z1 = rng.integers(0, 4, (b, tlen), dtype=np.int64)
    z2 = rng.standard_normal((b, tlen)).astype('float32')
    with torch.no_grad():
        for t in range(tlen):
            x = r3.encode_public_obs(obs, n_actions=8, n_symbols=4, r_scale=2.,
                                     horizon=tlen, step_t=t, variant='rl2', mask_k=4)
            q, hidden = model.step(torch.from_numpy(x).unsqueeze(1), hidden)
            if epsilon >= 1:
                a = rng.integers(0, 8, size=b, dtype=np.int64)
            else:
                explore = rng.random(b) < epsilon
                a = np.where(explore, rng.integers(0, 8, size=b), q.argmax(-1).numpy())
            obs, reward, _, y = env.step(a)
            xs.append(x); acts.append(a); ys.append(y); rs.append(reward)
    return dict(x=np.stack(xs, 1), a=np.stack(acts, 1), y=np.stack(ys, 1),
                r=np.stack(rs, 1).astype('float32'), z1=z1, z2=z2)


def _batch(pools, size, rng, same, split=True):
    """Family keys are sampler metadata; only public tensors reach the learner."""
    trains, vals = [], []
    for pool in pools:
        if split:
            a, b = split_indices(len(pool['x']), size, rng, same)
        else:
            a = b = rng.integers(len(pool['x']), size=size)
        trains.append({k: torch.from_numpy(v[a]) for k, v in pool.items()})
        vals.append({k: torch.from_numpy(v[b]) for k, v in pool.items()})
    def merge(parts):
        batch = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        if 'z1' not in batch: batch.update(sample_ordinal_distractors(batch))
        return batch
    return merge(trains), merge(vals)


def _snr(grads):
    if not grads: return None
    g = np.stack(grads)
    return float(np.mean(np.abs(g.mean(0)) / (g.std(0) + 1e-8)))


def _correlation(pairs):
    p = np.asarray(pairs, dtype=float).reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 3 or np.any(p.std(0) == 0): return None
    return float(np.corrcoef(p.T)[0, 1])


def _eval_arm(arm):
    return 'dyn_gate' if arm.startswith('bilevel_dyn') else ('global_gate' if arm.startswith('bilevel') else arm)


def _probe(model, track, arm, seed, cfg, local):
    if track == 'r3':
        return float(r3._eval_r3_model(model, variant='rl2', horizon=local['horizon'],
                     n_eval=cfg['probe_episodes'], seed=cfg['probe_seed_base'] + seed)['total_return'].mean())
    probe_cfg = dict(local, n_eval_episodes=cfg['probe_episodes'], eval_seed_base=cfg['probe_seed_base'])
    return float(np.mean([ordinal.evaluate(probe_cfg, f, _eval_arm(arm), seed,
                       local['horizon'], model=model)['totals'].mean() for f in FAMILIES]))


def train_bilevel(cfg, track, arm, seed, local):
    torch.manual_seed(seed); torch.set_num_threads(1)
    is_r3 = track == 'r3'
    rng = np.random.default_rng(seed + 37 if is_r3 else seed)
    model = r3.AuxDiscoveryQNet(15, local['hidden_dim'], 8, 4, 2.) if is_r3 else ordinal.OrdinalAuxDRQN()
    target = deepcopy(model); adapter = FunctionalAuxAdapter(model, track)
    dynamic = arm.startswith('bilevel_dyn')
    if dynamic:
        # Uniform initial gate, including iteration 1 before disjoint replay exists.
        nn.init.zeros_(model.gate.layer.weight); nn.init.zeros_(model.gate.layer.bias)
    meta = model.gate if dynamic else nn.Parameter(torch.zeros(4 if is_r3 else 6))
    opt = torch.optim.Adam(inner_parameters(model), lr=local['lr'])
    meta_opt = torch.optim.Adam(meta.parameters() if dynamic else [meta],
                               lr=cfg['meta_lr_dyn' if dynamic else 'meta_lr_global'])
    replay = {f: [] for f in (('r3',) if is_r3 else FAMILIES)}
    env = r3.VectorizedDelayedResponseEnv(regime='R3', batch_size=local['batch_episodes'],
                                        horizon=local['horizon'], seed=seed + 19) if is_r3 else None
    curves, grads, probes, deltas = [], [], [], []
    steps = 2 if arm.endswith('m2') else 1
    same = 'samebatch' in arm
    every = cfg['r3_meta_every' if is_r3 else 'ordinal_meta_every']
    updates = 0; meta_count = 0; last = {}; final_weights = np.full(4 if is_r3 else 6, 1 / (4 if is_r3 else 6))
    for it in range(1, local['n_iters'] + 1):
        iteration_start = time.perf_counter()
        if is_r3:
            eps = 1. if it <= local['warmup_iters'] else max(.05, .9 * (1 - (it-local['warmup_iters']) / max(1., .8*(local['n_iters']-local['warmup_iters']))))
        else:
            eps = max(local['eps_end'], local['eps_start'] * (1-(it-1)/max(1, local['n_iters']-1)))
        pools = []
        for f in replay:
            if is_r3:
                data = _collect_r3(model, local, rng, eps, env)
            else:
                data = dict(zip(('x', 'a', 'y', 'r'), ordinal._collect(model, f, local, rng, eps, 'full')))
            replay[f].append(data)
            if not is_r3: replay[f] = replay[f][-local['replay_batches']:]
            pool = {k: np.concatenate([b[k] for b in replay[f]]) for k in data}
            if is_r3:
                pool = {k: v[-local['replay_capacity']:] for k, v in pool.items()}
                replay[f] = [pool]
            pools.append(pool)
        if min(len(p['x']) for p in pools) < local['minibatch_episodes']: continue
        iteration_meta = None
        for g_step in range(local['grad_steps_per_iter']):
            ready = min(len(p['x']) for p in pools) >= (1 if same else 2)*local['minibatch_episodes']
            post_warmup = not is_r3 or it > local['warmup_iters']
            if ready and post_warmup and g_step == 0 and updates % every == 0:
                tr, val = _batch(pools, local['minibatch_episodes'], rng, same)
                last = bilevel_meta_step(adapter, target, tr, val, meta, inner_steps=steps,
                    inner_lr=cfg['inner_lr'], aux_scale=local['aux_scale' if is_r3 else 'aux_weight'],
                    max_inner_grad_norm=cfg['max_inner_grad_norm'], gamma=local['gamma'],
                    floor=cfg['gate_floor'], optimizer=meta_opt)
                grads.append(torch.cat([g.flatten() for g in last['meta_grads']]).numpy())
                iteration_meta = last; meta_count += 1; deltas.append(last['val_td_delta'])
            tr, _ = _batch(pools, local['minibatch_episodes'], rng, same, split=False)
            q, h, aux = adapter(tr)
            w = _weights(meta, h[:, :-1] if not is_r3 else h, cfg['gate_floor']).detach()
            loss = _td(q, tr, _targets(adapter, target, tr, local['gamma']), track)
            loss = loss + local['aux_scale' if is_r3 else 'aux_weight'] * (aux * w).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(inner_parameters(model), 5.); opt.step()
            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()): tp.lerp_(p, .05)
                if not is_r3 and not dynamic: model.global_weights.copy_(_weights(meta, None, cfg['gate_floor']))
            final_weights = w.reshape(-1, w.shape[-1]).mean(0).numpy() if w.ndim > 1 else w.numpy()
            updates += 1
        row = dict(iteration=it, meta_steps=meta_count, outer_grad_snr=_snr(grads),
                   learned_weights=json.dumps(final_weights.tolist()), noise_weight_mass=float(final_weights[-2:].sum()))
        row.update({k: last.get(k) for k in ('val_td_loss_before', 'val_td_loss_after', 'val_td_delta', 'meta_grad_norm')})
        if it % cfg['probe_every'] == 0:
            # Independent public rollouts; probe data never enters replay or optimization.
            probe_return = _probe(model.eval(), track, arm, seed, cfg, local)
            row['probe_return'] = probe_return
            row['probe_val_td_loss_before'] = iteration_meta['val_td_loss_before'] if iteration_meta else None
            if iteration_meta: probes.append((iteration_meta['val_td_loss_before'], probe_return))
        row['iteration_wall_s'] = time.perf_counter() - iteration_start
        curves.append(row)
    if not is_r3:
        ev_cfg = dict(local, n_eval_episodes=cfg['probe_episodes'], eval_seed_base=cfg['probe_seed_base'])
        final_weights = np.mean([ordinal.evaluate(ev_cfg, f, _eval_arm(arm), seed, local['horizon'], model=model)['gates'] for f in FAMILIES], 0)
    metrics = dict(learned_weights=final_weights.tolist(), noise_weight_mass=float(final_weights[-2:].sum()),
                   outer_grad_snr=_snr(grads), val_td_return_corr=_correlation(probes), meta_steps=meta_count,
                   mean_val_td_delta=float(np.mean(deltas)) if deltas else None,
                   offline_train_transitions=local['n_iters']*local['batch_episodes']*local['horizon']*len(replay))
    metrics.update({k: last.get(k) for k in ('val_td_loss_before', 'val_td_loss_after', 'val_td_delta', 'meta_grad_norm')})
    return model.eval(), curves, metrics


def _model(track, local):
    return r3.AuxDiscoveryQNet(15, local['hidden_dim'], 8, 4, 2.) if track == 'r3' else ordinal.OrdinalAuxDRQN()


def _load_verified(path, track, arm, seed, local, require_receipt=True):
    receipt_path = path / 'receipt.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if ordinal._sha(path / 'checkpoint.pt') != receipt['checkpoint_sha256']:
            raise ValueError(f'checkpoint hash mismatch: {path}')
    elif require_receipt:
        raise FileNotFoundError(f'missing receipt.json: {path}')
    else:
        receipt = {}
    payload = torch.load(path / 'checkpoint.pt', map_location='cpu', weights_only=True)
    if track == 'r3':
        spec = payload.get('spec', {})
        if spec.get('seed') != seed or spec.get('method') != arm: raise ValueError('R3 checkpoint identity mismatch')
        if any(spec.get(k) != v for k, v in asdict(_r3_spec(local, arm, seed)).items()):
            raise ValueError('R3 checkpoint training configuration mismatch')
    elif payload.get('seed') != seed or payload.get('arm') != arm:
        raise ValueError('ordinal checkpoint identity mismatch')
    elif any(payload['config'].get(k) != local.get(k) for k in (
            'horizon', 'n_iters', 'batch_episodes', 'minibatch_episodes', 'grad_steps_per_iter',
            'replay_batches', 'lr', 'gamma', 'aux_weight', 'mask_k', 'polyak_tau',
            'eps_start', 'eps_end', 'max_grad_norm', 'gate_loss_weight')):
        raise ValueError('ordinal checkpoint training configuration mismatch')
    model = _model(track, local); model.load_state_dict(payload['state_dict'])
    return model.eval(), receipt


def _fit(job):
    cfg, track, arm, seed, local, commit = job
    torch.set_num_threads(1)
    path = Path(cfg['output_dir']) / 'fits' / f'{track}_{arm}_seed{seed}'
    if (path / 'receipt.json').exists():
        _, info = _load_verified(path, track, arm, seed, local)
        if info['config'] != cfg: raise ValueError(f'resume configuration mismatch: {path}')
        return dict(track=track, arm=arm, seed=seed, resumed=True)
    path.mkdir(parents=True, exist_ok=True)
    base = arm in (R3_BASE if track == 'r3' else ORD_BASE)
    source_root = cfg['r3_import_dir' if track == 'r3' else 'ordinal_import_dir']
    source_path = Path(source_root) / 'fits' / (f'r3_{arm}_seed{seed}' if track == 'r3' else f'6b_mixed_{arm}_seed{seed}')
    start = time.perf_counter(); source = 'trained'; imported_hash = None
    if base and (source_path / 'checkpoint.pt').exists():
        model, original = _load_verified(source_path, track, arm, seed, local, require_receipt=(track != 'r3'))
        metrics = deepcopy(original.get('meta', original)); curve = []
        if track == 'r3':
            payload = torch.load(source_path / 'checkpoint.pt', map_location='cpu', weights_only=True)
            metrics.update(payload['meta'])
        if track == 'r3':
            metrics.update(learned_weights=metrics.get('final_gate_weights'))
        source = 'imported'; imported_hash = ordinal._sha(source_path / 'checkpoint.pt')
    elif base and track == 'r3':
        model, metrics = r3._train_aux_drqn(_r3_spec(local, arm, seed)); curve = []
        metrics['learned_weights'] = metrics['final_gate_weights']
    elif base:
        model, curve, metrics = ordinal.train_agent(local, arm, FAMILIES, seed)
    else:
        model, curve, metrics = train_bilevel(cfg, track, arm, seed, local)
    # Save self-contained normalized artifacts; retain the imported checkpoint byte-for-byte.
    checkpoint = path / 'checkpoint.pt'; tmp = checkpoint.with_suffix('.pt.tmp')
    if source == 'imported': shutil.copyfile(source_path / 'checkpoint.pt', tmp)
    else:
        payload = dict(state_dict=model.state_dict(), arm=arm, seed=seed, config=local, git_commit=commit)
        if track == 'r3': payload.update(spec=asdict(_r3_spec(local, arm, seed)), meta=metrics)
        if arm.startswith('bilevel_global') or arm == 'bilevel_samebatch_m1': payload['meta_logits_weights'] = metrics['learned_weights']
        torch.save(payload, tmp)
    tmp.replace(checkpoint)
    ordinal._csv(path / 'train_curve.csv', curve)
    # Explicit metadata takes precedence over inherited legacy receipt fields.
    info = dict(metrics)
    info.update(config=cfg, local_config=local, git_commit=commit, seed=seed, arm=arm, source=source,
                source_path=str(source_path) if source == 'imported' else None,
                source_checkpoint_sha256=imported_hash, checkpoint_sha256=ordinal._sha(checkpoint),
                wall_s=time.perf_counter()-start,
                val_td_loss_after_definition='Held-out TD loss after virtual inner SGD step(s), before any real Adam update.')
    ordinal._json(path / 'receipt.json', info)
    return dict(track=track, arm=arm, seed=seed, resumed=False, wall_s=info['wall_s'])


def _r3_layer1(model, local, n, seed):
    """Exact K=4 audit using public (previous own action, observed opponent action)."""
    env = r3.VectorizedDelayedResponseEnv(regime='R3', batch_size=n, horizon=local['horizon'], seed=seed)
    obs = env.reset(theta=np.tile(np.arange(4), n//4+1)[:n])
    hidden = torch.zeros(1, n, local['hidden_dim']); histories = [[] for _ in range(n)]
    with torch.no_grad():
        for t in range(min(4, local['horizon'])):
            prev = obs['prev_self_action'].copy()
            # Environment's initial public state is S, even though encoder starts at -1.
            if t == 0: prev[:] = 0
            x = r3.encode_public_obs(obs, n_actions=8, n_symbols=4, r_scale=2., horizon=local['horizon'], step_t=t)
            q, hidden = model.step(torch.from_numpy(x).unsqueeze(1), hidden)
            obs, _, _, y = env.step(q.argmax(-1).numpy())
            for i in range(n): histories[i].append((int(prev[i]), int(y[i])))
    dp = ExactDelayedDP('R3'); masks = [dp.exact_posterior_mask(h) for h in histories]
    return dict(rule_id_rate_k4=float(np.mean([m.bit_count() == 1 for m in masks])),
                L1_commit_k4=float(np.mean([float(dp.commitment_value(max(0, local['horizon']-4), 0, m)) for m in masks])))


def _diagnostics(infos):
    keys = ('outer_grad_snr', 'mean_val_td_delta', 'val_td_return_corr')
    result = {k: _mean_present([i.get(k) for i in infos]) for k in keys}
    result['source'] = '+'.join(sorted({i['source'] for i in infos}))
    return result


def _mean_present(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def _pairs(track):
    if track == 'r3':
        return [(a, b) for a in R3_NEW[:2] for b in (*R3_BASE[1:], R3_NEW[2])] + [(R3_NEW[1], R3_NEW[0])]
    return [(a, b) for a in ORD_NEW[:3] for b in ('global_gate', 'dyn_gate', 'uniform', 'aux_yr', ORD_NEW[3])] + [(ORD_NEW[1], ORD_NEW[0])]


def _tables(cfg, locals_):
    tables = {name: [] for name in ('r3_bilevel_methods', 'r3_bilevel_contrasts', 'exp6b_bilevel_methods', 'exp6b_bilevel_gates', 'exp6b_bilevel_contrasts')}
    for track, arms in (('r3', R3_BASE+R3_NEW), ('ordinal', ORD_BASE+ORD_NEW)):
        local = locals_[track]; cache = {}; infos_by_arm = {}
        for arm in arms:
            models, infos = [], []
            for seed in cfg['seeds']:
                model, info = _load_verified(Path(cfg['output_dir'])/'fits'/f'{track}_{arm}_seed{seed}', track, arm, seed, local)
                models.append(model); infos.append(info)
            infos_by_arm[arm] = infos
            if track == 'r3':
                bundles = [r3._eval_r3_model(m, variant='rl2', horizon=local['horizon'], n_eval=cfg['n_eval_episodes'], seed=cfg['eval_seed_base']+s) for m, s in zip(models, cfg['seeds'])]
                values = np.stack([b['total_return'] for b in bundles]); cache[arm] = values
                audit = [_r3_layer1(m, local, cfg['n_eval_episodes'], cfg['eval_seed_base']+s) for m, s in zip(models, cfg['seeds'])]
                w = np.mean([i['learned_weights'] for i in infos], 0)
                row = dict(method=arm, **ordinal._stats(values), **_diagnostics(infos),
                           **{k: float(np.mean([a[k] for a in audit])) for k in audit[0]},
                           **dict(zip(('w_y', 'w_r', 'w_noise1', 'w_noise2'), w.tolist())), noise_weight_mass=float(w[-2:].sum()),
                           early_auc=float(np.mean([b['early_auc'].mean() for b in bundles])), opp_return=float(np.mean([b['opp_return'].mean() for b in bundles])))
                tables['r3_bilevel_methods'].append(row)
            else:
                for horizon in cfg['eval_horizons']:
                    family_weights = []; seed_family_weights = []; family_values = []; family_metrics = []
                    for f in FAMILIES:
                        ev_cfg = dict(local, n_eval_episodes=cfg['n_eval_episodes'], eval_seed_base=cfg['eval_seed_base'])
                        bundles = [ordinal.evaluate(ev_cfg, f, _eval_arm(arm), s, horizon, model=m) for m,s in zip(models, cfg['seeds'])]
                        values = np.stack([b['totals'] for b in bundles]); cache[arm,f,horizon] = values
                        seed_w = np.stack([b['gates'] for b in bundles]); seed_family_weights.append(seed_w)
                        w = seed_w.mean(0); family_weights.append(w); family_values.append(values)
                        metrics = {k: _mean_present([b['metrics'][k] for b in bundles]) for k in bundles[0]['metrics']}; family_metrics.append(metrics)
                    js_values = [ordinal.jensen_shannon(seed_family_weights[i][si], seed_family_weights[j][si])
                                 for si in range(len(cfg['seeds'])) for i in range(3) for j in range(i)
                                 if seed_family_weights[i][si].sum()>0 and seed_family_weights[j][si].sum()>0]
                    js = float(np.mean(js_values)) if js_values else None
                    cache[arm,'avg_3fam',horizon] = np.mean(family_values, 0)
                    for i, f in enumerate((*FAMILIES, 'avg_3fam')):
                        w = family_weights[i] if i < 3 else np.mean(family_weights, 0)
                        metrics = family_metrics[i] if i < 3 else {k: _mean_present([m[k] for m in family_metrics]) for k in family_metrics[0]}
                        row = dict(method=arm, family=f, horizon=horizon, **ordinal._stats(cache[arm,f,horizon]), **metrics,
                                   **_diagnostics(infos), noise_weight_mass=float(w[-2:].sum()), gate_js_mean=js)
                        tables['exp6b_bilevel_methods'].append(row)
                        tables['exp6b_bilevel_gates'].append(dict(method=arm, family=f, horizon=horizon,
                           **dict(zip(HEADS, w.tolist())), noise_weight_mass=float(w[-2:].sum()), gate_js_mean=js))
        if track == 'r3':
            for row in tables['r3_bilevel_methods']:
                diff = cache[row['method']] - cache['drqn_aux_yr']
                row.update(win_rate_vs_aux_yr=float((diff>1e-9).mean()), tie_rate_vs_aux_yr=float((abs(diff)<=1e-9).mean()))
            groups = [(None, None)]
        else:
            for row in tables['exp6b_bilevel_methods']:
                diff = cache[row['method'],row['family'],row['horizon']] - cache['aux_yr',row['family'],row['horizon']]
                row.update(win_rate_vs_aux_yr=float((diff>1e-9).mean()), tie_rate_vs_aux_yr=float((abs(diff)<=1e-9).mean()))
            groups = [(f,h) for h in cfg['eval_horizons'] for f in (*FAMILIES, 'avg_3fam')]
        for f,h in groups:
            for a,b in _pairs(track):
                first, second = (cache[a],cache[b]) if track == 'r3' else (cache[a,f,h],cache[b,f,h])
                identity = dict(contrast=a+'_minus_'+b, method=a, baseline=b)
                if f: identity.update(family=f, horizon=h)
                row = ordinal._contrast(cfg, first, second, identity)
                tables['r3_bilevel_contrasts' if track=='r3' else 'exp6b_bilevel_contrasts'].append(row)
    return tables


def run_study(config, workers=1):
    """Complete fits atomically; completed fits are immutable and hash-verified."""
    cfg = deepcopy(config); torch.set_num_threads(1)
    r3_cfg = json.loads(Path(cfg['r3_config']).read_text())['r3_distractor']
    ord_cfg = json.loads(Path(cfg['ordinal_config']).read_text())
    r3_cfg.update(cfg.get('r3_overrides', {})); ord_cfg.update(cfg.get('ordinal_overrides', {}))
    locals_ = dict(r3=r3_cfg, ordinal=ord_cfg)
    # Gate 0 always precedes training, even for tiny custom configurations.
    gate = dict(r3=run_gate0_audit('R3', r3_cfg['horizon'], ()).to_summary_dict(),
                ordinal=[ordinal.gate0(f, ord_cfg['horizon']) for f in FAMILIES])
    gate['r3'].update(positive_voi_task_fraction=float(gate['r3']['feedback_value']>0),
                      must_change_task_fraction=float(gate['r3']['must_change_opening']))
    commit = r3._git_commit()
    out = Path(cfg['output_dir']); results = Path(cfg['results_dir'])
    manifest = dict(config=cfg, resolved_configs=locals_, git_commit=commit, seeds=cfg['seeds'], gate0=gate,
                    timestamp=datetime.now(timezone.utc).isoformat(), python_version=platform.python_version(), torch_version=str(torch.__version__), numpy_version=np.__version__)
    for root in (out, results):
        previous = root/'manifest.json'
        if previous.exists():
            old = json.loads(previous.read_text())
            if old['config'] != cfg or old['resolved_configs'] != locals_:
                raise ValueError(f'resume manifest configuration mismatch: {root}')
        else: ordinal._json(previous, manifest)
    jobs = [(cfg,track,arm,seed,locals_[track],commit) for track,arms in
            (('r3',R3_BASE+R3_NEW),('ordinal',ORD_BASE+ORD_NEW)) for arm in arms for seed in cfg['seeds']]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
            fits = list(pool.map(_fit, jobs))
    else: fits = [_fit(j) for j in jobs]
    tables = _tables(cfg, locals_)
    summary = dict(config=cfg, git_commit=commit, gate0=gate, fits=fits,
                   table_rows={k: len(v) for k,v in tables.items()})
    for root in (out, results):
        for name, rows in tables.items(): ordinal._csv(root/'tables'/f'{name}.csv', rows)
        ordinal._json(root/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/u3_bilevel_aux.json')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run_study(json.loads(Path(args.config).read_text()), args.workers)


if __name__ == '__main__': main()
