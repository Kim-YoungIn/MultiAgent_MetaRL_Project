import copy
import unittest

import numpy as np
import torch
from torch import nn

from mamrl.study_exp4b_compact import AuxDiscoveryQNet
from mamrl.study_exp6_ordinal import DynamicGate, OrdinalAuxDRQN
from mamrl.study_u3_bilevel_aux import FunctionalAuxAdapter, bilevel_meta_step, split_indices, sample_ordinal_distractors


def fixture(track):
    torch.manual_seed(7)
    model = (AuxDiscoveryQNet(5, 3, 2, 3, 2.) if track == 'r3' else OrdinalAuxDRQN(12, 3)).double()
    adapter = FunctionalAuxAdapter(model, track)
    def batch():
        b, t = 3, 3
        a = torch.randint(2 if track == 'r3' else 4, (b, t))
        y = torch.randint(3 if track == 'r3' else 4, (b, t))
        r = torch.randn(b, t, dtype=torch.double)
        d = dict(x=torch.randn(b, t + (track == 'ordinal'), 5 if track == 'r3' else 12, dtype=torch.double), a=a, y=y, r=r)
        if track == 'r3': d.update(z1=torch.randint(3, (b,t)), z2=torch.randn(b,t,dtype=torch.double))
        else: d.update(sample_ordinal_distractors(d))
        return d
    return adapter, copy.deepcopy(model), batch(), batch()


class BilevelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def check_gradient(self, track, steps, dynamic=False):
        adapter, target, tr, val = fixture(track)
        meta = DynamicGate(3, 6).double() if dynamic else nn.Parameter(torch.randn(4, dtype=torch.double))
        params = tuple(meta.parameters()) if dynamic else (meta,)
        run = lambda **kw: bilevel_meta_step(adapter, target, tr, val, meta, inner_steps=steps, inner_lr=.05, **kw)
        before = [p.detach().clone() for p in params]
        result = run()
        analytic = torch.cat([g.reshape(-1) for g in result['meta_grads']])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(params, before)))
        numerical = []
        eps = 1e-6
        for p in params:
            for i in range(p.numel()):
                with torch.no_grad(): p.view(-1)[i] += eps
                plus = run()['meta_loss'].item()
                with torch.no_grad(): p.view(-1)[i] -= 2 * eps
                minus = run()['meta_loss'].item()
                with torch.no_grad(): p.view(-1)[i] += eps
                numerical.append((plus - minus) / (2 * eps))
        numerical = torch.tensor(numerical, dtype=torch.double)
        rel = (analytic - numerical).norm() / max(analytic.norm().item(), numerical.norm().item(), 1e-12)
        print(f'{track} M={steps} dynamic={dynamic} rel_err={rel.item():.3g}')
        self.assertLess(rel, 1e-5)
        if steps == 2:
            truncated = torch.cat([g.reshape(-1) for g in run(create_graph=False)['meta_grads']])
            difference = (analytic - truncated).norm().item()
            print(f'HVP gradient difference={difference:.6g}')
            self.assertGreater(difference, 1e-8)

    def test_global_m1(self): self.check_gradient('r3', 1)
    def test_global_m2(self): self.check_gradient('r3', 2)
    def test_dynamic_m1(self): self.check_gradient('ordinal', 1, True)

    def test_split(self):
        rng = np.random.default_rng(4)
        a, b = split_indices(20, 7, rng)
        self.assertFalse(set(a) & set(b))
        a, b = split_indices(20, 7, rng, True)
        np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError): split_indices(13, 7, rng)



class RunnerTest(unittest.TestCase):
    def test_tiny_end_to_end_smoke_and_atomic_resume(self):
        import csv
        import json
        from pathlib import Path
        import tempfile
        import time
        from unittest.mock import patch
        from mamrl import study_u3_bilevel_aux as u3
        torch.set_num_threads(1)
        cfg = json.loads(Path('configs/u3_bilevel_aux.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            cfg.update(output_dir=temp+'/raw', results_dir=temp+'/results', seeds=[11,12],
                       r3_import_dir=temp+'/absent_r3', ordinal_import_dir=temp+'/absent_ord',
                       n_eval_episodes=4, eval_horizons=[4,5], n_bootstrap=20,
                       probe_every=1, probe_episodes=4,
                       r3_overrides=dict(horizon=4, hidden_dim=4, n_iters=3, warmup_iters=0,
                           batch_episodes=2, minibatch_episodes=2, replay_capacity=8, grad_steps_per_iter=1),
                       ordinal_overrides=dict(horizon=4, n_iters=3, batch_episodes=2,
                           minibatch_episodes=2, replay_batches=3, grad_steps_per_iter=1),
                       r3_meta_every=1, ordinal_meta_every=1)
            original_adam = torch.optim.Adam
            adam_groups = []
            def inspect_adam(params, *a, **kw):
                params = list(params); adam_groups.append(params)
                return original_adam(params, *a, **kw)
            original_train = u3.train_bilevel
            def audited_train(config, track, arm, seed, local):
                start = len(adam_groups)
                model, curve, metrics = original_train(config, track, arm, seed, local)
                if arm.startswith('bilevel_dyn'):
                    inner, outer = adam_groups[start:start+2]
                    gates = {id(p) for p in model.gate.parameters()}
                    self.assertFalse(gates & {id(p) for p in inner})
                    self.assertEqual(gates, {id(p) for p in outer})
                if track == 'ordinal' and 'samebatch' not in arm:
                    self.assertEqual(curve[0]['meta_steps'], 0)
                    self.assertAlmostEqual(curve[0]['noise_weight_mass'], 1/3, places=6)
                    self.assertEqual(metrics['meta_steps'], 2)
                return model, curve, metrics
            original_forward = u3.FunctionalAuxAdapter.forward
            def public_forward(adapter, batch):
                self.assertEqual(set(batch), {'x','a','y','r','z1','z2'} if adapter.track=='r3'
                                 else {'x','a','y','r','z_bern','z_shuf_idx'})
                return original_forward(adapter, batch)
            start = time.perf_counter()
            with patch.object(torch.optim, 'Adam', side_effect=inspect_adam), \
                 patch.object(u3, 'train_bilevel', side_effect=audited_train), \
                 patch.object(u3.FunctionalAuxAdapter, 'forward', public_forward):
                summary = u3.run_study(cfg)
            print(f'tiny 34-fit runner wall_s={time.perf_counter()-start:.3f}')
            self.assertEqual(len(summary['fits']), 34)
            self.assertFalse(any(f['resumed'] for f in summary['fits']))
            tables = Path(cfg['results_dir'])/'tables'
            self.assertEqual(len(list(tables.glob('*.csv'))),5)
            for name in ('manifest.json','summary.json'):
                self.assertTrue((Path(cfg['results_dir'])/name).exists())
            for file in tables.glob('*.csv'):
                with file.open() as f: rows = list(csv.DictReader(f))
                self.assertTrue(rows)
                expected = {'verdict','t_ci_low','t_ci_high'} if 'contrasts' in file.name else (
                    {'gate_js_mean','noise_weight_mass'} if 'gates' in file.name else
                    {'t_ci_low','t_ci_high','outer_grad_snr','noise_weight_mass'})
                self.assertTrue(expected <= rows[0].keys(), file.name)
            checkpoints = list(Path(cfg['output_dir']).glob('fits/*/checkpoint.pt'))
            hashes = {p: (u3.ordinal._sha(p),p.stat().st_mtime_ns) for p in checkpoints}
            with patch.object(u3, 'train_bilevel', side_effect=AssertionError('resume trained')), \
                 patch.object(u3.r3, '_train_aux_drqn', side_effect=AssertionError('resume trained')), \
                 patch.object(u3.ordinal, 'train_agent', side_effect=AssertionError('resume trained')):
                resumed = u3.run_study(cfg, workers=2)
            self.assertTrue(all(f['resumed'] for f in resumed['fits']))
            self.assertEqual(hashes,{p:(u3.ordinal._sha(p),p.stat().st_mtime_ns) for p in checkpoints})
            for track,arm in (('r3','drqn_aux_yr'),('ordinal','aux_yr')):
                legacy = Path(temp)/('legacy_'+track)
                source = Path(cfg['output_dir'])/'fits'/f'{track}_{arm}_seed11'
                destination = legacy/'fits'/(f'r3_{arm}_seed11' if track=='r3' else '6b_mixed_aux_yr_seed11')
                import shutil
                shutil.copytree(source,destination)
                # R3's original writer stores only state_dict/spec/meta; its
                # hash receipt need not duplicate checkpoint metadata.
                if track=='r3':
                    payload=torch.load(destination/'checkpoint.pt',weights_only=True)
                    torch.save({k:payload[k] for k in ('state_dict','spec','meta')},destination/'checkpoint.pt')
                    (destination/'receipt.json').write_text(json.dumps(dict(
                        checkpoint_sha256=u3.ordinal._sha(destination/'checkpoint.pt'))))
                imported_cfg = dict(cfg, output_dir=temp+'/imported_'+track)
                imported_cfg[track+'_import_dir'] = str(legacy)
                local = json.loads(Path(cfg['r3_config' if track=='r3' else 'ordinal_config']).read_text())
                if track=='r3': local=local['r3_distractor']
                local.update(cfg[track+'_overrides'])
                u3._fit((imported_cfg,track,arm,11,local,'test'))
                receipt = json.loads((Path(imported_cfg['output_dir'])/'fits'/f'{track}_{arm}_seed11'/'receipt.json').read_text())
                self.assertEqual(receipt['source'],'imported')
                self.assertEqual(receipt['source_checkpoint_sha256'],u3.ordinal._sha(destination/'checkpoint.pt'))
            global_path = Path(cfg['output_dir'])/'fits'/'ordinal_bilevel_global_m1_seed11'
            model,info = u3._load_verified(global_path,'ordinal','bilevel_global_m1',11,local)
            np.testing.assert_allclose(model.global_weights.numpy(),info['learned_weights'],atol=1e-7)
            self.assertIsNone(u3._correlation([(1.,2.),(1.,3.),(1.,4.)]))
            self.assertAlmostEqual(u3._correlation([(1.,3.),(2.,2.),(3.,1.)]),-1.)
            checkpoints[0].write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash mismatch'): u3.run_study(cfg)

    def test_public_encoders_ignore_privileged_fields_and_gate_inner_update(self):
        from mamrl import study_u3_bilevel_aux as u3
        obs = dict(prev_self_action=np.array([0]),prev_opp_action=np.array([1]),
                   prev_self_reward=np.array([.2]),turn=np.array([1]),is_start=np.array([False]))
        privileged = dict(obs,theta=np.array([3]),family='bait_switch',spec='forbidden')
        enc = u3.ordinal.PublicEncoder(48)
        np.testing.assert_array_equal(enc(obs),enc(privileged))
        kw=dict(n_actions=8,n_symbols=4,r_scale=2.,horizon=24,step_t=1)
        np.testing.assert_array_equal(u3.r3.encode_public_obs(obs,**kw),u3.r3.encode_public_obs(privileged,**kw))
        adapter,target,tr,val = fixture('ordinal')
        model=adapter.model
        before=[p.detach().clone() for p in model.gate.parameters()]
        opt=torch.optim.Adam(u3.inner_parameters(model),lr=.003)
        q,h,aux=adapter(tr)
        loss=u3._td(q,tr,u3._targets(adapter,target,tr,1.),'ordinal')+(aux*model.gate(h[:,:-1]).detach()).sum(-1).mean()
        opt.zero_grad();loss.backward();opt.step()
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,model.gate.parameters())))

if __name__ == '__main__': unittest.main()
