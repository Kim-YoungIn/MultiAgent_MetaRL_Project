"""Contract tests for exact recurrent MAML, matched data and atomic artifacts."""
import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mamrl import study_u3b_maml_vs_incontext as study


def batch(model, seed, episodes=2, horizon=3):
    g = torch.Generator().manual_seed(seed)
    dtype = next(model.parameters()).dtype
    return dict(x=torch.randn(episodes, horizon+1, model.gru.input_size, generator=g, dtype=dtype),
                a=torch.randint(model.n_actions, (episodes, horizon), generator=g),
                y=torch.randint(4, (episodes, horizon), generator=g),
                r=torch.randn(episodes, horizon, generator=g, dtype=dtype))


def vector(grads):
    return torch.cat([g.flatten() for g in grads.values()])


class MAMLMathTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        self.model = study.PublicDRQN(3, 2, 2).double()
        self.target = deepcopy(self.model)
        self.support, self.query = batch(self.model, 6), batch(self.model, 9)
        self.options = dict(inner_steps=2, inner_lr=.13, max_inner_grad_norm=.2)

    def test_float64_gru_two_step_full_gradient_finite_difference(self):
        exact = study.maml_meta_step(self.model, self.target, [(self.support, self.query)],
                                     second_order=True, **self.options)
        # Freeze the locally constant Double-DQN action selection as well as targets.
        # Target values are stop-gradient by definition, not a hidden differentiable path.
        sup_targets = study.ddqn_targets(self.model, self.target, self.support)
        fast = study.adapt_parameters(self.model, self.target, self.support, second_order=False, **self.options)
        qry_targets = study.ddqn_targets(self.model, self.target, self.query, fast)
        def objective():
            def targets(model, target, b, params=None, gamma=1.):
                return sup_targets if b is self.support else qry_targets
            with patch.object(study, 'ddqn_targets', side_effect=targets):
                return study.maml_meta_step(self.model, self.target, [(self.support, self.query)],
                                            second_order=True, **self.options)['loss']
        numerical = []
        eps = 1e-6
        # Check every GRU, Q and auxiliary-head parameter, not just a direction.
        for p in self.model.parameters():
            for i in range(p.numel()):
                original = p.detach().flatten()[i].item()
                with torch.no_grad(): p.flatten()[i] = original + eps
                plus = objective()
                with torch.no_grad(): p.flatten()[i] = original - eps
                minus = objective()
                with torch.no_grad(): p.flatten()[i] = original
                numerical.append((plus-minus)/(2*eps))
        numeric = torch.tensor(numerical, dtype=torch.float64)
        analytical = vector(exact['grads'])
        rel = float((numeric-analytical).norm() / (numeric.norm()+analytical.norm()))
        self.assertLess(rel, 1e-5)
        print(f'\nTwo-step GRU finite-difference relative error: {rel:.3e}')

    def test_fomaml_is_nonzero_query_gradient_and_differs_from_exact(self):
        exact = study.maml_meta_step(self.model, self.target, [(self.support, self.query)], second_order=True, **self.options)
        fo = study.maml_meta_step(self.model, self.target, [(self.support, self.query)], second_order=False, **self.options)
        fast = study.adapt_parameters(self.model, self.target, self.support, second_order=False, **self.options)
        loss = study.public_loss(self.model, fast, self.query,
                                 study.ddqn_targets(self.model, self.target, self.query, fast))
        expected = torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(fast.values()))])
        torch.testing.assert_close(vector(fo['grads']), expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(vector(fo['grads']).norm().item(), 1e-6)
        self.assertGreater((vector(exact['grads'])-vector(fo['grads'])).norm().item(), 1e-6)
        print(f'\nMAML2/FOMAML gradient difference: {(vector(exact["grads"])-vector(fo["grads"])).norm().item():.6g}')

    def test_meta_batch_gradient_average_and_target_polyak(self):
        a = study.maml_meta_step(self.model, self.target, [(self.support, self.query)], **self.options)
        b = study.maml_meta_step(self.model, self.target, [(self.query, self.support)], **self.options)
        both = study.maml_meta_step(self.model, self.target,
                                    [(self.support, self.query), (self.query, self.support)], **self.options)
        torch.testing.assert_close(vector(both['grads']), (vector(a['grads'])+vector(b['grads']))/2)
        old = deepcopy(self.target.state_dict())
        optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        study.maml_meta_step(self.model, self.target, [(self.support, self.query)], optimizer=optimizer, tau=.05, **self.options)
        for key, value in self.target.state_dict().items():
            torch.testing.assert_close(value, .95*old[key]+.05*self.model.state_dict()[key])

    def test_recurrent_target_alignment_and_terminal_mask(self):
        q = self.model(self.query['x'])
        tq = self.target(self.query['x'])
        expected = self.query['r'].clone()
        expected[:, :-1] += tq[:, 1:-1].gather(-1, q[:, 1:-1].argmax(-1, keepdim=True)).squeeze(-1)
        actual = study.ddqn_targets(self.model, self.target, self.query)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)


class RunnerTests(unittest.TestCase):
    def tiny_config(self, root):
        return dict(output_dir=str(root/'raw'), results_dir=str(root/'results'), seeds=[1001,1002], workers=1,
                    horizon=24, hidden_dim=3, iterations={t: 1 for t in study.TRACKS},
                    meta_batch_tasks=1, support_episodes=1, query_episodes=1, replay_capacity=8,
                    warmup_iters=0, diagnostic_every=1, k_shots=[0,1,4,8], eval_task_instances=1,
                    eval_query_episodes=1, n_bootstrap=20)

    def test_live_k_zero_identical_and_frozen_invariance_cost_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = json.loads(Path('configs/u3b_maml_vs_incontext.json').read_text())
            cfg.update(self.tiny_config(Path(tmp)))
            torch.manual_seed(7)
            for track, task, suite in ((study.TRACKS[0], .6, 'in_dist'), (study.TRACKS[1], 0, 'unseen_family')):
                model = study._model(track, cfg); target = deepcopy(model)
                before = deepcopy(model.state_dict())
                frozen = study.evaluate_instance(model, target, track, task, 'incontext_frozen', 0, cfg, 123, suite)
                ft0 = study.evaluate_instance(model, target, track, task, 'online_ft', 0, cfg, 123, suite)
                self.assertEqual(frozen, ft0)
                frozen4 = study.evaluate_instance(model, target, track, task, 'incontext_frozen', 4, cfg, 123, suite)
                self.assertEqual(frozen['query_returns'], frozen4['query_returns'])
                ft = study.evaluate_instance(model, target, track, task, 'online_ft', 4, cfg, 123, suite)
                self.assertGreater(ft['param_delta_l2'], 0)
                self.assertAlmostEqual(ft['cumulative_avg_return'],
                                       (4*ft['support_mean_return']+ft['query_mean_return'])/5, places=6)
                for key in before: torch.testing.assert_close(model.state_dict()[key], before[key])

    def test_noise_channel_never_corrupts_rewards(self):
        cfg = json.loads(Path('configs/u3b_maml_vs_incontext.json').read_text())
        cfg['hidden_dim'] = 3
        model = study._model(study.TRACKS[0], cfg)
        clean, _ = study.collect(model, study.TRACKS[0], 0., 4, cfg, 31, reference=None, epsilon=1.)
        noisy, _ = study.collect(model, study.TRACKS[0], .75, 4, cfg, 31, reference=None, epsilon=1.)
        torch.testing.assert_close(clean['a'], noisy['a'])
        torch.testing.assert_close(clean['r'], noisy['r'])
        self.assertTrue(torch.any(clean['y'] != noisy['y']))
        self.assertEqual(set(noisy), {'x','a','y','r'})

    def test_disjoint_replay_and_registered_budgets(self):
        cfg = json.loads(Path('configs/u3b_maml_vs_incontext.json').read_text())
        self.assertEqual(study.transition_budget(cfg, study.TRACKS[0]), 368640)
        self.assertEqual(study.transition_budget(cfg, study.TRACKS[1]), 307200)
        pool = batch(study.PublicDRQN(), 9, episodes=16)
        support, query, a, b = study.split_replay(pool, 8, 8, np.random.default_rng(6))
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(support['a']), 8); self.assertEqual(len(query['a']), 8)

    def test_tiny_end_to_end_atomic_resume_and_four_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cfg = self.tiny_config(root)
            start = time.perf_counter()
            result = study.run_study(cfg, workers=2)
            self.assertEqual(len(result['fits']), 12)
            for track in study.TRACKS:
                fits = [r for r in result['fits'] if r['track'] == track]
                self.assertEqual({r['offline_train_transitions'] for r in fits}, {48})
                self.assertTrue(all(not r['resumed'] for r in fits))
            for prefix in ('r3', 'semantic'):
                for suffix in ('methods','contrasts'):
                    file = root/'results'/'tables'/f'{prefix}_maml_{suffix}.csv'
                    with file.open() as f: rows = list(csv.DictReader(f))
                    self.assertTrue(rows)
                    required = ({'cumulative_avg_return','param_delta_l2','hessian_grad_diff_norm'} if suffix == 'methods'
                                else {'t_ci_low','t_ci_high','verdict','sign_count'})
                    self.assertTrue(required <= rows[0].keys())
                    if suffix == 'methods':
                        for condition in {r['noise_d' if prefix == 'r3' else 'suite'] for r in rows}:
                            rs = [r for r in rows if r['K']=='0' and r['noise_d' if prefix=='r3' else 'suite']==condition]
                            a = next(r for r in rs if r['method']=='incontext_frozen')
                            b = next(r for r in rs if r['method']=='online_ft')
                            self.assertEqual(a['query_mean_return'], b['query_mean_return'])
            checkpoints = list((root/'raw'/'fits').glob('*/checkpoint.pt'))
            stamps = {p: (p.stat().st_mtime_ns, study._digest(p)) for p in checkpoints}
            with patch.object(study, 'collect', wraps=study.collect) as calls:
                again = study.run_study(cfg)
                self.assertTrue(all(r['resumed'] for r in again['fits']))
                # Verified checkpoint and evaluation receipts skip all collection.
                self.assertEqual(calls.call_count, 0)
            self.assertEqual(stamps, {p: (p.stat().st_mtime_ns, study._digest(p)) for p in checkpoints})
            self.assertEqual(result['tables'], again['tables'])
            for track in study.TRACKS:
                self.assertEqual(set(result['offline_training_transitions_by_method'][track].values()), {48})
            evaluation = next((root/'raw'/'eval').glob('*seed1001.json'))
            original = evaluation.read_bytes()
            evaluation.write_bytes(original+b'corrupt')
            with self.assertRaisesRegex(ValueError, 'evaluation integrity mismatch'): study.run_study(cfg)
            evaluation.write_bytes(original)
            # Corrupt checkpoint bytes: refuse resume, never silently retrain/overwrite.
            checkpoints[0].write_bytes(checkpoints[0].read_bytes()+b'corrupt')
            with self.assertRaisesRegex(ValueError, 'integrity mismatch'): study.run_study(cfg)
            print(f'\nTiny full-study + resume wall seconds: {time.perf_counter()-start:.3f}')


if __name__ == '__main__':
    unittest.main()
