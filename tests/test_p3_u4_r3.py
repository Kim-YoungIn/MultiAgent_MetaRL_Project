"""Scoped TASK-016 contracts; all generated artifacts live in temporary directories."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mamrl import study_p3_u4_r3 as study
from mamrl.agents import drqn_rl2 as drqn
from mamrl.agents.ppo_rl2 import encode_obs_batch
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv


class NoiseTests(unittest.TestCase):
    def test_symmetric_channel(self):
        rng = np.random.default_rng(91)
        for y in range(4):
            true = np.full(100000, y, dtype=np.int64)
            actual = np.bincount(study.corrupt_symbols(true, .3, rng), minlength=4) / len(true)
            expected = np.full(4, .1)
            expected[y] = .7
            np.testing.assert_allclose(actual, expected, atol=.006)
            np.testing.assert_array_equal(study.corrupt_symbols(true, 0., rng), true)
            self.assertTrue(np.all(study.corrupt_symbols(true, 1., rng) != true))
        with self.assertRaises(ValueError):
            study.corrupt_symbols(np.zeros(4, dtype=int), 1.1, rng)

    def test_rewards_and_aux_targets_unprivileged(self):
        noisy = study.NoiseMatchedEnv('R3', 8, seed=92, noise_values=(1.,))
        clean = VectorizedDelayedResponseEnv('R3', 8, seed=92)
        theta = np.tile(np.arange(4), 2)
        noisy.reset(theta=theta)
        clean.reset(theta=theta)
        for turn in range(8):
            a = np.full(8, 4 + turn % 4, dtype=int)
            obs, r, ro, observed = noisy.step(a)
            _, true_r, true_ro, true_y = clean.step(a)
            np.testing.assert_array_equal(r, true_r)
            np.testing.assert_array_equal(ro, true_ro)
            np.testing.assert_array_equal(observed, obs['prev_opp_action'])
            self.assertTrue(np.all(observed != true_y))
        # Observe the actual trainer->loss boundary, not merely the adapter output.
        real_aux = drqn.compute_aux_losses
        targets = []
        def spy(net, hs, acts, ys, rs, **kwargs):
            targets.append(ys.detach().cpu().numpy())
            return real_aux(net, hs, acts, ys, rs, **kwargs)
        def factory(*args, **kwargs):
            return study.NoiseMatchedEnv(*args, **kwargs, noise_values=(1.,))
        tc = drqn.DRQNConfig(batch_episodes=4, n_iters=1, horizon=8, hidden_dim=8,
                             replay_capacity=8, grad_steps_per_iter=1, minibatch_episodes=4)
        with patch.object(drqn, 'VectorizedDelayedResponseEnv', factory), patch.object(drqn, 'compute_aux_losses', spy):
            drqn.train_drqn_rl2(tc)
        # q=S at turn zero has y_true=0 for every type; all aux targets must be corrupted.
        self.assertTrue(targets)
        self.assertTrue(np.all(targets[0][:, 0] != 0))

    def test_channel_interventions(self):
        class Spy:
            name, is_privileged = 'spy', False
            def reset(self, *args, **kwargs):
                pass
            def act(self, obs, step_t):
                self.last = encode_obs_batch(obs, horizon=24, step_t=step_t, variant='rl2')
                return np.zeros(4, dtype=int)
        env = VectorizedDelayedResponseEnv('R3', 4)
        env.reset()
        obs, *_ = env.step(np.zeros(4, dtype=int))
        for channel in ('eval_mask_y_only', 'eval_mask_r_only'):
            spy = Spy()
            policy = study.ChannelPolicy(spy, channel)
            policy.reset(4, 0)
            policy.act(obs, 1)
            if channel == 'eval_mask_y_only':
                self.assertTrue(np.all(spy.last[:, 8:12] == 0))
                self.assertTrue(np.all(spy.last[:, 12] != 0))
            else:
                self.assertTrue(np.all(spy.last[:, 12] == 0))
                self.assertTrue(np.all(spy.last[:, 8] == 1))
        self.assertTrue(np.all(obs['prev_self_reward'] != 0))


class StatisticsTests(unittest.TestCase):
    def test_exact_t_intervals(self):
        for n, critical in ((5, 2.776445105), (10, 2.262157163)):
            values = np.arange(n, dtype=float)
            ci = study.student_t_ci(values)
            half = critical * values.std(ddof=1) / np.sqrt(n)
            self.assertAlmostEqual(ci['t_ci_low'], values.mean() - half)
            self.assertAlmostEqual(ci['t_ci_high'], values.mean() + half)
            self.assertEqual(ci['t_df'], n - 1)
        with self.assertRaises(ValueError):
            study.student_t_ci([1.])

    def test_production_budget(self):
        cfg = json.loads(Path('configs/p3_u4_r3.json').read_text())
        ppo = study.trainer_config('rl2_ppo_691k', 1001, cfg)
        q = study.trainer_config('drqn_aux_yr', 1001, cfg)
        self.assertEqual(ppo.total_transitions, q.n_iters * q.batch_episodes * q.horizon)
        self.assertEqual(ppo.total_transitions, 691200)
        self.assertEqual(ppo.total_transitions % (ppo.batch_episodes * ppo.horizon), 0)
        self.assertEqual(ppo.max_grad_norm, 1.)
        self.assertEqual(q.max_grad_norm, 5.)


class SmokeTests(unittest.TestCase):
    def test_tiny_end_to_end_resume_and_contract(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(output_dir=tmp, exp1_runs_dir=str(Path(tmp) / 'absent'), results_dir='',
                       seeds=[1001, 1002], workers=1, n_iters=4, total_transitions=1024,
                       horizon=16, n_eval_episodes=16, batch_episodes=8,
                       drqn_batch_episodes=4, hidden_dim=8, drqn_warmup_iters=1,
                       drqn_replay_capacity=32, drqn_grad_steps=1, drqn_minibatch=4,
                       ppo_epochs=1, minibatches=2, n_bootstrap=20)
            summary = study.run_study(cfg)
            root = Path(tmp)
            names = ('p3_r3_n5_n10_methods', 'p3_r3_n5_n10_contrasts',
                     'u4_noise_matched_methods', 'u4_noise_matched_contrasts', 'u4_channel_ablation')
            for name in names:
                with (root / 'tables' / f'{name}.csv').open() as f:
                    rows = list(csv.DictReader(f))
                self.assertTrue(rows, name)
                for row in rows:
                    for value in row.values():
                        self.assertNotIn(value.lower(), ('nan', 'inf', '-inf'))
                metric = 'diff_mean' if 'contrasts' in name else 'total_mean'
                self.assertTrue(all(math.isfinite(float(r[metric])) for r in rows))
            self.assertEqual(len(summary['p3_n2']['rl2_ppo_691k']['turn_curve']), 16)
            manifest = json.loads((root / 'manifest.json').read_text())
            self.assertEqual(manifest['config']['results_dir'], '')
            checkpoints = list((root / 'fits').glob('*/checkpoint.pt'))
            self.assertEqual(len(checkpoints), 16)
            before = {p: p.stat().st_mtime_ns for p in checkpoints}
            with (patch.object(study, 'train_ppo_rl2', side_effect=AssertionError('retraining')),
                  patch.object(drqn, 'train_drqn_rl2', side_effect=AssertionError('retraining'))):
                again = study.run_study({**cfg, 'workers': 2})
            again['config']['workers'] = 1
            self.assertEqual(summary, again)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in checkpoints})
            changed = {**cfg, 'hidden_dim': 9}
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                study.run_study(changed)


if __name__ == '__main__':
    unittest.main()
