"""Focused contracts for TASK-017; all generated artifacts stay in temporary dirs."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mamrl import study_exp6c_matched as study


class MatchedLearnerTests(unittest.TestCase):
    def config(self, **overrides):
        cfg = json.loads(study.DEFAULT_CONFIG.read_text())
        cfg.update(overrides)
        return cfg

    def test_expected_sarsa_seed_and_exact_update(self):
        self.assertNotIn('expected_sarsa', study.TRAIN_PARTNERS)
        self.assertEqual(len(study.TRAIN_PARTNERS), 4)
        for family in study.SINGLE:
            p = study.ExpectedSarsaPartner(family, 3, 123)
            other = study.ExpectedSarsaPartner(family, 3, 123)
            self.assertEqual(p.q.shape, (3, 4, 4))
            prev = np.array([0, 1, 2]); nxt = np.array([1, 2, 3])
            p.q[:] = np.arange(48).reshape(3, 4, 4) / 12
            other.q[:] = p.q
            for _ in range(4):
                y = p.act(prev)
                np.testing.assert_array_equal(y, other.act(prev))
                old = p.q.copy()
                probs = np.exp((old[np.arange(3), nxt] - old[np.arange(3), nxt].max(-1, keepdims=True)) / .45)
                probs /= probs.sum(-1, keepdims=True)
                reward = np.array([.4, .5, -.2])
                expected = old[np.arange(3), prev, y] + .25 * (reward + .75 *
                    (probs * old[np.arange(3), nxt]).sum(-1) - old[np.arange(3), prev, y])
                p.update(prev, y, reward, nxt); other.update(prev, y, reward, nxt)
                np.testing.assert_allclose(p.q[np.arange(3), prev, y], expected)
                np.testing.assert_array_equal(p.q, other.q)
            snap = p.snapshot(); first = p.act(prev)
            p.update(prev, first, np.ones(3), nxt); p.restore(snap)
            np.testing.assert_array_equal(first, p.act(prev))

    def test_training_partner_factory_excludes_sarsa(self):
        cfg = self.config(batch_episodes=64)
        torch.manual_seed(7)
        with patch.object(study, 'make_partner', wraps=study.make_partner) as factory:
            batch, counts = study.collect(study.OrdinalAuxDRQN(), 'trust_ladder', cfg,
                                         np.random.default_rng(8), .9, 'full')
        self.assertEqual(set(call.args[3] for call in factory.call_args_list), set(study.TRAIN_PARTNERS))
        self.assertEqual(int(counts.sum()), 64)
        self.assertEqual(batch[0].shape, (64, 49, 12))
        self.assertEqual(batch[3].shape, (64, 48))

    def test_restored_resets_learners_and_has_visible_indicator(self):
        cfg = self.config(n_eval_episodes=8)
        for label in (*study.TRAIN_PARTNERS, 'expected_sarsa'):
            seen = {}
            def observer(t, partner, x):
                seen[t] = (partner.q.copy(), partner.counts.copy(), partner.means.copy(), x.copy())
            study.evaluate(cfg, 'stag_escalation', 'arm_ucb', 1001, label, 'restored', observer=observer)
            self.assertGreater(sum(np.abs(a).sum() for a in seen[7][:3]), 0)
            for a in seen[8][:3]: np.testing.assert_array_equal(a, np.zeros_like(a))
            self.assertTrue((seen[8][3][:, -1] == 1).all())
            self.assertTrue((seen[7][3][:, -1] == 0).all())
            self.assertTrue((seen[9][3][:, -1] == 0).all())
            # Restoring a learner does not erase the focal public history.
            self.assertTrue((seen[8][3][:, :4].sum(-1) == 1).all())

    def test_unseen_rollout_matches_imported_protocol_on_id_partners(self):
        cfg = self.config(n_eval_episodes=4)
        torch.manual_seed(1)
        model = study.OrdinalAuxDRQN().eval()
        for family in study.SINGLE:
            for label in ('q_alpha0.3', 'arm_ucb'):
                for mode in ('continuous', 'restored', 'eval_reset_mem'):
                    for method in ('fixed_dp_fallback', 'arm_ucb', 'greedy', 'mt_drqn_aux_yr'):
                        net = model if method.startswith('mt_') else None
                        imported = study.evaluate(cfg, family, method, 1001, label, mode, net)
                        local = study.evaluate(cfg, family, method, 1001, label, mode, net, observer=lambda *args: None)
                        np.testing.assert_array_equal(local['totals'], imported['totals'])
                        self.assertEqual(local['metrics'], imported['metrics'])

    def test_zero_shot_is_only_used_for_zero_shot_method(self):
        cfg = self.config(families=['trust_ladder'], seeds=[1001, 1002], n_bootstrap=10)
        marker = object()
        calls = []
        def fake_evaluate(cfg, family, method, seed, label, mode, model):
            calls.append((method, model))
            return dict(totals=np.zeros(2), metrics=dict(opp_return=0., early_auc_1_8=0.,
                rep_early_1_8=0., rep_late_25_48=0.))
        with patch.object(study, 'evaluate', side_effect=fake_evaluate):
            study._evaluation(cfg, {}, {'trust_ladder': {1001: marker, 1002: marker}})
        self.assertTrue(any(m == 'zs_drqn_aux_yr' for m, _ in calls))
        for method, model in calls:
            self.assertIs(model, marker if method == 'zs_drqn_aux_yr' else None)

    def test_tiny_smoke_tables_and_resume(self):
        with TemporaryDirectory() as tmp:
            cfg = self.config(output_dir=str(Path(tmp) / 'run'), results_dir='',
                transfer_dir=str(Path(tmp) / 'no_zs_checkpoints'), seeds=[1001, 1002], workers=1,
                n_iters=3, batch_episodes=8, minibatch_episodes=8,
                n_eval_episodes=16, n_bootstrap=30)
            tables = study.run_study(cfg)
            expected = {'u2_matched_methods.csv', 'u2_matched_contrasts.csv',
                        'u2_unseen_sarsa_methods.csv', 'u2_unseen_sarsa_contrasts.csv'}
            self.assertEqual(set(tables), expected)
            numeric = {'mean_return', 'total_return', 'seed_std', 'median', 'iqr', 'boot_ci_low',
                'boot_ci_high', 't_ci_low', 't_ci_high', 'opp_return', 'early_auc_1_8',
                'rep_early_1_8', 'rep_late_25_48', 'win_rate_vs_arm_ucb', 'tie_rate_vs_arm_ucb'}
            contrast_numeric = {'diff_mean', 'diff_median', 'seed_diff_sd', 'win_rate', 'tie_rate',
                'loss_rate', 'ci_low', 'ci_high', 't_ci_low', 't_ci_high',
                'seeds_positive', 'seeds_negative', 'seeds_tied'}
            for name in expected:
                with (Path(cfg['output_dir']) / 'tables' / name).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertTrue(rows)
                keys = numeric if name.endswith('methods.csv') else contrast_numeric
                for row in rows:
                    for k in keys: self.assertTrue(np.isfinite(float(row[k])), (name, k, row))
                    self.assertEqual(int(row['n_seeds']), 2)
                    self.assertEqual(int(row['n_episodes_per_seed']), 16)
                if name.endswith('contrasts.csv'):
                    for row in rows:
                        self.assertAlmostEqual(sum(float(row[k]) for k in ('win_rate', 'tie_rate', 'loss_rate')), 1)
            matched = tables['u2_matched_methods.csv']
            self.assertEqual({r['partner'] for r in matched}, {*study.TRAIN_PARTNERS, 'in_dist_avg'})
            self.assertEqual({r['deployment'] for r in matched}, {'continuous', 'restored', 'eval_reset_mem'})
            self.assertEqual({p.name for p in Path(tmp).iterdir()}, {'run'})
            pooled = next(r for r in matched if r['family'] == 'trust_ladder' and r['partner'] == 'in_dist_avg' and r['method'] == 'arm_ucb' and r['deployment'] == 'continuous')
            strata = [r['mean_return'] for r in matched if r['family'] == 'trust_ladder' and r['partner'] in study.TRAIN_PARTNERS and r['method'] == 'arm_ucb' and r['deployment'] == 'continuous']
            self.assertAlmostEqual(pooled['mean_return'], np.mean(strata))
            self.assertTrue(all(r['partner'] == 'expected_sarsa' for r in tables['u2_unseen_sarsa_methods.csv']))
            for name in ('u2_matched_contrasts.csv', 'u2_unseen_sarsa_contrasts.csv'):
                cc = tables[name]
                for comparison in ('mt_drqn_aux_yr_minus_fixed_dp_fallback', 'mt_drqn_aux_yr_minus_mt_drqn_prior_only',
                    'mt_drqn_aux_yr_minus_mt_drqn_aux_yr_masked', 'mt_drqn_aux_yr_minus_mt_drqn_vanilla'):
                    self.assertTrue(any(r['contrast'] == comparison for r in cc))
                for mode in ('continuous_vs_restored', 'continuous_vs_eval_reset_mem'):
                    self.assertEqual({r['contrast'] for r in cc if r['deployment'] == mode}, set(study.MEMORY_METHODS))
            paths = list((Path(cfg['output_dir']) / 'fits').glob('*/receipt.json'))
            self.assertEqual(len(paths), 16)
            hashes = {}
            for path in paths:
                receipt = json.loads(path.read_text())
                self.assertEqual(set(receipt['training_partner_episode_counts']), set(study.TRAIN_PARTNERS))
                self.assertEqual(sum(receipt['training_partner_episode_counts'].values()), 24)
                self.assertEqual(receipt['offline_train_transitions'], 1152)
                hashes[str(path)] = study._sha(path)
                with (path.parent / 'train_curve.csv').open() as f: curve = list(csv.DictReader(f))
                self.assertEqual(len(curve), 12)
                self.assertEqual(int(curve[-1]['offline_train_transitions']), 1152)
            manifest = json.loads((Path(cfg['output_dir']) / 'manifest.json').read_text())
            self.assertEqual(len(manifest['gate0']), 2)
            self.assertEqual(manifest['zero_shot_skipped_families'], list(study.SINGLE))
            self.assertTrue((Path(cfg['output_dir']) / 'summary.json').exists())
            with self.assertRaises(FileExistsError): study.run_study(cfg)
            with self.assertRaises(ValueError): study.run_study({**cfg, 'lr': .1}, resume=True)
            with patch.object(study, 'train_agent', side_effect=AssertionError('resume retrained')):
                repeated = study.run_study(cfg, resume=True)
            self.assertEqual(tables, repeated)
            self.assertEqual(hashes, {p: study._sha(p) for p in hashes})
            mirrored_cfg = {**cfg, 'workers': 2, 'results_dir': str(Path(tmp) / 'mirror')}
            self.assertEqual(tables, study.run_study(mirrored_cfg, resume=True))
            for name in expected:
                self.assertEqual((Path(tmp) / 'mirror' / 'tables' / name).read_bytes(),
                                 (Path(cfg['output_dir']) / 'tables' / name).read_bytes())
            self.assertFalse((Path(tmp) / 'mirror' / 'fits').exists())
            first = paths[0].parent / 'checkpoint.pt'
            first.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'): study.run_study(cfg, resume=True)


if __name__ == '__main__':
    unittest.main()
