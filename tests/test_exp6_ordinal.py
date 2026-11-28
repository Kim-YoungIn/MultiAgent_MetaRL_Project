import unittest
import numpy as np
import torch
from mamrl.study_exp6_ordinal import (PublicEncoder, recurrent_double_dqn_targets,
    DynamicGate, activation_alignment_targets, jensen_shannon, FixedSupportTracker)


class Exp6PrimitivesTests(unittest.TestCase):
    def test_full_history_targets(self):
        class Net(torch.nn.Module):
            def forward(self, x):
                s = x.cumsum(dim=1)
                return torch.cat((s, -s), dim=-1)
        x = torch.tensor([[[4.], [-3.], [-2.]]])
        q = Net()(x)
        actual = recurrent_double_dqn_targets(q, Net(), x, torch.zeros(1, 2), 1.)
        torch.testing.assert_close(actual, torch.tensor([[1., 1.]]))

    def test_mask_boundary(self):
        obs = dict(prev_self_action=np.array([1, 1]), prev_opp_action=np.array([2, 2]),
                   prev_self_reward=np.array([3., 3.]), is_start=np.array([False, False]),
                   turn=np.array([8, 9]))
        enc = PublicEncoder(48, 'masked')(obs)
        self.assertEqual(enc[0, 4:9].sum(), 0)
        self.assertEqual(enc[1, 4:9].sum(), 2)
        self.assertEqual(PublicEncoder(48, 'prior_only')(obs)[:, 4:9].sum(), 0)

    def test_gate_and_js(self):
        h = torch.randn(2, 3, 5, requires_grad=True)
        target = activation_alignment_targets((h ** 2).sum(-1),
                   [(h ** 2).sum(-1), -(h ** 2).sum(-1)], h)
        gate = DynamicGate(5, 2)
        w = gate(h)
        ((w - target) ** 2).mean().backward()
        self.assertIsNone(h.grad)
        self.assertIsNotNone(gate.layer.weight.grad)
        self.assertTrue(torch.isfinite(w).all())
        torch.testing.assert_close(w.sum(-1), torch.ones(2, 3))
        self.assertAlmostEqual(jensen_shannon([1, 0], [0, 1]), np.log(2))
        self.assertAlmostEqual(jensen_shannon([.2, .8], [.2, .8]), 0.)

    def test_support_collapse(self):
        tracker = FixedSupportTracker('trust_ladder')
        self.assertIsNone(tracker.observe(0, 0))
        self.assertEqual(tracker.observe(0, 3), 2)
        self.assertEqual(tracker.observe(0, 0), 2)



class Exp6RunnerTests(unittest.TestCase):
    def test_terminal_target_and_auxiliary_gradients(self):
        from mamrl.study_exp6_ordinal import OrdinalAuxDRQN
        torch.manual_seed(10)
        net = OrdinalAuxDRQN()
        x = torch.randn(3, 10, 12)
        q, h = net(x)
        r = torch.randn(3, 9)
        dones = torch.zeros_like(r); dones[:, -1] = 1
        target = recurrent_double_dqn_targets(q, net, x, r, 1., dones)
        torch.testing.assert_close(target[:, -1], r[:, -1])
        actions = torch.randint(4, (3, 9)); y = torch.randint(4, (3, 9))
        losses = net.auxiliary_losses(h, actions, y, r)
        self.assertEqual(len(losses), 6)
        self.assertEqual(losses[2][:, -1].sum(), 0)
        self.assertEqual(losses[3][:, -1].sum(), 0)
        td = (q[:, :-1, 0] - target).square()
        targets = activation_alignment_targets(td, losses, h)[:, :-1]
        before = net.gate.layer.weight.detach().clone()
        opt = torch.optim.SGD(net.gate.parameters(), lr=1)
        opt.zero_grad(); torch.nn.functional.mse_loss(net.gate(h[:, :-1]), targets).backward()
        opt.step()
        self.assertFalse(torch.equal(before, net.gate.layer.weight))

    def test_online_partner_snapshot_and_public_updates(self):
        from mamrl.study_exp6_ordinal import OnlinePartner
        for family, k in [('trust_ladder', 2), ('stag_escalation', 4)]:
            for kind in ('q', 'ucb'):
                p = OnlinePartner(family, 3, kind, 9)
                snap = p.snapshot()
                x = np.zeros(3, int); y = p.act(x)
                self.assertTrue(((y >= 0) & (y < k)).all())
                p.update(x, y, np.ones(3), x)
                self.assertGreater(p.q.sum() + p.means.sum(), 0)
                p.restore(snap)
                self.assertEqual(p.q.sum() + p.means.sum(), 0)
                np.testing.assert_array_equal(y, p.act(x))

    def test_tracks_end_to_end_and_resume(self):
        import csv
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from mamrl.study_exp6_ordinal import run_study
        with TemporaryDirectory() as tmp:
            cfg = dict(output_dir=str(Path(tmp) / 'out'), results_dir='', workers=1,
                seeds=[1701], n_iters=2, batch_episodes=2, minibatch_episodes=2,
                grad_steps_per_iter=1, replay_batches=2, n_eval_episodes=3,
                horizon=48, eval_horizons=[48, 64], n_bootstrap=20)
            expected = {
                '6a': ['exp6a_methods.csv', 'exp6a_contrasts.csv'],
                '6b': ['exp6b_u1_methods.csv', 'exp6b_u1_gates.csv', 'exp6b_u1_contrasts.csv'],
                '6c': ['exp6c_u2_transfer.csv', 'exp6c_u2_gate0b.csv']}
            for track in ('6a', '6b', '6c'):
                tables = run_study(cfg, track, resume=track != '6a')
                self.assertEqual(set(tables), set(expected[track]))
                for name in expected[track]:
                    path = Path(cfg['output_dir']) / 'tables' / name
                    with path.open() as f: rows = list(csv.DictReader(f))
                    self.assertTrue(rows, name)
                if track == '6a':
                    self.assertEqual({r['deployment'] for r in tables['exp6a_methods.csv']},
                        {'continuous', 'restored', 'eval_reset_mem'})
                    self.assertEqual(len(list((Path(cfg['output_dir']) / 'fits').glob('*/checkpoint.pt'))), 8)
                if track == '6b':
                    self.assertEqual({r['horizon'] for r in tables['exp6b_u1_methods.csv']}, {48, 64})
                    gates = tables['exp6b_u1_gates.csv']
                    self.assertTrue(all(r['cross_family_grad_conflict_rate'] is not None
                                        for r in gates if r['method'] == 'uniform'))
                    self.assertTrue(all(r['gate_js_mean'] is not None
                                        for r in gates if r['method'] == 'dyn_gate'))
                if track == '6c':
                    self.assertEqual(len(list((Path(cfg['output_dir']) / 'fits').glob('*/checkpoint.pt'))), 15)
                    self.assertTrue(any(r['collapse_rate'] > 0 for r in tables['exp6c_u2_gate0b.csv']))
            summary = json.loads((Path(cfg['output_dir']) / 'summary.json').read_text())
            self.assertEqual(len(summary['tables']), 7)
            manifest = json.loads((Path(cfg['output_dir']) / 'manifest.json').read_text())
            self.assertTrue(manifest['gate0'])
            with self.assertRaises(FileExistsError): run_study(cfg, '6a')
            with self.assertRaises(ValueError): run_study({**cfg, 'lr': .123}, '6a', resume=True)

    def test_seed_t_interval(self):
        from mamrl.study_exp6_ordinal import _t_interval
        self.assertEqual(_t_interval(np.array([1.])), (None, None))
        lo, hi = _t_interval(np.arange(5.))
        self.assertAlmostEqual(hi - 2, 2.776445 * np.std(np.arange(5.), ddof=1) / np.sqrt(5), places=5)
        self.assertAlmostEqual((lo + hi) / 2, 2)


if __name__ == '__main__':
    unittest.main()
