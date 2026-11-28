"""Synthetic zero-training tests; all artifacts are confined to TemporaryDirectory."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mamrl import study_forced_bridge as bridge
from mamrl import study_forensic_audit as audit
from mamrl import study_exp3b_d031_n10 as exp3
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.agents.ppo_rl2 import RecurrentActorCritic
from mamrl.agents.baselines_v3 import NeuralRL2PolicyV3
from mamrl.agents.equivariant_drqn import encode_equivariant_tokens_batch


class ConstantPolicy:
    def __init__(self, action):
        self.action = action
        self.seen = []

    def reset(self, n, seed):
        self.n = n
        self.seen = []

    def act(self, obs, step):
        self.seen.append({k: v.copy() for k, v in obs.items()})
        return np.full(self.n, self.action, int)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        self.cfg = json.loads(Path('configs/forced_bridge.json').read_text())
        self.matrix = bridge.CANONICAL_UNSEEN_FAMILY['dual_eq_battle']

    def semantic_policy(self, equiv=True):
        if equiv:
            net = bridge.EquivariantRecurrentQNet(hidden_dim=8).eval()
            return bridge.controls.ControlEquivariantPolicy(net, name='synthetic')
        net = bridge.SymmetricRecurrentQNet(bridge.SYM_OBS_DIM, 8, 4).eval()
        # A deliberate action-index preference is a constructive counterexample;
        # no universal claim that every possible one-hot weight set changes.
        for param in net.parameters():
            param.data.zero_()
        for name, param in net.named_parameters():
            if name.endswith('q_head.bias'):
                param.data[0] = 1
        return bridge.SymNeuralDRQNPolicy(net, name='synthetic', variant='rl2')

    def test_diagonal_equivariance_and_independent_counterexample(self):
        obs = dict(prev_self_action=np.array([0]), prev_opp_action=np.array([0]),
                   prev_self_reward=np.array([1.]), is_start=np.array([False]))
        x = encode_equivariant_tokens_batch(obs)
        perm = np.array([[1, 2, 3, 0]])
        z = encode_equivariant_tokens_batch(bridge.remap_obs(obs, perm))
        np.testing.assert_array_equal(z[:, perm[0]], x)
        # Independent self/opp permutations destroy equality of the token flags:
        # a diagonal action preserves that equality, so cannot produce this input.
        obs['prev_opp_action'] = np.array([1])
        independent = encode_equivariant_tokens_batch(obs)
        self.assertFalse(np.array_equal(independent[:, :, 0], independent[:, :, 1]))
        # The recurrence itself commutes with a diagonal relabeling, independently
        # of the physical-order implementation used to couple rollout ties.
        net = self.semantic_policy().model
        h = torch.zeros((1,4,8)); hp = h.clone()
        rng = np.random.default_rng(3)
        for step in range(5):
            public = dict(prev_self_action=rng.integers(4,size=1),
                          prev_opp_action=rng.integers(4,size=1),
                          prev_self_reward=rng.normal(size=1), is_start=np.array([False]))
            local = bridge.remap_obs(public, perm)
            with torch.no_grad():
                qv, h = net.step(torch.from_numpy(encode_equivariant_tokens_batch(public,step_t=step)),h)
                qp, hp = net.step(torch.from_numpy(encode_equivariant_tokens_batch(local,step_t=step)),hp)
            np.testing.assert_allclose(qp.numpy()[:,perm[0]],qv.numpy(),atol=1e-7)
            np.testing.assert_allclose(hp.numpy()[:,perm[0]],h.numpy(),atol=1e-7)
        p = self.semantic_policy(); q = self.semantic_policy()
        base, trace = bridge.semantic_rollout(p, q, self.matrix, 32, 19)
        changed, other = bridge.semantic_rollout(p, q, self.matrix, 32, 19, 'relabeled_partner_asymmetric_obs')
        np.testing.assert_array_equal(trace['actions'], other['actions'])
        np.testing.assert_array_equal(trace['opponents'], other['opponents'])
        np.testing.assert_array_equal(base['welfare'], changed['welfare'])
        p = self.semantic_policy(False); q = self.semantic_policy(False)
        _, base = bridge.semantic_rollout(p, q, self.matrix, 32, 19)
        _, changed = bridge.semantic_rollout(p, q, self.matrix, 32, 19, 'relabeled_partner_asymmetric_obs')
        self.assertTrue(np.any(base['opponents'] != changed['opponents']))
        self.assertTrue(np.any(base['rewards'] != changed['rewards']))

    def test_forced_cue_boundary_and_stochastic_no_privilege(self):
        p, q = ConstantPolicy(0), ConstantPolicy(0)
        _, trace = bridge.semantic_rollout(p, q, self.matrix, 8, 7, 'forced_turn1_high_eq_cue')
        roles, _ = bridge.private_maps(8)
        np.testing.assert_array_equal(roles[np.arange(8), trace['actions'][:, 0]], 1)
        np.testing.assert_array_equal(trace['actions'][:, 1:], 0)
        np.testing.assert_array_equal(trace['opponents'][:, 1:], 0)
        np.testing.assert_array_equal(p.seen[1]['prev_self_action'], trace['actions'][:, 0])
        np.testing.assert_allclose(p.seen[1]['prev_self_reward'], 1.1)
        self.assertEqual(len(p.seen), 24)
        _, a = bridge.semantic_rollout(p, q, self.matrix, 1024, 7, 'stochastic_turn1_tiebreak')
        _, b = bridge.semantic_rollout(p, q, -100*self.matrix, 1024, 7, 'stochastic_turn1_tiebreak')
        np.testing.assert_array_equal(a['actions'], b['actions'])
        np.testing.assert_array_equal(a['opponents'], b['opponents'])
        np.testing.assert_array_equal(a['actions'][:, 2:], 0)
        changed = (a['actions'][:, :2] != 0).mean()
        self.assertTrue(.14 < changed < .23)
        np.testing.assert_array_equal(a['actions'], bridge.semantic_rollout(p, q, self.matrix, 1024, 7, 'stochastic_turn1_tiebreak')[1]['actions'])

    def test_private_raw_observation_and_physical_payoff(self):
        p, q = ConstantPolicy(0), ConstantPolicy(0)
        _, trace = bridge.semantic_rollout(p, q, self.matrix, 8, 17, 'independent_partner_labels')
        roles, mapping = bridge.private_maps(8)
        np.testing.assert_array_equal(p.seen[1]['prev_opp_action'], 0)
        np.testing.assert_array_equal(q.seen[1]['prev_self_action'], 0)
        np.testing.assert_array_equal(trace['opponents'][:, 0], mapping[:, 0])
        expected = self.matrix[roles[:, 0], roles[np.arange(8), mapping[:, 0]]]
        np.testing.assert_array_equal(trace['rewards'][:, 0], expected)
        np.testing.assert_array_equal(q.seen[1]['prev_self_reward'], self.matrix[roles[np.arange(8), mapping[:, 0]], roles[:, 0]])

    def test_baseline_original_evaluator_parity(self):
        p, q = self.semantic_policy(), self.semantic_policy()
        values, _ = bridge.semantic_rollout(p, q, self.matrix, 16, 79)
        _, original = exp3.evaluate(p, q, 'unseen_family', 16, 24, 79)
        np.testing.assert_array_equal(values['focal'], original['focal_return'])
        np.testing.assert_array_equal(values['welfare'], original['welfare'])
        same, _ = bridge.semantic_rollout(p, q, self.matrix, 16, 79, 'shared_obs_asymmetric_seed')
        np.testing.assert_array_equal(values['welfare'], same['welfare'])

    def test_r3_identification_release_and_frozen_ppo_drqn(self):
        for ppo in (False, True):
            if ppo:
                net = RecurrentActorCritic(hidden_dim=8).eval()
                policy = NeuralRL2PolicyV3(net, variant='rl2', deterministic=False)
            else:
                net = RecurrentQNet(hidden_dim=8).eval()
                policy = NeuralDRQNPolicyV3(net, name='test', variant='rl2')
            before = audit.weights_digest(net)
            proposed = []; seen = []
            original = policy.act
            def capture(obs, t):
                seen.append({k: v.copy() for k, v in obs.items()})
                result = original(obs, t); proposed.append(result.copy())
                return result
            with patch.object(policy, 'act', side_effect=capture):
                values, trace = bridge.r3_rollout(policy, 8, 91, 0., 'forced_oracle_probe_k4')
            np.testing.assert_array_equal(values['k4_rule_id_rate'], 1.)
            np.testing.assert_array_equal(trace['actions'][:, 4:], np.stack(proposed, 1)[:, 4:])
            for t in range(1,24):
                np.testing.assert_array_equal(seen[t]['prev_self_action'], trace['actions'][:, t-1])
                np.testing.assert_array_equal(seen[t]['prev_self_reward'], trace['rewards'][:, t-1])
            self.assertEqual(len(proposed), 24)
            self.assertEqual(before, audit.weights_digest(net))
            for d in (.3,.6):
                noisy, trace = bridge.r3_rollout(policy, 8, 91, d, 'forced_oracle_probe_k4')
                np.testing.assert_allclose(trace['posterior'].sum(1), 1.)
                self.assertTrue(np.isfinite(noisy['total_return']).all())

    def test_structural_math(self):
        stag = bridge.CANONICAL_TRAIN_FAMILIES['stag_hunt']
        chicken = bridge.CANONICAL_TRAIN_FAMILIES['chicken_anticoord']
        self.assertEqual(bridge.pure_nash(stag), {(0,0),(1,1)})
        self.assertEqual(bridge.pure_nash(self.matrix), {(0,0),(1,1),(2,2)})
        self.assertEqual(bridge.pure_nash(chicken), {(0,0),(1,2),(2,1)})
        self.assertAlmostEqual(bridge.structural_metrics(stag)['payoff_cosine_to_stag'], 1.)
        self.assertEqual(bridge.structural_metrics(self.matrix)['pure_ne_overlap_with_stag'], 2/3)
        self.assertEqual(bridge.structural_metrics(chicken)['pure_ne_overlap_with_stag'], 1/4)
        self.assertEqual(bridge.structural_metrics(self.matrix)['best_response_agreement_with_stag'], .75)
        self.assertEqual(bridge.structural_metrics(chicken)['best_response_agreement_with_stag'], .5)
        transitions = bridge.nash_transitions(chicken)
        self.assertTrue(transitions)
        for item in transitions:
            lam = item['lambda_value']
            self.assertEqual(sorted(bridge.pure_nash((1-lam)*stag+lam*chicken)), item['pure_ne_at'])
            self.assertTrue(item['pure_ne_before'] != item['pure_ne_at'] or item['pure_ne_after'] != item['pure_ne_at'])
        # Independent brute-force inequalities verify both players, including ties.
        for target in (self.matrix, chicken):
            for lam in (0.,.25,.5,.75,1.):
                matrix = (1-lam)*stag+lam*target
                expected = {(i,j) for i in range(4) for j in range(4)
                    if all(matrix[i,j] >= matrix[a,j]-1e-12 for a in range(4))
                    and all(matrix[j,i] >= matrix[b,i]-1e-12 for b in range(4))}
                self.assertEqual(bridge.pure_nash(matrix), expected)

    def fixtures(self, root):
        c = dict(self.cfg, seeds_a=[1001,1002], seeds_bc=[1001,1002],
                 n_eval_episodes=8, lambda_values=[0.,1.], n_bootstrap=3,
                 semantic_fits_dir=str(root/'semantic'), r3_fits_dir=str(root/'r3'),
                 results_dir=str(root/'output'))
        for seed in c['seeds_a']:
            for method in bridge.SWEEP_METHODS[:-1]:
                equiv = method.startswith('equiv')
                net = self.semantic_policy(equiv).model
                config = dict(seed=seed, arch='equivariant' if equiv else 'onehot', hidden_dim=8, horizon=24)
                path = Path(c['semantic_fits_dir'])/f'{method}_seed{seed}'/'checkpoint.pt'
                self.save_checkpoint(path, net, dict(config=config), seed)
            for method in ('rl2_ppo_691k','drqn_vanilla','drqn_aux_yr','noise_mt_drqn_aux_yr'):
                net = RecurrentActorCritic(hidden_dim=8) if method.startswith('rl2') else RecurrentQNet(hidden_dim=8)
                config = dict(seed=seed, hidden_dim=8, horizon=24, regime='R3', variant='rl2')
                path = Path(c['r3_fits_dir'])/f'R3_{method}_seed{seed}'/'checkpoint.pt'
                self.save_checkpoint(path, net, dict(trainer_config=config), seed)
        return c

    def save_checkpoint(self, path, net, payload, seed):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(payload, state_dict=net.state_dict()), path)
        path.with_name('receipt.json').write_text(json.dumps(dict(checkpoint_sha256=audit.digest(path), seed=seed, git_commit='synthetic')))

    def test_end_to_end_receipts_and_atomic_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.fixtures(Path(tmp))
            tables = bridge.run_study(cfg)
            out = Path(cfg['results_dir'])
            for name in bridge.TABLES:
                with (out/'tables'/f'{name}.csv').open() as f:
                    self.assertGreater(len(list(csv.DictReader(f))),0)
            self.assertEqual(len(tables[bridge.TABLES[0]]), 12)
            self.assertEqual(len(tables[bridge.TABLES[2]]), 18)
            self.assertEqual(len(tables[bridge.TABLES[4]]), 32)
            manifest = json.loads((out/'manifest.json').read_text())
            self.assertEqual(len(manifest['checkpoints']),14)
            self.assertTrue(all(x['frozen_verified'] for x in manifest['checkpoints'].values()))
            self.assertTrue(all(x['weights_before']==x['weights_after'] for x in manifest['checkpoints'].values()))
            self.assertTrue(manifest['zero_retrain'])
            self.assertEqual(manifest['offline_train_transitions'],0)
            self.assertTrue((out/'summary.json').is_file())
            self.assertEqual(len(list(out.rglob('*'))),9)  # 8 files + tables directory
            with self.assertRaises(FileExistsError):
                bridge.run_study(cfg)
            path = Path(cfg['semantic_fits_dir'])/'equiv_aux_yr_n4_b1_seed1001'/'checkpoint.pt'
            path.write_bytes(path.read_bytes()+b'corruption')
            cfg['results_dir'] = str(Path(tmp)/'corrupt_output')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                bridge.run_study(cfg)
            self.assertFalse(Path(cfg['results_dir']).exists())

    def test_integrity_mutation_and_nonempty_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.fixtures(Path(tmp))
            store = bridge.Checkpoints(cfg)
            policy = store.load('r3','drqn_aux_yr',1001)
            with torch.no_grad():
                next(policy.model.parameters()).add_(1)
            with self.assertRaisesRegex(RuntimeError,'changed'):
                store.verify()
            Path(cfg['results_dir']).mkdir()
            (Path(cfg['results_dir'])/'unrelated.txt').write_text('preserve')
            with self.assertRaises(FileExistsError):
                bridge.run_study(cfg)


if __name__ == '__main__':
    unittest.main()
