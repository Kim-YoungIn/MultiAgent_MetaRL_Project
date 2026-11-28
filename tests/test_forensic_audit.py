"""Synthetic audit contracts: no production output or training."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mamrl import study_forensic_audit as audit
from mamrl import study_exp3b_controls as controls
from mamrl import study_exp6_ordinal as ordinal
from mamrl import study_exp6c_matched as matched
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.study_reliability_sweep import rollout_r3_obs_corruption


class ForensicTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.cfg = json.loads(Path('configs/forensic_audit.json').read_text())

    def test_roles_and_switches(self):
        # Actual action->role mapping is deliberately nonidentity.
        perm = np.array([[2, 0, 3, 1], [2, 0, 3, 1]])
        ra = np.array([[0, 1, 1, 2, 0, 3, 2, 2, 1], [0]*9])
        rb = np.array([[0, 1, 2, 2, 1, 0, 2, 2, 1], [0]*9])
        inverse = np.argsort(perm, axis=1)
        a = np.take_along_axis(inverse, ra, 1); b = np.take_along_axis(inverse, rb, 1)
        m, c = audit.role_metrics(a, b, np.ones_like(a), np.ones_like(a), perm)
        np.testing.assert_array_equal(c['miscoord_rate'][0], [0,0,1,0,1,0,0,0,0])
        np.testing.assert_array_equal(c['trap_any_rate'][0], [0,0,0,0,0,1,0,0,0])
        self.assertEqual(audit.estimate(m['eq_switch_rate'][:1]), 5/7)
        self.assertEqual(audit.estimate(m['time_to_first_mutual_eq']), 2)
        self.assertEqual(m['never_reached_eq_rate'].mean(), .5)
        self.assertEqual(m['turn1_same_role_rate'].mean(), 1)
        self.assertEqual(m['high_eq_rate_late'][0], 1)
        self.assertTrue(np.isnan(audit.estimate(m['eq_switch_rate'][1:])))

    def test_mask_boundary_and_weights(self):
        obs = dict(prev_self_action=np.array([1,1,1]), prev_opp_action=np.array([2,2,2]),
                   prev_self_reward=np.array([3.,3.,3.]), turn=np.array([7,8,9]), is_start=np.zeros(3,bool))
        x = ordinal.PublicEncoder(48, 'masked', 8)(obs)
        np.testing.assert_array_equal(x[:2, 4:9], 0)
        self.assertEqual(x[2,6], 1); self.assertEqual(x[2,8], 1)
        model = ordinal.OrdinalAuxDRQN().eval(); before = audit.weights_digest(model)
        c = json.loads(Path('configs/exp6c_matched.json').read_text()); c['n_eval_episodes'] = 8
        for online in (False, True):
            for mode in ('full', 'eval_mask_early_k8', 'eval_reset_mem'):
                r, _ = audit.ordinal_rollout(c, 'trust_ladder', 'drqn_aux_yr', 1001, model, mode, online)
                self.assertEqual(r.shape, (8,48))
        self.assertEqual(before, audit.weights_digest(model))

    def test_original_evaluator_parity(self):
        c = json.loads(Path('configs/exp6c_matched.json').read_text()); c['n_eval_episodes'] = 8
        model = ordinal.OrdinalAuxDRQN().eval()
        for online in (False, True):
            for mode, arm in [('full','drqn_aux_yr'), ('eval_mask_early_k8','drqn_aux_yr_masked'), ('eval_reset_mem','drqn_aux_yr')]:
                r, ro = audit.ordinal_rollout(c, 'stag_escalation', 'drqn_aux_yr', 1002, model, mode, online)
                deployment = 'eval_reset_mem' if mode == 'eval_reset_mem' else 'continuous'
                expected = (matched.evaluate(c, 'stag_escalation', arm, 1002, 'expected_sarsa', deployment, model)
                            if online else ordinal.evaluate(c, 'stag_escalation', arm, 1002, 48, deployment, model))
                np.testing.assert_array_equal(r.sum(1), expected['totals'])
                self.assertAlmostEqual(ro.sum(1).mean(), expected['metrics']['opp_return'])

    def test_recovery(self):
        actions = np.array([[4,4,0,4,4], [0,4,5,5,0], [0,0,0,0,0], [0,0,0,0,4]])
        rewards = np.array([[-2,-2,.2,-2,1], [.2,-2,-2,-2,.2], [.2]*5, [.2,.2,.2,.2,-2]])
        m = audit.recovery_metrics(actions, rewards)
        self.assertEqual(audit.estimate(m['post_wrong_switch_rate']), 3/6)
        self.assertEqual(audit.estimate(m['post_wrong_to_probe_or_safe_rate']), 2/6)
        self.assertEqual(audit.estimate(m['post_wrong_recovery_latency']), 2.5)
        self.assertEqual(audit.estimate(m['post_wrong_recovery_rate']), 2/3)
        self.assertAlmostEqual(audit.estimate(m['post_wrong_remaining_return']), (-2+.2-2+1-2-2+.2)/3)
        self.assertTrue(np.isnan(audit.estimate(m['post_wrong_switch_rate'][2:3])))

    def test_probe_disjoint_math(self):
        rng = np.random.default_rng(91)
        y = rng.integers(4,size=512); yy = rng.integers(4,size=512)
        x = np.eye(4)[y] + rng.normal(0,.01,(512,4))
        xx = np.eye(4)[yy] + rng.normal(0,.01,(512,4))
        self.assertEqual(audit.ridge_probe(x,y,xx,yy,4), 1)
        acc = audit.ridge_probe(rng.normal(size=(512,8)),y,rng.normal(size=(512,8)),yy,4)
        self.assertLess(abs(acc-.25), .08)
        # Class imbalance: majority prediction must have balanced accuracy .5.
        train_y = np.array([0]*90+[1]*10); test_y = np.array([0]*90+[1]*10)
        self.assertEqual(audit.ridge_probe(np.zeros((100,2)),train_y,np.zeros((100,2)),test_y,2,balanced=True), .5)

    def test_u4_channel_and_hidden_timing(self):
        model = RecurrentQNet().eval()
        p = NeuralDRQNPolicyV3(model,name='test',variant='rl2')
        for d in (0., .3, .6):
            m, h, theta, flags = audit.u4_rollout(p,d,8,333,'full')
            _, original = rollout_r3_obs_corruption(p,noise_d=d,n_episodes=8,horizon=24,seed=333)
            np.testing.assert_array_equal(m['mean_return'],original['total_return'])
            self.assertEqual(h[8].shape,(8,64)); self.assertEqual(theta.shape,(8,))
            if d == 0: self.assertFalse(flags[8].any())
            else:
                rng = np.random.default_rng(333 + 503)
                for t in range(15):
                    flip = rng.random(8) < d; rng.integers(1,4,size=8,dtype=np.int64)
                    if t + 2 in (4,8,16): np.testing.assert_array_equal(flags[t+2], flip)

    def test_contrast_conditional_and_missing(self):
        c = dict(n_bootstrap=20,bootstrap_seed=1)
        a = np.array([[[2,4],[0,0]],[[3,4],[0,0]]],float)
        b = a.copy(); b[:,:,0] = 0
        r = audit.contrast(a,b,c)
        self.assertEqual(r['diff_mean'],.625); self.assertEqual(r['sign_count'],'2/2')
        missing = np.zeros_like(a)
        r = audit.contrast(missing,b,c)
        self.assertEqual(r['seeds_undefined'],2); self.assertIsNone(r['t_ci_low'])

    def test_split_validation(self):
        cfg = dict(self.cfg, probe_test_seed_base=self.cfg['probe_train_seed_base'] + 17)
        with self.assertRaisesRegex(ValueError, 'splits overlap'):
            audit.run_study(cfg)

    def test_atomic_failure_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'output.csv'; path.write_text('old')
            with patch.object(audit.os, 'replace', side_effect=OSError('injected failure')):
                with self.assertRaises(OSError): audit.atomic_text(path, 'new')
            self.assertEqual(path.read_text(), 'old')
            self.assertEqual(list(Path(td).iterdir()), [path])

    def test_hash_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'checkpoint.pt'; torch.save({'x':torch.zeros(1)},path)
            (path.parent/'receipt.json').write_text(json.dumps({'checkpoint_sha256':'bad'}))
            with self.assertRaisesRegex(ValueError,'hash mismatch'): audit.verified_payload(path,{})

    def test_synthetic_end_to_end_all_tables(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); cfg = dict(self.cfg, seeds_a=[1001,1002], seeds_bc=[1001,1002],
                n_eval_episodes=8,n_probe_episodes=8,n_bootstrap=4,results_dir=str(root/'out'))
            configs = {}
            for key in ('exp3_config','exp6_config','exp6c_config','u4_config'):
                c = json.loads(Path(cfg[key]).read_text()); c['output_dir'] = str(root/key)
                path = root/(key+'.json'); path.write_text(json.dumps(c)); cfg[key] = str(path); configs[key] = c
            def save(c, name, payload):
                path = Path(c['output_dir'])/'fits'/name/'checkpoint.pt'; path.parent.mkdir(parents=True)
                torch.save(payload,path)
                (path.parent/'receipt.json').write_text(json.dumps({'checkpoint_sha256':audit.digest(path)}))
            for seed in cfg['seeds_bc']:
                for name, arch, hd in [('equiv_aux_yr_n4_b1','equivariant',32),('onehot_aux_yr_s128_aug','onehot',128)]:
                    net = (controls.EquivariantRecurrentQNet(controls.TOKEN_FEAT_DIM,hd,4) if arch == 'equivariant'
                           else controls.SymmetricRecurrentQNet(controls.SYM_OBS_DIM,hd,4))
                    save(configs['exp3_config'],f'{name}_seed{seed}',dict(state_dict=net.state_dict(),config=dict(arch=arch,hidden_dim=hd,seed=seed)))
                for online, key in [(False,'exp6_config'),(True,'exp6c_config')]:
                    for family in ('trust_ladder','stag_escalation'):
                        for arm in ordinal.ARMS_A:
                            method = ('mt_' if online else '')+arm
                            prefix = 'exp6c' if online else '6a'
                            save(configs[key],f'{prefix}_{family}_{method}_seed{seed}',dict(state_dict=ordinal.OrdinalAuxDRQN().state_dict(),
                                family=family,method=method,arm=arm,seed=seed))
                for method in ('drqn_aux_yr','noise_mt_drqn_aux_yr'):
                    field = 'drqn_config' if method == 'drqn_aux_yr' else 'trainer_config'
                    save(configs['u4_config'],f'R3_{method}_seed{seed}',dict(state_dict=RecurrentQNet().state_dict(),
                        **{field:dict(seed=seed,regime='R3',hidden_dim=64,variant='rl2',mask_k=4)}))
            with patch.object(ordinal,'gate0',return_value=dict(blind=9.6,voi=14.4)):
                tables = audit.run_study(cfg)
            for name in audit.TABLES:
                path = root/'out'/'tables'/(name+'.csv')
                with path.open() as f: self.assertGreater(len(list(csv.DictReader(f))),0,name)
            self.assertEqual(len(tables['exp3b_dual_eq_turns']),5*24)
            self.assertEqual(len(tables['exp6_turn_curves']),4*2*5*48)
            manifest = json.loads((root/'out'/'manifest.json').read_text())
            self.assertTrue(manifest['zero_retrain']); self.assertEqual(manifest['offline_train_transitions'],0)
            self.assertEqual(len(manifest['checkpoints']),40)
            self.assertFalse(list(root.rglob('*.tmp')))
            with self.assertRaises(FileExistsError): audit.run_study(cfg)


if __name__ == '__main__': unittest.main()
