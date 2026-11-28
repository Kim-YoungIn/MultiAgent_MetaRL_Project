"""Public replay/state handoff contracts; no production checkpoint dependencies."""
import csv
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mamrl import study_review_reinforcements as s
from mamrl import study_forensic_audit as audit
from mamrl.agents.drqn_rl2 import RecurrentQNet, NeuralDRQNPolicyV3
from mamrl.agents.ppo_rl2 import RecurrentActorCritic
from mamrl.agents.baselines_v3 import NeuralRL2PolicyV3
from mamrl.envs.delayed_response import VectorizedDelayedResponseEnv
from mamrl.envs.ordinal_games import VectorizedOrdinalGameEnv

ROOT = Path(__file__).resolve().parents[1]


class ReviewReinforcementsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, root):
        cfg = json.loads((ROOT/'configs/review_reinforcements.json').read_text())
        cfg.update(output_dir=str(root/'output'), results_root=str(ROOT/'results'),
                   seeds_r3=[1001, 1002], seeds_exp6=[1001, 1002], n_eval_episodes=8,
                   n_bootstrap=10, families=['trust_ladder', 'stag_escalation'],
                   exp4_config=str(ROOT/'configs/exp4_multibarrier.json'),
                   exp4_overrides=dict(horizon=4, warmup_iters=2, batch_episodes=4,
                       grad_steps_per_iter=1, minibatch_episodes=4, hidden_dim=8, em_restarts=1, em_steps=2))
        for kind in ('r3', 'exp6', 'exp6c'): cfg[kind+'_fits_dir'] = str(root/kind)
        return cfg

    def save(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True); torch.save(payload, path)
        (path.parent/'receipt.json').write_text(json.dumps(dict(checkpoint_sha256=audit.digest(path), seed=payload.get('seed', payload.get('drqn_config', {}).get('seed')), git_commit='fixture')))

    def fixtures(self, cfg):
        for seed in cfg['seeds_r3']:
            for method in s.R3_METHODS[1:]:
                torch.manual_seed(seed)
                net = RecurrentActorCritic(hidden_dim=8) if method == 'rl2_ppo_691k' else RecurrentQNet(hidden_dim=8)
                c = dict(seed=seed, horizon=24, regime='R3', hidden_dim=8, mask_k=4,
                         variant='rl2_masked' if 'masked' in method else 'rl2')
                self.save(Path(cfg['r3_fits_dir'])/f'R3_{method}_seed{seed}/checkpoint.pt',
                          dict(state_dict=net.state_dict(), **{('trainer_config' if method == 'rl2_ppo_691k' else 'drqn_config'): c}))
        for kind in ('exp6', 'exp6c'):
            for family in cfg['families']:
                for seed in cfg['seeds_exp6']:
                    for method in s.ORD_METHODS:
                        name = ('mt_' if kind == 'exp6c' else '')+method
                        torch.manual_seed(seed); net = s.ordinal.OrdinalAuxDRQN(hidden_dim=8)
                        payload = dict(state_dict=net.state_dict(), seed=seed, config=dict(horizon=48, mask_k=8))
                        if kind == 'exp6c': payload.update(family=family, method=name)
                        else: payload.update(arm=method)
                        prefix = '6a' if kind == 'exp6' else 'exp6c'
                        self.save(Path(cfg[kind+'_fits_dir'])/f'{prefix}_{family}_{name}_seed{seed}/checkpoint.pt', payload)

    def test_native_diagonal_r3_and_ordinal(self):
        # Include stochastic PPO: replay must advance exactly its native RNG too.
        for method in ('drqn', 'ppo', 'masked'):
            torch.manual_seed(3)
            if method == 'ppo':
                net = RecurrentActorCritic(hidden_dim=8)
                p = NeuralRL2PolicyV3(net, variant='rl2', horizon=24, deterministic=False)
            else:
                net = RecurrentQNet(hidden_dim=8)
                p = NeuralDRQNPolicyV3(net, name=method, variant='rl2_masked' if method == 'masked' else 'rl2', horizon=24)
            before = audit.weights_digest(net)
            free = s.rollout(VectorizedDelayedResponseEnv('R3', 16, 24, 8), p, seed=9)
            swap = s.rollout(VectorizedDelayedResponseEnv('R3', 16, 24, 8), p, p, 4, 9)
            np.testing.assert_array_equal(free['actions'], swap['actions'])
            np.testing.assert_allclose(free['rewards'], swap['rewards'], atol=1e-6)
            self.assertEqual(before, audit.weights_digest(net))
        for family in s.FAMILIES:
            for method in s.ORD_METHODS:
                net = s.ordinal.OrdinalAuxDRQN(hidden_dim=8)
                p = s.OrdinalPolicy(net, method)
                free = s.rollout(VectorizedOrdinalGameEnv(family, 16, 48, 8), p, seed=9)
                swap = s.rollout(VectorizedOrdinalGameEnv(family, 16, 48, 8), p, p, 8, 9)
                np.testing.assert_array_equal(free['actions'], swap['actions'])
                np.testing.assert_allclose(free['rewards'], swap['rewards'], atol=1e-6)

    def test_oracle_replay_exact_bayes_and_no_hidden_copy(self):
        p = s.BayesOptimalPolicyV3('R3', 24)
        class Balanced(VectorizedDelayedResponseEnv):
            def reset(self): return super().reset(np.tile(np.arange(4), 2))
        free = s.rollout(Balanced('R3', 8, 24, 7), p, seed=8)
        swap = s.rollout(Balanced('R3', 8, 24, 7), p, p, 4, 8)
        np.testing.assert_array_equal(free['actions'], swap['actions'])
        self.assertAlmostEqual(swap['rewards'].sum(1).mean(), float(p.dp.adaptive_value(24)), places=6)
        # Independent network dimensions make copying collector hidden states invalid.
        a = s.OrdinalPolicy(s.ordinal.OrdinalAuxDRQN(hidden_dim=7), 'drqn_aux_yr')
        b = s.OrdinalPolicy(s.ordinal.OrdinalAuxDRQN(hidden_dim=11), 'drqn_vanilla')
        out = s.rollout(VectorizedOrdinalGameEnv('trust_ladder', 8, 48, 7), a, b, 8, 8)
        h = None
        with torch.no_grad():
            for obs in out['history']:
                _, h, _ = b.model.step(torch.from_numpy(b.encoder(obs)), h)
        torch.testing.assert_close(b.hidden, h)
        self.assertEqual(b.hidden.shape[-1], 11)
        self.assertNotEqual(a.hidden.data_ptr(), b.hidden.data_ptr())

    def test_receipt_identity_masks_and_freeze_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(Path(d)); self.fixtures(cfg); store = s.Checkpoints(cfg)
            p = store.load('r3', 'R3', 'drqn_aux_yr_masked', 1001)
            self.assertEqual(p.variant, 'rl2_masked'); store.verify()
            with torch.no_grad(): next(p.model.parameters()).add_(1)
            with self.assertRaises(RuntimeError): store.verify()
            path = Path(cfg['r3_fits_dir'])/'R3_drqn_vanilla_seed1001/checkpoint.pt'
            with path.open('ab') as f: f.write(b'tamper')
            with self.assertRaises(ValueError): store.load('r3', 'R3', 'drqn_vanilla', 1001)

    def test_trajectories_match_native_fixed_and_unseen_evaluators(self):
        c = json.loads((ROOT/'configs/exp6c_matched.json').read_text())
        c.update(n_eval_episodes=8, eval_seed_base=98760)
        seed = 1001; es = c['eval_seed_base']+seed
        for family in s.FAMILIES:
            for online in (False, True):
                for method in ('drqn_aux_yr', 'drqn_aux_yr_masked', 'drqn_prior_only', 'arm_ucb'):
                    torch.manual_seed(seed)
                    net = None if method == 'arm_ucb' else s.ordinal.OrdinalAuxDRQN(hidden_dim=8).eval()
                    for memory_reset in ((False, True) if method == 'drqn_aux_yr' else (False,)):
                        name = method + ('_mem_reset' if memory_reset else '')
                        p = s.OrdinalPolicy(net, name)
                        partner = s.matched.ExpectedSarsaPartner(family, 8, es+77) if online else None
                        ours = s.rollout(VectorizedOrdinalGameEnv(family, 8, 48, es), p, seed=es+13, online=partner)
                        mode = 'eval_reset_mem' if memory_reset else 'continuous'
                        if online: native = s.matched.evaluate(c, family, 'mt_'+method, seed, 'expected_sarsa', mode, net)
                        else: native = s.ordinal.evaluate(c, family, method, seed, 48, mode, net)
                        np.testing.assert_allclose(ours['rewards'].sum(1), native['totals'], atol=1e-6)
                        self.assertAlmostEqual(ours['opp'].sum(1).mean(), native['metrics']['opp_return'], places=6)

    def test_eta_formula_and_real_sealed_sources(self):
        self.assertEqual(s.eta_row('x', 'x', 2, 10, 10)['voi_realization_eta'], 1)
        self.assertEqual(s.eta_row('x', 'x', 2, 10, 2)['voi_realization_eta'], 0)
        self.assertIsNone(s.eta_row('x', 'x', 2, 2, 2)['voi_realization_eta'])
        rows = s.unified_voi(dict(results_root=str(ROOT/'results')))
        self.assertEqual(len({r['benchmark'] for r in rows}), 10)
        r0 = next(r for r in rows if r['benchmark'] == 'R0')
        self.assertGreater(r0['voi'], 0)
        self.assertTrue(all(Path(r['source']).is_file() for r in rows))
        for row in rows:
            if row['J_blind_opt'] is None:
                self.assertIsNone(row['voi_realization_eta'])
                self.assertIn('safe_floor_eta_proxy', row)
                continue
            self.assertAlmostEqual(row['voi_realization_eta'], (row['J_policy']-row['J_blind_opt'])/row['voi'])
        self.assertTrue(any(r['oracle_type'] == 'PBVI_lb' for r in rows))

    def test_same_replay_bytes_and_offline_consumption(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(Path(d)); cfg['seeds_exp6'] = [1001]
            c = json.loads((ROOT/'configs/exp4_multibarrier.json').read_text()); c.update(cfg['exp4_overrides'])
            buf = s.warmup_buffer(c, 1001); sha = s.buffer_digest(buf)
            planner = s.StructuralPlanner(buf, 4, 1001, 1, 2)
            _, consumed = s.train_offline(buf, 'drqn_aux_yr', c, 1001)
            self.assertEqual(planner.buffer_sha256, consumed)
            self.assertEqual(sha, s.buffer_digest(buf))
            with self.assertRaises(ValueError): buf['r'][0, 0] = 100
            changed = {k: v.copy() for k, v in buf.items()}; changed['a'][0, 0] += 1
            self.assertNotEqual(sha, s.buffer_digest(changed))
            rows = s.same_replay(cfg)
            self.assertEqual(len({r['buffer_sha256'] for r in rows}), 1)
            self.assertEqual({r['warmup_transitions'] for r in rows}, {32})

    def test_end_to_end_all_eight_tables_and_turn_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = self.config(Path(d)); self.fixtures(cfg)
            tables = s.run_study(cfg)
            for name in s.TABLES:
                path = Path(cfg['output_dir'])/'tables'/(name+'.csv')
                self.assertTrue(path.is_file())
                with path.open() as f: self.assertGreater(len(list(csv.DictReader(f))), 0)
            for regime in ('fixed', 'unseen_expected_sarsa'):
                for family in cfg['families']:
                    for method in s.ORD_METHODS:
                        method = ('mt_' if regime != 'fixed' else '')+method
                        curve = [r for r in tables['exp6_turn_trajectories'] if (r['regime'], r['family'], r['method']) == (regime, family, method)]
                        total = next(r['mean'] for r in tables['exp6_prior_vs_adapt_summary'] if (r['regime'], r['family'], r['method'], r['window']) == (regime, family, method, 'Total'))
                        self.assertAlmostEqual(sum(r['mean_reward'] for r in curve), total, places=6)
                        self.assertAlmostEqual(curve[-1]['cum_reward'], total, places=6)
            manifest = json.loads((Path(cfg['output_dir'])/'manifest.json').read_text())
            self.assertTrue(all(r['weights_before'] == r['weights_after'] for r in manifest['checkpoints'].values()))
            with self.assertRaises(FileExistsError): s.run_study(cfg)


if __name__ == '__main__': unittest.main()
