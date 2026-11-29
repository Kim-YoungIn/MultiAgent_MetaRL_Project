"""Unit tests for Stage 2 follow-up reinforcements (F1 trajectory/restored audit + R3 N=10)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mamrl import study_ccs_followup as follow
from mamrl import study_exp6_ordinal as ordinal
from mamrl.agents.drqn_rl2 import RecurrentQNet
from mamrl.agents.ppo_rl2 import N_ACTIONS, OBS_DIM
from mamrl.study_reliability_sweep import _atomic_write_json
from mamrl.study_u3b_maml_vs_incontext import _atomic_torch, _digest


class TestCCSFollowup(unittest.TestCase):
    def test_f1_opponent_restored_resets_partner_state_at_k_only(self) -> None:
        torch.manual_seed(0)
        net = ordinal.OrdinalAuxDRQN(hidden_dim=16).eval()
        rec_cont = follow.rollout_f1_deployment(
            net, horizon=16, mask_k=4, n_episodes=32, env_seed=123, restore_partner_at_k=False
        )
        rec_rest = follow.rollout_f1_deployment(
            net, horizon=16, mask_k=4, n_episodes=32, env_seed=123, restore_partner_at_k=True
        )
        # Prefix turns 0..3 must be bit-for-bit identical.
        np.testing.assert_array_equal(rec_cont['type_ids'], rec_rest['type_ids'])
        np.testing.assert_array_equal(rec_cont['actions'][:, :4], rec_rest['actions'][:, :4])
        np.testing.assert_array_equal(rec_cont['rewards'][:, :4], rec_rest['rewards'][:, :4])
        # At turn K=4, restored partner state must be exactly 0 (initial_id for trust_ladder).
        np.testing.assert_array_equal(rec_rest['partner_states'][:, 4], np.zeros(32, dtype=np.int64))

    def test_tiny_end_to_end_f1_and_r3_n10_reuse_and_train(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            base_runs = tpath / 'base_runs'
            base_cfg = {
                'r3': {
                    'horizon': 12, 'mask_k': 4, 'hidden_dim': 16,
                    'drqn_iters': 2, 'drqn_warmup_iters': 1, 'drqn_batch_episodes': 8,
                    'drqn_replay_capacity': 32, 'drqn_grad_steps': 1, 'drqn_minibatch': 8,
                    'drqn_lr': 0.003, 'drqn_gamma': 1.0, 'drqn_polyak_tau': 0.05,
                    'drqn_aux_y_weight': 2.0, 'drqn_aux_r_weight': 1.0,
                    'lambda_diff': 1.0, 'outcome_weight': 1.0,
                    'lambda_mi_drqn': 0.15, 'mi_temp_drqn': 0.5,
                },
                'exp6': {
                    'families': ['trust_ladder'], 'horizon': 16, 'mask_k': 4, 'hidden_dim': 16,
                },
            }
            base_cfg_path = tpath / 'base_cfg.json'
            base_cfg_path.write_text(json.dumps(base_cfg))

            # Populate fake sealed base checkpoints (2 seeds) for both F1 and R3
            for s in (1001, 1002):
                for m in follow.F1_METHODS:
                    fdir = base_runs / 'track3_exp6' / f'trust_ladder_{m}_seed{s}'
                    fdir.mkdir(parents=True)
                    net = ordinal.OrdinalAuxDRQN(hidden_dim=16)
                    ckpt = fdir / 'checkpoint.pt'
                    _atomic_torch(ckpt, dict(state_dict=net.state_dict(), config=base_cfg['exp6'], family='trust_ladder', method=m, seed=s))
                    _atomic_write_json(fdir / 'receipt.json', dict(checkpoint_sha256=_digest(ckpt), transitions=100))
                for m in follow.R3_N10_METHODS:
                    rdir = base_runs / 'track1_r3' / f'{m}_seed{s}'
                    rdir.mkdir(parents=True)
                    qnet = RecurrentQNet(OBS_DIM, 16, N_ACTIONS)
                    ckpt = rdir / 'checkpoint.pt'
                    _atomic_torch(ckpt, dict(state_dict=qnet.state_dict(), config=base_cfg['r3'], method=m, seed=s))
                    _atomic_write_json(rdir / 'receipt.json', dict(checkpoint_sha256=_digest(ckpt), transitions=192))

            cfg = {
                'base_config': str(base_cfg_path),
                'base_runs_dir': str(base_runs),
                'output_dir': str(tpath / 'out_runs'),
                'results_dir': str(tpath / 'out_res'),
                'f1_seeds': [1001, 1002],
                'r3_base_seeds': [1001, 1002],
                'r3_extra_seeds': [1003],
                'workers': 1,
                'n_eval_episodes': 16,
                'eval_seed_base': 70000,
                'n_bootstrap': 50,
                'bootstrap_seed': 11,
                'delta_return': 0.3,
            }
            summary = follow.run_study(cfg, workers=1, part='all')
            self.assertEqual(len(summary['tables']['f1_audit_summary']), 8)
            self.assertEqual(len(summary['tables']['f1_audit_by_type']), 64)
            self.assertEqual(len(summary['tables']['r3_n10_methods']), 5)
            self.assertEqual(len(summary['tables']['r3_n10_per_seed']), 15)
            # Verify 2 reused + 1 trained extra seed
            sources = {r['seed']: r['checkpoint_source'] for r in summary['tables']['r3_n10_per_seed']}
            self.assertEqual(sources, {1001: 'sealed_base_n5', 1002: 'sealed_base_n5', 1003: 'followup_extra_n5'})


if __name__ == '__main__':
    unittest.main()
