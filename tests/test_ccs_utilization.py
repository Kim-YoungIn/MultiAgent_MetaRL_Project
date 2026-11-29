"""Unit tests for Stage 2 Counterfactual Context-Sensitivity (CCS) losses and study."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mamrl.study_ccs_utilization import (
    ccs_difftd_loss,
    ccs_mi_value,
    marginal_action_entropy_np,
    train_r3_drqn_ccs,
    train_r3_ppo_ccs,
    train_exp6_ccs,
    _run_exp4_seed,
)


class TestCCSUtilization(unittest.TestCase):
    def test_difftd_exact_shift_invariance_and_zero_at_exact_fit(self):
        torch.manual_seed(7)
        b, t_len, n_a = 12, 8, 4
        q_sa = torch.randn(b, t_len, dtype=torch.float64, requires_grad=True)
        targets = torch.randn(b, t_len, dtype=torch.float64)
        actions = torch.randint(0, n_a, (b, t_len))

        # 1) Exact fit => zero differential loss
        loss_exact = ccs_difftd_loss(targets.clone(), targets, actions, outcome_weight=1.5)
        self.assertLess(float(loss_exact.item()), 1e-12)

        # 2) Context-blind action-dependent shift c_t(a) cancels identically
        c_table = torch.randn(t_len, n_a, dtype=torch.float64)
        shift = torch.stack([c_table[torch.arange(t_len), actions[i]] for i in range(b)], dim=0)
        l_base = ccs_difftd_loss(q_sa, targets, actions, outcome_weight=1.0)
        l_shift = ccs_difftd_loss(q_sa + shift, targets, actions, outcome_weight=1.0)
        self.assertLess(float((l_base - l_shift).abs().detach().item()), 1e-12)

        # 3) Constant IWL prediction has strictly positive loss & nonzero gradient when targets differ
        const_q = torch.zeros_like(targets, requires_grad=True)
        l_iwl = ccs_difftd_loss(const_q, targets, actions, outcome_weight=1.0)
        self.assertGreater(float(l_iwl.item()), 0.1)
        l_iwl.backward()
        self.assertGreater(float(const_q.grad.norm().item()), 1e-3)

    def test_ccs_mi_zero_for_iwl_and_uniform_positive_for_context_conditioned(self):
        b, t_len, n_a = 16, 6, 4
        # 1) Collapsed IWL policy (identical across episodes) => MI == 0
        one_logits = torch.tensor([3.0, -1.0, -2.0, 0.5], dtype=torch.float64).view(1, 1, n_a).expand(b, t_len, n_a)
        mi_iwl = ccs_mi_value(one_logits, temperature=1.0, start_t=0)
        self.assertLess(float(mi_iwl.item()), 1e-10)

        # 2) Uniform random policy => MI == 0 (unlike naive entropy bonus!)
        unif_logits = torch.zeros((b, t_len, n_a), dtype=torch.float64)
        mi_unif = ccs_mi_value(unif_logits, temperature=1.0, start_t=0)
        self.assertLess(float(mi_unif.item()), 1e-10)

        # 3) Perfectly context-conditioned distinct confident actions => MI == log(n_a)
        sharp = torch.full((b, t_len, n_a), -40.0, dtype=torch.float64)
        for i in range(b):
            sharp[i, :, i % n_a] = 40.0
        sharp.requires_grad_(True)
        mi_icl = ccs_mi_value(sharp, temperature=1.0, start_t=2)
        self.assertAlmostEqual(float(mi_icl.item()), math.log(n_a), places=6)

        # 4) Nonsaturated perturbed logits have nonzero MI gradient
        torch.manual_seed(9)
        pert = (0.2 * torch.randn((b, t_len, n_a), dtype=torch.float64)).requires_grad_(True)
        mi_p = ccs_mi_value(pert, temperature=1.0, start_t=0)
        self.assertGreater(float(mi_p.item()), 0.0)
        (-mi_p).backward()
        self.assertGreater(float(pert.grad.norm().item()), 1e-4)

    def test_tiny_trainers_smoke_zero_extra_params(self):
        rcfg = dict(
            horizon=8, mask_k=2, hidden_dim=16, drqn_iters=3, drqn_warmup_iters=1,
            drqn_batch_episodes=8, drqn_replay_capacity=32, drqn_grad_steps=2,
            drqn_minibatch=8, drqn_lr=3e-3, drqn_gamma=1.0, drqn_polyak_tau=0.05,
            drqn_aux_y_weight=2.0, drqn_aux_r_weight=1.0,
            ppo_batch_episodes=8, ppo_total_transitions=128, ppo_epochs=2,
            ppo_minibatches=2, ppo_lr=2e-3, ppo_gamma=1.0, ppo_gae_lambda=0.95,
            ppo_clip_eps=0.2, ppo_entropy_coef=0.1, ppo_entropy_coef_end=0.01,
            ppo_value_coef=0.5, ppo_max_grad_norm=1.0,
            lambda_diff=1.0, outcome_weight=1.0, lambda_mi_drqn=0.15,
            mi_temp_drqn=0.5, lambda_mi_ppo=0.15,
        )
        q_van, _, t1 = train_r3_drqn_ccs(rcfg, 'r3_drqn_vanilla', 1001)
        q_ccs, _, t2 = train_r3_drqn_ccs(rcfg, 'r3_drqn_ccs_both', 1001)
        self.assertEqual(t1, t2)
        self.assertEqual(
            sum(p.numel() for p in q_van.parameters()),
            sum(p.numel() for p in q_ccs.parameters()),
        )
        p_van, _, tp1 = train_r3_ppo_ccs(rcfg, 'r3_ppo_vanilla', 1001)
        p_ccs, _, tp2 = train_r3_ppo_ccs(rcfg, 'r3_ppo_ccs_mi', 1001)
        self.assertEqual(tp1, tp2)
        self.assertEqual(
            sum(p.numel() for p in p_van.parameters()),
            sum(p.numel() for p in p_ccs.parameters()),
        )

        xcfg = dict(
            horizon=12, mask_k=2, hidden_dim=16, n_iters=3, batch_episodes=8,
            minibatch_episodes=8, grad_steps_per_iter=2, replay_batches=4,
            lr=3e-3, gamma=1.0, polyak_tau=0.05, eps_start=0.9, eps_end=0.05,
            max_grad_norm=5.0, aux_weight=1.0, lambda_diff=1.0, outcome_weight=1.0,
            lambda_mi=0.15, mi_temp=0.5,
        )
        e6_m, _, te6 = train_exp6_ccs(xcfg, 'trust_ladder', 'exp6_ccs_difftd', 1001)
        e6_v, _, _ = train_exp6_ccs(xcfg, 'trust_ladder', 'exp6_vanilla', 1001)
        e6_a, _, _ = train_exp6_ccs(xcfg, 'trust_ladder', 'exp6_aux_yr', 1001)
        e6_mi, _, _ = train_exp6_ccs(xcfg, 'stag_escalation', 'exp6_ccs_mi', 1001)
        self.assertGreater(te6, 0)
        self.assertEqual(sum(p.numel() for p in e6_m.parameters()), sum(p.numel() for p in e6_v.parameters()))
        self.assertEqual(sum(p.numel() for p in e6_a.parameters()), sum(p.numel() for p in e6_mi.parameters()))
        self.assertGreater(marginal_action_entropy_np(np.tile(np.arange(4)[:, None], (2, 6)), 4, start_t=2), 1.3)
        # Non-divisible PPO transition budget must be rejected
        bad_rcfg = {**rcfg, 'ppo_total_transitions': 100}
        with self.assertRaises(ValueError):
            train_r3_ppo_ccs(bad_rcfg, 'r3_ppo_ccs_mi', 1001)

    def test_exp4_same_replay_smoke_and_immutable_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiny_exp4 = dict(
                horizon=16, mask_k=4, hidden_dim=16, batch_episodes=8,
                warmup_iters=2, grad_steps_per_iter=2, minibatch_episodes=8,
                lr=3e-3, gamma=1.0, polyak_tau=0.05, aux_scale=1.0,
            )
            cfg_path = Path(tmp) / 'exp4_tiny.json'
            cfg_path.write_text(json.dumps(tiny_exp4))
            cfg = dict(
                n_eval_episodes=16, eval_seed_base=99600,
                exp4=dict(exp4_config=str(cfg_path), lambda_diff=1.0, outcome_weight=2.0, em_restarts=1, em_steps=3),
            )
            rows = _run_exp4_seed((cfg, 1001))
            self.assertEqual(len(rows), 5)
            shas = {r['buffer_sha256'] for r in rows}
            self.assertEqual(len(shas), 1)
            for r in rows:
                for key in ('total_mean', 'total_median', 'early_auc', 'counterpart_mean', 'tier1_rate', 'tier2_rate', 'tier3_rate'):
                    self.assertIn(key, r)


if __name__ == '__main__':
    unittest.main()
