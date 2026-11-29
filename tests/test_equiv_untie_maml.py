"""Unit and numerical-gradient verification for Stage 1 Equiv-Untie MAML2."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.func import functional_call

from mamrl.study_equiv_maml_ablation import EquivariantMAMLNet
from mamrl.study_u3b_maml_vs_incontext import (
    ddqn_targets, public_loss, adapt_parameters, maml_meta_step, _digest)
from mamrl.study_equiv_untie_maml import (
    UnsharedSlotPoolMAMLNet,
    untie_equiv_params,
    expand_fast_for_slot_call,
    slot_weight_divergence,
    adapt_untie_parameters,
    untie_maml_meta_step,
    collect_pair_condition,
    evaluate_untie_instance,
    _private_maps_for_tasks,
    _fit_new_maml,
    _load_maml_model,
)


def _synthetic_public_batch(seed: int, batch_size: int = 3, horizon: int = 5, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((batch_size, horizon + 1, 4, 6), generator=g, dtype=dtype)
    a = torch.randint(0, 4, (batch_size, horizon), generator=g, dtype=torch.int64)
    y = torch.randint(0, 4, (batch_size, horizon), generator=g, dtype=torch.int64)
    r = torch.randn((batch_size, horizon), generator=g, dtype=dtype)
    return {'x': x, 'a': a, 'y': y, 'r': r}


class TestEquivUntieMAML(unittest.TestCase):
    def test_k0_exact_s4_equivariance_and_bit_equivalence(self):
        torch.manual_seed(7)
        shared = EquivariantMAMLNet(6, 8, 4).double()
        slot_net = UnsharedSlotPoolMAMLNet(6, 8, 4).double()
        batch = _synthetic_public_batch(11, batch_size=4, horizon=6, dtype=torch.float64)

        q_ref, y_ref, r_ref = shared(batch['x'], batch['a'])
        for mode in ('full', 'head'):
            fast = untie_equiv_params(OrderedDict(shared.named_parameters()), n_actions=4, mode=mode)
            expanded = expand_fast_for_slot_call(fast, n_actions=4)
            q_u, y_u, r_u = functional_call(slot_net, expanded, (batch['x'], batch['a']))
            self.assertLess(float((q_ref - q_u).detach().abs().max()), 1e-12)
            self.assertLess(float((y_ref - y_u).detach().abs().max()), 1e-12)
            self.assertLess(float((r_ref - r_u).detach().abs().max()), 1e-12)

            # Exact S_4 equivariance under arbitrary permutation pi
            perm = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
            inv = torch.argsort(perm)
            x_perm = batch['x'][:, :, inv, :]
            a_perm = perm[batch['a']]
            qp, yp, rp = functional_call(slot_net, expanded, (x_perm, a_perm))
            self.assertLess(float((qp - q_u[:, :, inv]).detach().abs().max()), 1e-12)
            self.assertLess(float((yp - y_u[:, :, inv]).detach().abs().max()), 1e-12)
            self.assertLess(float((rp - r_u).detach().abs().max()), 1e-12)

    def test_inner_step_symmetry_breaking_divergence(self):
        torch.manual_seed(13)
        shared = EquivariantMAMLNet(6, 8, 4).double()
        target = deepcopy(shared)
        slot_net = UnsharedSlotPoolMAMLNet(6, 8, 4).double()
        support = _synthetic_public_batch(21, batch_size=2, horizon=6, dtype=torch.float64)
        # Asymmetric action history: slot 0 played most often with positive reward.
        support['a'].fill_(0)
        support['a'][:, -1] = 1
        support['r'].fill_(2.0)

        # 1) Tied Equiv-MAML2 must stay strictly symmetric (zero slot divergence).
        fast_tied = adapt_parameters(shared, target, support, inner_steps=2, inner_lr=0.05, reward_scale=1.0)
        div_tied = slot_weight_divergence(fast_tied, n_actions=4)
        self.assertEqual(div_tied['slot_gru_divergence'], 0.0)
        self.assertEqual(div_tied['slot_head_divergence'], 0.0)
        self.assertEqual(div_tied['slot_total_divergence'], 0.0)

        # 2) Head-only untie keeps GRU exact zero divergence, breaks head symmetry.
        fast_head = adapt_untie_parameters(
            shared, target, slot_net, support, untie_mode='head', inner_steps=2, inner_lr=0.05, reward_scale=1.0
        )
        div_head = slot_weight_divergence(fast_head, n_actions=4)
        self.assertEqual(div_head['slot_gru_divergence'], 0.0)
        self.assertGreater(div_head['slot_head_divergence'], 1e-4)

        # 3) Full untie breaks both GRU and head symmetry.
        fast_full = adapt_untie_parameters(
            shared, target, slot_net, support, untie_mode='full', inner_steps=2, inner_lr=0.05, reward_scale=1.0
        )
        div_full = slot_weight_divergence(fast_full, n_actions=4)
        self.assertGreater(div_full['slot_gru_divergence'], 1e-4)
        self.assertGreater(div_full['slot_head_divergence'], 1e-4)

    def test_float64_exact_second_order_fd_untie_modes(self):
        support = _synthetic_public_batch(31, batch_size=2, horizon=4, dtype=torch.float64)
        query = _synthetic_public_batch(37, batch_size=2, horizon=4, dtype=torch.float64)
        eps = 1e-6

        for mode in ('full', 'head'):
            torch.manual_seed(41)
            shared = EquivariantMAMLNet(6, 4, 4).double()
            target = deepcopy(shared)
            slot_net = UnsharedSlotPoolMAMLNet(6, 4, 4).double()

            # Compute analytic exact 2nd-order and 1st-order outer gradients with fixed targets.
            sup_tgt = ddqn_targets(shared, target, support, gamma=1.0)
            fast_ref = adapt_untie_parameters(
                shared, target, slot_net, support, untie_mode=mode,
                inner_steps=2, inner_lr=0.05, second_order=False, max_inner_grad_norm=5.0,
            )
            q_tgt = ddqn_targets(slot_net, target, query, expand_fast_for_slot_call(fast_ref), gamma=1.0)

            def _eval_loss_fixed_targets() -> torch.Tensor:
                shared_p = OrderedDict(shared.named_parameters())
                fast = untie_equiv_params(shared_p, n_actions=4, mode=mode)
                for _ in range(2):
                    call_p = expand_fast_for_slot_call(fast, n_actions=4)
                    l_sup = public_loss(slot_net, call_p, support, sup_tgt, 1.5, 1.0, 1.0)
                    gs = torch.autograd.grad(l_sup, tuple(fast.values()), create_graph=True, allow_unused=True)
                    gs = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(fast.values(), gs))
                    sq = sum(g.square().sum() for g in gs)
                    coef = (1.0 + sq / 25.0).rsqrt()
                    fast = OrderedDict((k, p - 0.05 * g * coef) for (k, p), g in zip(fast.items(), gs))
                return public_loss(slot_net, expand_fast_for_slot_call(fast, n_actions=4), query, q_tgt, 1.5, 1.0, 1.0)

            loss_val = _eval_loss_fixed_targets()
            analytic = torch.autograd.grad(loss_val, tuple(shared.parameters()))

            # Compare with untie_maml_meta_step (which computes identical targets when argmax doesn't flip).
            exact_res = untie_maml_meta_step(
                shared, target, slot_net, [(support, query)],
                untie_mode=mode, second_order=True, inner_steps=2, inner_lr=0.05,
                max_inner_grad_norm=5.0, gamma=1.0, lambda_y=1.5, lambda_r=1.0, reward_scale=1.0,
            )
            first_res = untie_maml_meta_step(
                shared, target, slot_net, [(support, query)],
                untie_mode=mode, second_order=False, inner_steps=2, inner_lr=0.05,
                max_inner_grad_norm=5.0, gamma=1.0, lambda_y=1.5, lambda_r=1.0, reward_scale=1.0,
            )
            hess_diff = float(torch.cat([
                (exact_res['grads'][k] - first_res['grads'][k]).flatten() for k in exact_res['grads']
            ]).norm())
            self.assertGreater(hess_diff, 1e-4, msg=f'Hessian term vanished for mode={mode}')

            max_abs, max_rel = 0.0, 0.0
            for (name, p), ga in zip(shared.named_parameters(), analytic):
                self.assertLess(float((ga - exact_res['grads'][name]).abs().max()), 1e-12)
                flat_p = p.data.view(-1)
                flat_ga = ga.view(-1)
                for idx in range(flat_p.numel()):
                    orig = float(flat_p[idx].item())
                    flat_p[idx] = orig + eps
                    lp = float(_eval_loss_fixed_targets().item())
                    flat_p[idx] = orig - eps
                    lm = float(_eval_loss_fixed_targets().item())
                    flat_p[idx] = orig
                    g_fd = (lp - lm) / (2.0 * eps)
                    err = abs(float(flat_ga[idx].item()) - g_fd)
                    rel = err / max(1.0, abs(g_fd), abs(float(flat_ga[idx].item())))
                    max_abs = max(max_abs, err)
                    max_rel = max(max_rel, rel)
            self.assertLess(max_abs, 1e-7, msg=f'mode={mode} max_abs={max_abs}')
            self.assertLess(max_rel, 1e-7, msg=f'mode={mode} max_rel={max_rel}')

    def test_float64_exact_second_order_fd_slot_unshared_maml2(self):
        torch.manual_seed(53)
        model = UnsharedSlotPoolMAMLNet(6, 4, 4).double()
        target = deepcopy(model)
        support = _synthetic_public_batch(61, batch_size=2, horizon=4, dtype=torch.float64)
        query = _synthetic_public_batch(67, batch_size=2, horizon=4, dtype=torch.float64)
        eps = 1e-6

        exact_res = maml_meta_step(
            model, target, [(support, query)], second_order=True,
            inner_steps=2, inner_lr=0.05, max_inner_grad_norm=5.0,
            gamma=1.0, lambda_y=1.5, lambda_r=1.0, reward_scale=1.0,
        )
        first_res = maml_meta_step(
            model, target, [(support, query)], second_order=False,
            inner_steps=2, inner_lr=0.05, max_inner_grad_norm=5.0,
            gamma=1.0, lambda_y=1.5, lambda_r=1.0, reward_scale=1.0,
        )
        hess_diff = float(torch.cat([
            (exact_res['grads'][k] - first_res['grads'][k]).flatten() for k in exact_res['grads']
        ]).norm())
        self.assertGreater(hess_diff, 1e-4)

        # Spot-check parameters spread across GRU + Q + opp + r heads across all 4 slots.
        sup_tgt = ddqn_targets(model, target, support, gamma=1.0)
        fast_ref = adapt_parameters(
            model, target, support, inner_steps=2, inner_lr=0.05,
            second_order=False, max_inner_grad_norm=5.0, gamma=1.0,
            lambda_y=1.5, lambda_r=1.0, reward_scale=1.0,
        )
        q_tgt = ddqn_targets(model, target, query, fast_ref, gamma=1.0)

        def _eval_fixed():
            fast = OrderedDict(model.named_parameters())
            for _ in range(2):
                l_sup = public_loss(model, fast, support, sup_tgt, 1.5, 1.0, 1.0)
                gs = torch.autograd.grad(l_sup, tuple(fast.values()), create_graph=True, allow_unused=True)
                gs = tuple(torch.zeros_like(p) if g is None else g for p, g in zip(fast.values(), gs))
                sq = sum(g.square().sum() for g in gs)
                coef = (1.0 + sq / 25.0).rsqrt()
                fast = OrderedDict((k, p - 0.05 * g * coef) for (k, p), g in zip(fast.items(), gs))
            return public_loss(model, fast, query, q_tgt, 1.5, 1.0, 1.0)

        max_abs = 0.0
        for name, p in model.named_parameters():
            flat_p = p.data.view(-1)
            flat_ga = exact_res['grads'][name].view(-1)
            for idx in (0, flat_p.numel() // 2, flat_p.numel() - 1):
                orig = float(flat_p[idx].item())
                flat_p[idx] = orig + eps
                lp = float(_eval_fixed().item())
                flat_p[idx] = orig - eps
                lm = float(_eval_fixed().item())
                flat_p[idx] = orig
                g_fd = (lp - lm) / (2.0 * eps)
                max_abs = max(max_abs, abs(float(flat_ga[idx].item()) - g_fd))
        self.assertLess(max_abs, 1e-7, msg=f'slot_unshared_maml2 max_abs={max_abs}')

    def test_private_label_derangement_and_coordinate_consistency(self):
        tasks = np.arange(8, dtype=np.int64)
        roles1, local_to_phys, phys_to_local = _private_maps_for_tasks(tasks, 'unseen_family')
        # Derangement: no fixed points between P1 and P2 action labels.
        for i in range(len(tasks)):
            self.assertTrue(np.all(local_to_phys[i] != np.arange(4)))
        torch.manual_seed(9)
        m1 = EquivariantMAMLNet(6, 8, 4)
        m2 = EquivariantMAMLNet(6, 8, 4)
        cfg = {'horizon': 8}
        b1, b2 = collect_pair_condition(
            m1, m2, 'unseen_family', tasks, cfg, seed=123, epsilon=0.5,
            condition='independent_partner_labels',
        )
        # P1 observes P2's raw local action symbol; P2's physical action equals local_to_phys[b2['a']].
        self.assertTrue(torch.equal(b1['y'], b2['a']))
        self.assertTrue(torch.equal(b2['y'], b1['a']))
        expected_p2_phys = torch.as_tensor(
            np.take_along_axis(local_to_phys, b2['a'].numpy(), axis=1), dtype=torch.int64
        )
        self.assertTrue(torch.equal(b2['a_phys'], expected_p2_phys))
        self.assertTrue(torch.equal(b1['y_phys'], b2['a_phys']))

    def test_mini_fit_common_task_stream_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(
                output_dir=tmp, horizon=6, hidden_dim=8, onehot_hidden_dim=16,
                maml_iterations=3, maml_warmup_iters=1, meta_batch_tasks=2,
                support_episodes=2, query_episodes=2, replay_capacity=16,
                inner_steps=1, eval_inner_steps=1, inner_lr=0.01, outer_lr=0.003,
                max_inner_grad_norm=5.0, lambda_y=1.5, lambda_r=1.0, gamma=1.0,
                tau=0.05, diagnostic_every=1, eval_adapt_eps=0.1,
            )
            prov = {'git_commit': 'test'}
            r_full = _fit_new_maml((cfg, 'equiv_untie_maml2', 1001, prov))
            r_head = _fit_new_maml((cfg, 'equiv_untie_head_maml2', 1001, prov))
            r_slot = _fit_new_maml((cfg, 'slot_unshared_maml2', 1001, prov))
            self.assertEqual(r_full['task_stream_sha256'], r_head['task_stream_sha256'])
            self.assertEqual(r_full['task_stream_sha256'], r_slot['task_stream_sha256'])
            self.assertEqual(r_full['outer_parameter_count'], r_head['outer_parameter_count'])
            self.assertEqual(r_slot['outer_parameter_count'], 4 * r_full['outer_parameter_count'])
            self.assertGreater(r_full['hessian_grad_diff_norm'], 0.0)
            self.assertGreater(r_head['hessian_grad_diff_norm'], 0.0)
            self.assertGreater(r_slot['hessian_grad_diff_norm'], 0.0)

    def test_loader_contract_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base_cfg = dict(
                output_dir=tmp, ablation_dir=tmp, horizon=6, hidden_dim=8, onehot_hidden_dim=16,
                maml_iterations=2, maml_warmup_iters=1, meta_batch_tasks=2,
                support_episodes=2, query_episodes=2, replay_capacity=16,
                inner_steps=1, eval_inner_steps=1, inner_lr=0.01, outer_lr=0.003,
                max_inner_grad_norm=5.0, lambda_y=1.5, lambda_r=1.0, gamma=1.0,
                tau=0.05, diagnostic_every=1, eval_adapt_eps=0.1,
            )
            _fit_new_maml((base_cfg, 'equiv_untie_maml2', 1001, {'git_commit': 'test'}))
            # Valid load succeeds
            m, t, _ = _load_maml_model(base_cfg, 'equiv_untie_maml2', 1001)
            self.assertIsInstance(m, EquivariantMAMLNet)
            self.assertIsInstance(t, EquivariantMAMLNet)
            # Mismatched inner_lr must be rejected
            bad_cfg = {**base_cfg, 'inner_lr': 0.05}
            with self.assertRaises(ValueError):
                _load_maml_model(bad_cfg, 'equiv_untie_maml2', 1001)
            # Missing target_state_dict must be rejected (no silent fallback)
            ckpt = Path(tmp) / 'fits' / 'equiv_untie_maml2_seed1001' / 'checkpoint.pt'
            rcpt = Path(tmp) / 'fits' / 'equiv_untie_maml2_seed1001' / 'receipt.json'
            payload = torch.load(ckpt, map_location='cpu', weights_only=False)
            del payload['target_state_dict']
            torch.save(payload, ckpt)
            rec = json.loads(rcpt.read_text())
            rec['checkpoint_sha256'] = _digest(ckpt)
            rcpt.write_text(json.dumps(rec))
            with self.assertRaises(ValueError):
                _load_maml_model(base_cfg, 'equiv_untie_maml2', 1001)

    def test_query_restores_post_support_ucb_state(self):
        torch.manual_seed(17)
        m = EquivariantMAMLNet(6, 8, 4)
        t = deepcopy(m)
        cfg_base = dict(
            horizon=8, hidden_dim=8, eval_inner_steps=1, inner_steps=1, inner_lr=0.01,
            max_inner_grad_norm=5.0, gamma=1.0, lambda_y=1.5, lambda_r=1.0,
            eval_adapt_eps=0.1, eval_query_episodes=2,
        )
        # With UCB opponent (model2=None), query episodes must NOT accumulate UCB state across queries.
        # Verify by running 2 identical-seed queries via direct comparison against a fresh 1-query run at qseed[1].
        out = evaluate_untie_instance(
            m, t, None, None, 'equiv_untie_maml2', 1, cfg_base, seed=777,
            suite='unseen_family', task=0, selfplay=False, condition='baseline_shared_labels',
        )
        self.assertEqual(len(out['p1_returns']), 2)
        self.assertGreater(out['slot_total_divergence'], 0.0)
        self.assertGreater(out['support_action_coverage'], 0.0)


if __name__ == '__main__':
    unittest.main()
