"""Unit tests for Compact 6-Action 3-Layer Sequential Stage-Lock Environment & Gate-0 Exact DP."""

from __future__ import annotations

import unittest
import numpy as np

from mamrl.envs.stage_lock import (
    SL_ACT_P,
    SL_ACT_S,
    SL_FULL_KEY_MASK,
    SL_N_ACTIONS,
    SL_N_KEYS,
    SL_N_STAGES,
    ExactStageLockDP,
    VectorizedStageLockEnv,
    run_sl_gate0_report,
)


class TestStageLockEnv(unittest.TestCase):
    def test_gate0_horizon_dependent_optimal_depth(self) -> None:
        report = run_sl_gate0_report((4, 8, 16, 24, 48))
        # Exact horizon-dependent barrier climbing: Tier 0 -> Tier 1 -> Tier 2 -> Tier 3
        self.assertEqual(report["T=4"]["optimal_barrier_tier"], 0)
        self.assertEqual(report["T=8"]["optimal_barrier_tier"], 1)
        self.assertEqual(report["T=16"]["optimal_barrier_tier"], 2)
        self.assertEqual(report["T=48"]["optimal_barrier_tier"], 3)
        self.assertEqual(report["T=48"]["optimal_opening"], "P")
        self.assertTrue(report["T=48"]["must_change_opening"])
        self.assertGreater(report["T=48"]["opening_margin_over_S"], 0.0)
        self.assertGreater(report["T=48"]["tier3_over_tier2_gain"], 20.0)
        self.assertGreater(report["T=48"]["tier2_over_tier1_gain"], 20.0)

    def test_exact_dp_matches_vectorized_simulator_over_all_64_key_tuples(self) -> None:
        horizon = 48
        dp = ExactStageLockDP(max_tier=3)
        expected_v = float(dp.value(horizon, 0, 0, SL_ACT_S, SL_FULL_KEY_MASK))

        all_keys = np.array(
            [[k0, k1, k2] for k0 in range(SL_N_KEYS) for k1 in range(SL_N_KEYS) for k2 in range(SL_N_KEYS)],
            dtype=np.int64,
        )
        b = all_keys.shape[0]
        self.assertEqual(b, 64)

        env = VectorizedStageLockEnv(batch_size=b, horizon=horizon, seed=0)
        obs = env.reset(keys=all_keys)
        masks = np.full(b, SL_FULL_KEY_MASK, dtype=np.int64)
        stages = np.zeros(b, dtype=np.int64)
        unlocked = np.zeros(b, dtype=np.int64)
        tot_r = np.zeros(b, dtype=np.float64)

        for t in range(horizon):
            q_prev = obs["prev_self_action"].copy()
            acts = np.array(
                [dp.optimal_action(horizon - t, int(stages[i]), int(unlocked[i]), int(q_prev[i]), int(masks[i])) for i in range(b)],
                dtype=np.int64,
            )
            obs, rf, _ro, y = env.step(acts)
            tot_r += rf
            for i in range(b):
                ai, qi, yi = int(acts[i]), int(q_prev[i]), int(y[i])
                # Public belief update
                new_m = 0
                for k in range(SL_N_KEYS):
                    if ((int(masks[i]) >> k) & 1) and dp._f_table[k][qi] == yi:
                        new_m |= 1 << k
                if ai == SL_ACT_P and unlocked[i] == 1 and stages[i] < SL_N_STAGES - 1:
                    stages[i] += 1
                    unlocked[i] = 0
                    masks[i] = SL_FULL_KEY_MASK
                else:
                    if ai >= 2 and qi == ai and yi == 1:
                        unlocked[i] = 1
                    masks[i] = new_m

        self.assertAlmostEqual(float(np.mean(tot_r)), expected_v, places=9)
        self.assertTrue(np.all(env.stage == 2))

    def test_zero_passive_leakage_on_safe_action(self) -> None:
        env = VectorizedStageLockEnv(batch_size=64, horizon=10, seed=1)
        env.reset()
        for _ in range(5):
            obs, rf, _ro, y = env.step(np.full(64, SL_ACT_S, dtype=np.int64))
            self.assertTrue(np.all(y == 0))
            self.assertTrue(np.allclose(rf, 0.2))

    def test_strict_masking_boundary_and_pbvi_exact_d0(self) -> None:
        from mamrl.study_exp4b_compact import encode_public_obs
        from mamrl.study_diagnostics_v3 import CorruptedR3PBVISolver

        obs = {
            "prev_self_action": np.array([1, 2], dtype=np.int64),
            "prev_opp_action": np.array([3, 1], dtype=np.int64),
            "prev_self_reward": np.array([1.5, -0.6], dtype=np.float64),
            "is_start": np.array([False, False], dtype=np.bool_),
        }
        # At step_t == mask_k (8), feedback must STILL be strictly masked (step_t > mask_k)
        x_at_k = encode_public_obs(obs, n_actions=6, n_symbols=5, r_scale=2.5, horizon=48, step_t=8, variant="rl2_masked", mask_k=8)
        self.assertTrue(np.all(x_at_k[:, 6:12] == 0.0))
        x_after_k = encode_public_obs(obs, n_actions=6, n_symbols=5, r_scale=2.5, horizon=48, step_t=9, variant="rl2_masked", mask_k=8)
        self.assertGreater(float(np.sum(np.abs(x_after_k[:, 6:12]))), 0.0)

        # CorruptedR3PBVISolver at d=0.0 must match exact rational 17.575
        solver = CorruptedR3PBVISolver(noise_d=0.0, horizon=24, n_beliefs=64, seed=0)
        v0 = solver.value(24, 0, np.full(4, 0.25, dtype=np.float64))
        self.assertAlmostEqual(v0, 17.575, places=6)

    def test_recurrent_double_dqn_targets_preserve_turn0_history(self) -> None:
        import torch
        from mamrl.study_exp4b_compact import AuxDiscoveryQNet, compute_recurrent_double_dqn_targets

        torch.manual_seed(0)
        qnet = AuxDiscoveryQNet(obs_dim=14, hidden_dim=16, n_actions=6, n_symbols=5, r_scale=2.5)
        tnet = AuxDiscoveryQNet(obs_dim=14, hidden_dim=16, n_actions=6, n_symbols=5, r_scale=2.5)
        tx = torch.randn(4, 8, 14)
        tr = torch.randn(4, 8)

        q_all, _ = qnet(tx)
        targets = compute_recurrent_double_dqn_targets(q_all, tnet, tx, tr, gamma=0.99)
        # Verify exact match with step-by-step full-history unroll of tnet
        with torch.no_grad():
            h = torch.zeros(1, 4, 16)
            step_qs = []
            for t in range(8):
                qt, h = tnet.step(tx[:, t : t + 1, :], h)
                step_qs.append(qt)
            q_target_step = torch.stack(step_qs, dim=1)
            next_a = torch.argmax(q_all[:, 1:, :], dim=-1, keepdim=True)
            expected = tr.clone()
            expected[:, :-1] = tr[:, :-1] + 0.99 * q_target_step[:, 1:, :].gather(-1, next_a).squeeze(-1)
        self.assertTrue(torch.allclose(targets, expected, atol=1e-6))


class TestStageLockBehavioralMetrics(unittest.TestCase):
    """TASK-010: shared public-trajectory behavioral decomposition + seed-level t-CI."""

    @staticmethod
    def _scripted(keys: list[int], acts: list[int]) -> dict:
        from mamrl.study_exp4b_compact import compute_stage_lock_behavior

        env = VectorizedStageLockEnv(batch_size=1, horizon=len(acts), seed=0)
        env.reset(keys=np.array([keys], dtype=np.int64))
        ys, rfs = [], []
        for a in acts:
            _o, rf, _ro, y = env.step(np.array([a], dtype=np.int64))
            ys.append(int(y[0]))
            rfs.append(float(rf[0]))
        out = compute_stage_lock_behavior(np.array([acts]), np.array([ys]), np.array([rfs]))
        return {k: float(v[0]) for k, v in out.items()}

    def test_bayes_optimal_behavior_is_exact(self) -> None:
        from mamrl.study_exp4b_compact import SL_BEHAVIOR_KEYS, _agg_behavior, _eval_stage_lock_baseline

        ev = _eval_stage_lock_baseline("bayes_optimal", horizon=48, n_eval=64, seed=0)
        for k in SL_BEHAVIOR_KEYS:
            self.assertIn(k, ev)
        self.assertAlmostEqual(float(np.mean(ev["reach_stage2_unlock"])), 1.0)
        g = lambda k: _agg_behavior([ev], k)  # noqa: E731
        self.assertAlmostEqual(g("p_before_exploit_rate"), 1.0)
        self.assertAlmostEqual(g("p_before_exploit_rate_s0"), 1.0)
        self.assertAlmostEqual(g("repeat_trial_discovery_rate"), 0.0)
        self.assertAlmostEqual(g("post_unlock_dwell"), 0.0)
        self.assertAlmostEqual(g("time_to_first_probe"), 0.0)
        # Trajectory P,S,A,A | P,S,A,A | P,S,A...: ID after 2 / 1 / 1 completed turns; unlock offsets 3 / 2 / 2
        self.assertAlmostEqual(g("time_to_id"), 4.0 / 3.0, places=9)
        self.assertAlmostEqual(g("time_to_unlock"), 7.0 / 3.0, places=9)
        # Only the 3 intentional first-entry confirmation arms miss (3 of 42 exploit turns); none are wrong post-ID
        self.assertAlmostEqual(g("wrong_exploit_rate"), 0.0)
        self.assertAlmostEqual(g("miss_rate_total"), 3.0 / 42.0, places=9)
        self.assertAlmostEqual(g("n_unintended_miss"), 0.0)
        self.assertEqual(g("re_explore_latency"), -1.0)  # undefined (NaN per-episode) -> -1 at aggregation
        self.assertAlmostEqual(g("rep_explore"), 0.0)
        # Per-episode exactness on every one of the 64 balanced key tuples
        self.assertTrue(np.allclose(ev["time_to_id"], 4.0 / 3.0))
        self.assertTrue(np.all(ev["reach_stage2_unlock"] == 1.0))

    def test_unprivileged_baselines_behavior_sane(self) -> None:
        from mamrl.study_exp4b_compact import _agg_behavior, _eval_stage_lock_baseline

        for method in ("arm_ucb", "greedy"):
            ev = _eval_stage_lock_baseline(method, horizon=48, n_eval=64, seed=0)
            g = lambda k: _agg_behavior([ev], k)  # noqa: E731
            self.assertEqual(float(np.mean(ev["reach_stage2_unlock"])), 0.0, msg=method)
            self.assertEqual(float(np.mean(ev["reach_stage0_unlock"])), 0.0, msg=method)
            # Never unlocks -> unlock-conditioned metrics are undefined (-1); every exploit turn is a miss
            self.assertEqual(g("time_to_unlock"), -1.0, msg=method)
            self.assertEqual(g("repeat_trial_discovery_rate"), -1.0, msg=method)
            self.assertEqual(g("post_unlock_dwell"), -1.0, msg=method)
            self.assertAlmostEqual(g("miss_rate_total"), 1.0, msg=method)
            self.assertLess(g("p_before_exploit_rate"), 0.5, msg=method)  # far below bayes_optimal (1.0)
            self.assertGreater(g("wrong_exploit_rate"), 0.5, msg=method)  # keeps playing known-wrong arms
            for k in ("p_before_exploit_rate", "wrong_exploit_rate", "rep_explore", "rep_exploit"):
                self.assertTrue(0.0 <= g(k) <= 1.0, msg=f"{method}:{k}")

    def test_scripted_brute_force_arm_repeat_then_cross(self) -> None:
        # keys (2,0,0); A0 A0 A1 A1 A2 A2 A2 | P (cross) | A3 (stage-1 miss) A2 (known-wrong post-ID, key_1=0)
        acts = [2, 2, 3, 3, 4, 4, 4, 1, 5, 4]
        m = self._scripted([2, 0, 0], acts)
        self.assertAlmostEqual(m["p_before_exploit_rate_s0"], 0.0)  # brute force, no probe before first arm
        self.assertAlmostEqual(m["p_before_exploit_rate"], 0.5)  # stage 1 credited by the crossing probe
        self.assertAlmostEqual(m["repeat_trial_discovery_rate"], 1.0)  # stage-0 unlocked with no probe
        self.assertAlmostEqual(m["time_to_unlock"], 5.0)
        self.assertAlmostEqual(m["time_to_id"], 3.5)  # stage 0: 6 completed turns, stage 1: 1
        self.assertAlmostEqual(m["post_unlock_dwell"], 1.0)  # one extra exploit turn before crossing
        self.assertAlmostEqual(m["wrong_exploit_rate"], 0.5)  # t=6 correct arm, t=9 wrong arm post-ID
        self.assertAlmostEqual(m["miss_rate_total"], 7.0 / 9.0)
        self.assertAlmostEqual(m["n_unintended_miss"], 6.0)
        self.assertAlmostEqual(m["re_explore_latency"], 5.0)  # misses at t=0..4 -> next P at t=7: (7+6+5+4+3)/5
        self.assertAlmostEqual(m["rep_explore"], 0.5)
        self.assertAlmostEqual(m["rep_exploit"], 1.0 / 3.0)

    def test_undefined_metrics_are_nan_for_safe_only_policy(self) -> None:
        m = self._scripted([1, 2, 3], [SL_ACT_S] * 12)
        for k in (
            "p_before_exploit_rate",
            "repeat_trial_discovery_rate",
            "time_to_first_probe",
            "time_to_id",
            "time_to_unlock",
            "post_unlock_dwell",
            "wrong_exploit_rate",
            "miss_rate_total",
            "re_explore_latency",
        ):
            self.assertTrue(np.isnan(m[k]), msg=k)
        self.assertEqual(m["n_unintended_miss"], 0.0)

    def test_neural_and_baseline_evaluators_share_behavior_schema(self) -> None:
        import torch
        from mamrl.study_exp4b_compact import SL_BEHAVIOR_KEYS, AuxDiscoveryQNet, _eval_stage_lock_baseline, _eval_stage_lock_model

        torch.manual_seed(0)
        qnet = AuxDiscoveryQNet(obs_dim=14, hidden_dim=8, n_actions=6, n_symbols=5, r_scale=2.5)
        ev_m = _eval_stage_lock_model(qnet, variant="rl2", mask_k=8, horizon=12, n_eval=64, seed=3)
        ev_b = _eval_stage_lock_baseline("greedy", horizon=12, n_eval=64, seed=3)
        for k in SL_BEHAVIOR_KEYS:
            self.assertEqual(ev_m[k].shape, (64,), msg=k)
            self.assertEqual(ev_b[k].shape, (64,), msg=k)

    def test_seed_level_t_ci_and_verdict_columns(self) -> None:
        from mamrl.study_exp4b_compact import _verdict_with_floor_guard, seed_t_ci95

        d = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # mean 3, sd sqrt(2.5), df=4 -> t=2.776445
        lo, hi = seed_t_ci95(d)
        half = 2.776445 * np.sqrt(2.5) / np.sqrt(5.0)
        self.assertAlmostEqual(lo, 3.0 - half, places=6)
        self.assertAlmostEqual(hi, 3.0 + half, places=6)
        # Normal fallback for n_seeds > 30
        d31 = np.arange(31, dtype=np.float64)
        lo31, hi31 = seed_t_ci95(d31)
        self.assertAlmostEqual(hi31 - 15.0, 1.959964 * float(np.std(d31, ddof=1)) / np.sqrt(31.0), places=6)
        self.assertTrue(all(np.isnan(x) for x in seed_t_ci95(np.array([1.0]))))

        rng = np.random.default_rng(0)
        b = rng.normal(0.0, 1.0, size=(5, 32))
        a = b + 1.0 + rng.normal(0.0, 0.1, size=(5, 32))
        c = _verdict_with_floor_guard(a, b, floor_val=None, n_boot=200, delta=0.3, seed=1)
        for k in ("seed_t_ci95_lo", "seed_t_ci95_hi", "seeds_positive", "seeds_negative", "verdict"):
            self.assertIn(k, c)
        self.assertEqual(c["seeds_positive"], 5)
        self.assertLess(c["seed_t_ci95_lo"], c["seed_t_ci95_hi"])
        self.assertGreater(c["seed_t_ci95_lo"], 0.0)


if __name__ == "__main__":
    unittest.main()
