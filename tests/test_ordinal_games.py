import unittest
from fractions import Fraction
import numpy as np
from mamrl.envs.ordinal_games import FAMILIES, VectorizedOrdinalGameEnv, initial_state, output, transition, rewards
from mamrl.eval.automaton_dp import AutomatonBayesDP

class OrdinalTest(unittest.TestCase):
    def test_exact_rollout_all_types(self):
        rng = np.random.default_rng(13)
        for family, types in FAMILIES.items():
            env = VectorizedOrdinalGameEnv(family, len(types))
            env.reset(np.arange(len(types)))
            states = [initial_state(family) for _ in types]
            prev = [0]*len(types)
            exact = [Fraction(0) for _ in types]; actual = np.zeros(len(types))
            for _ in range(48):
                actions = rng.integers(0,4,size=len(types))
                _, rf, ro, ys = env.step(actions)
                for i, typ in enumerate(types):
                    x = int(actions[i]); y = output(family, typ, states[i])
                    self.assertEqual(ys[i], y)
                    fr, other = rewards(family, x, y, prev[i])
                    self.assertAlmostEqual(ro[i], float(other))
                    exact[i] += fr; states[i] = transition(family, typ, states[i], x); prev[i] = x
                actual += rf
            np.testing.assert_allclose(actual, [float(v) for v in exact], rtol=0, atol=1e-9)

    def test_dp_policy_rollout_all_types(self):
        for family, types in FAMILIES.items():
            d = AutomatonBayesDP(family, 48)
            env = VectorizedOrdinalGameEnv(family, len(types))
            env.reset(np.arange(len(types)))
            beliefs = [d.initial for _ in types]
            exact = [Fraction(0) for _ in types]
            total = np.zeros(len(types))
            for t in range(48):
                actions = []
                for belief in beliefs:
                    q = d.q_values(belief, 48-t)
                    actions.append(q.index(max(q)))
                _, rf, _, ys = env.step(np.array(actions))
                for i, (a, y) in enumerate(zip(actions, ys)):
                    exact[i] += rewards(family, a, int(y))[0]
                    beliefs[i] = tuple(d.step(beliefs[i], a)[int(y)])
                total += rf
            np.testing.assert_allclose(total, [float(v) for v in exact], rtol=0, atol=1e-9)
            self.assertEqual(sum(exact, Fraction(0))/len(types), d.value(d.initial,48))

    def test_snapshot_and_override(self):
        for family in FAMILIES:
            env = VectorizedOrdinalGameEnv(family, 2)
            env.reset(np.array([0, 1]))
            env.step(np.array([2, 1]))
            snapshot = env.snapshot_partner_state()
            first = env.step(np.array([1, 2]), np.array([3, 0]))
            env.restore_partner_state(snapshot)
            second = env.step(np.array([1, 2]), np.array([3, 0]))
            for a, b in zip(first[1:], second[1:]): np.testing.assert_array_equal(a, b)

    def test_openings_and_voi(self):
        for horizon, action in [(4,0),(8,2),(16,3),(48,1)]:
            d=AutomatonBayesDP('trust_ladder',horizon); q=d.q_values()
            self.assertEqual(q.index(max(q)),action)
        for family in FAMILIES:
            d=AutomatonBayesDP(family,48); q=d.q_values()
            self.assertGreater(max(q),d.blind(d.initial,48))
            if family != 'trust_ladder': self.assertEqual(q.index(max(q)), {'grim_public_goods':2,'stag_escalation':1}[family])

    def test_restored(self):
        values=[]
        for family in ('trust_ladder','stag_escalation'):
            d=AutomatonBayesDP(family,48); r=AutomatonBayesDP(family,48,8)
            values.append(d.value(d.initial,48)-r.value(r.initial,48))
        self.assertGreater(values[1], values[0]); self.assertGreater(values[0], 0)

if __name__ == '__main__': unittest.main()
