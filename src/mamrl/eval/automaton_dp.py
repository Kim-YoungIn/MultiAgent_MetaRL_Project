"""Exact finite-horizon Bayes and open-loop automaton planning."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from mamrl.envs.ordinal_games import FAMILIES, initial_state, output, transition, rewards

class AutomatonBayesDP:
    def __init__(self, family, horizon, reset_at=None):
        self.family, self.horizon, self.reset_at = family, horizon, reset_at
        self.nodes = 0
        self.types = FAMILIES[family]
        self.initial = tuple((i, initial_state(family)) for i in range(len(self.types)))
        if horizon < 1: raise ValueError('positive horizon required')

    def step(self, belief, action):
        groups = defaultdict(list)
        for i, s in belief:
            y = output(self.family, self.types[i], s)
            groups[y].append((i, transition(self.family, self.types[i], s, action)))
        return groups

    def reset(self, belief, elapsed):
        return tuple((i, initial_state(self.family)) for i, _ in belief) if elapsed == self.reset_at else belief

    def q_values(self, belief=None, rem=None, greedy=False):
        belief = self.initial if belief is None else belief
        rem = self.horizon if rem is None else rem
        belief = self.reset(belief, self.horizon - rem)
        vals = []
        for a in range(4):
            value = F(0)
            for y, sub in self.step(belief, a).items():
                sub = tuple(sub)
                continuation = (self.greedy_value if greedy else self.value)(sub, rem-1) if rem > 1 else F(0)
                value += F(len(sub), len(belief)) * (rewards(self.family, a, y)[0] + continuation)
            vals.append(value)
        return vals

    @lru_cache(None)
    def value(self, belief, rem):
        self.nodes += 1
        return max(self.q_values(belief, rem)) if rem else F(0)

    @lru_cache(None)
    def greedy_value(self, belief, rem):
        if not rem: return F(0)
        belief = self.reset(belief, self.horizon - rem)
        immediate = [sum((rewards(self.family, a, output(self.family, self.types[i], s))[0] for i,s in belief), F(0))/len(belief) for a in range(4)]
        action = immediate.index(max(immediate))
        return sum((F(len(sub), len(belief)) * (rewards(self.family, action, y)[0] + self.greedy_value(tuple(sub), rem-1)) for y, sub in self.step(belief, action).items()), F(0))

    @lru_cache(None)
    def blind(self, states, rem):
        if not rem: return F(0)
        states = self.reset(states, self.horizon-rem)
        return max(sum((rewards(self.family, a, output(self.family, self.types[i], s))[0] for i,s in states), F(0))/len(states) + self.blind(tuple((i, transition(self.family, self.types[i], s, a)) for i,s in states), rem-1) for a in range(4))

    def type_gains(self):
        # Gain for each type under the selected Bayes and blind policies.
        states, rem, sequence = self.initial, self.horizon, []
        while rem:
            vals = []
            for a in range(4):
                nxt = tuple((i, transition(self.family, self.types[i], st, a)) for i, st in states)
                vals.append(sum((rewards(self.family, a, output(self.family, self.types[i], st))[0] for i,st in states), F(0))/len(states) + self.blind(nxt, rem-1))
            a = vals.index(max(vals)); sequence.append(a)
            states = tuple((i, transition(self.family, self.types[i], st, a)) for i,st in states); rem -= 1
        gains = []
        for i in range(len(self.types)):
            belief, state, bstate, bv, ov = self.initial, initial_state(self.family), initial_state(self.family), F(0), F(0)
            for t, ba in enumerate(sequence):
                q = self.q_values(belief, self.horizon-t); a = q.index(max(q))
                y = output(self.family, self.types[i], state)
                bv += rewards(self.family, a, y)[0]
                ov += rewards(self.family, ba, output(self.family, self.types[i], bstate))[0]
                belief = tuple(self.step(belief, a)[y])
                state = transition(self.family, self.types[i], state, a)
                bstate = transition(self.family, self.types[i], bstate, ba)
            gains.append(bv-ov)
        return {'count': sum(v > 0 for v in gains), 'total': len(gains), 'definition': 'selected Bayes policy return minus selected optimal blind policy return per type', 'gains': gains}

    def results(self):
        q = self.q_values(); value = max(q)
        g = self.q_values(rem=1); ga = g.index(max(g)); best = q.index(value)
        blind = self.blind(self.initial, self.horizon)
        clair = sum((self.value((pair,), self.horizon) for pair in self.initial), F(0))/len(self.initial)
        return {'bayes_optimal': value, 'greedy_myopic': self.greedy_value(self.initial, self.horizon), 'best_blind_open_loop': blind, 'clairvoyant': clair, 'voi': value-blind, 'optimal_opening': best, 'greedy_opening': ga, 'must_change_opening': q[ga] < value, 'opening_margin': value-q[ga], 'belief_node_count': self.nodes, 'types_with_positive_voi': self.type_gains()}


def generate_report():
    import json, subprocess
    def encode(x):
        if isinstance(x, F): return str(x)
        if isinstance(x, dict): return {k: encode(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [encode(v) for v in x]
        return x
    report = {'config': {'families': list(FAMILIES), 'horizons': [4,8,16,48], 'reset_after_turn': [4,8], 'seed': None, 'arithmetic': 'exact Fraction', 'tie_break': 'smallest action'}, 'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(), 'results': {}}
    for family in FAMILIES:
        report['results'][family] = {}
        for horizon in (4,8,16,48):
            solver = AutomatonBayesDP(family,horizon)
            result = solver.results()
            if horizon == 48:
                result['continuous_minus_restored'] = {str(k): result['bayes_optimal'] - AutomatonBayesDP(family,horizon,k).value(solver.initial,horizon) for k in (4,8)}
            report['results'][family][str(horizon)] = encode(result)
    with open('results/gate0_ordinal_games.json','w') as f: json.dump(report,f,indent=2); f.write('\n')
    return report

if __name__ == '__main__': generate_report()
