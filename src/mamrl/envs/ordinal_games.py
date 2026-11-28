"""Deterministic delayed-response ordinal games with exact payoffs."""
from fractions import Fraction as F
import numpy as np

FAMILIES = {
    'trust_ladder': tuple((t, l) for t in (1, 2, 3, 4) for l in (1, 2)),
    'grim_public_goods': ('match', 'gen', 'grim1', 'grim2', 'free', 'sucker'),
    'stag_escalation': tuple((c, m) for c in range(4) for m in (1, 2, 3)),
}

def initial_state(family):
    return (0, 0) if family == 'stag_escalation' else (-1 if family == 'grim_public_goods' else 0)

def output(family, typ, state):
    if family == 'trust_ladder':
        return int(typ[0] < 4 and state >= typ[1])
    if family == 'stag_escalation':
        return state[0]
    if state == -1:
        return 1
    if typ == 'match': return state
    if typ == 'gen': return min(3, state + 1)
    if typ.startswith('grim'): return 3 if state == 1 else 0
    return 0 if typ == 'free' else 2

def transition(family, typ, state, x):
    if family == 'trust_ladder':
        return min(typ[1], state + 1) if x >= typ[0] else 0
    if family == 'stag_escalation':
        level, k = state
        if x < level: return (x, 0)
        if x == level + 1 and x <= typ[0]:
            return (level + 1, 0) if k + 1 == typ[1] else (level, k + 1)
        return (level, 0)
    if typ.startswith('grim'):
        return int(state != 0 and x >= int(typ[-1]))
    return x

def rewards(family, x, y, prev_x=0):
    if family == 'trust_ladder':
        return (F(1, 5) if x == 0 else -F(x, 2)) + 2*y, F(3*prev_x, 2) - F(6*y, 5)
    if family == 'grim_public_goods':
        return F(-x + 4*y, 5), F(-y + 4*x, 5)
    u = (F(1, 5), F(4, 5), F(8, 5), F(13, 5))
    return (u[x] if x <= y else F(-2*x, 5)), (u[y] if y <= x else F(-2*y, 5))

class VectorizedOrdinalGameEnv:
    """Batch simulator using finite-state transition and reward lookup tables."""
    def __init__(self, family, batch_size, horizon=48, seed=0):
        if family not in FAMILIES: raise ValueError('unknown family')
        if batch_size < 1 or horizon < 1: raise ValueError('positive batch size and horizon required')
        self.family, self.batch_size, self.horizon = family, int(batch_size), int(horizon)
        self.rng = np.random.default_rng(seed)
        states = [(l,k) for l in range(4) for k in range(3)] if family == 'stag_escalation' else (list(range(-1,4)) if family == 'grim_public_goods' else list(range(3)))
        index = {s:i for i,s in enumerate(states)}
        self.initial_id = index[initial_state(family)]
        self.out = np.empty((len(FAMILIES[family]),len(states)), dtype=int)
        self.next = np.empty((len(FAMILIES[family]),len(states),4), dtype=int)
        for i, typ in enumerate(FAMILIES[family]):
            for j, state in enumerate(states):
                self.out[i,j] = output(family, typ, state)
                for x in range(4):
                    self.next[i,j,x] = index.get(transition(family, typ, state, x), self.initial_id)
        self.rf = np.empty((4,4,4)); self.ro = np.empty((4,4,4))
        for x in range(4):
            for y in range(4):
                for prev in range(4):
                    self.rf[x,y,prev], self.ro[x,y,prev] = map(float,rewards(family,x,y,prev))
        self.reset()

    def reset(self, type_ids=None):
        ids = self.rng.integers(len(FAMILIES[self.family]), size=self.batch_size) if type_ids is None else np.asarray(type_ids)
        if ids.shape != (self.batch_size,) or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= len(FAMILIES[self.family])): raise ValueError('invalid type_ids')
        self.type_ids = ids.copy()
        self.states = np.full(self.batch_size, self.initial_id, dtype=int)
        self.prev_x = np.zeros(self.batch_size, dtype=int)
        self.turn = 0
        return {'prev_self_action': self.prev_x.copy(), 'prev_opp_action': np.full(self.batch_size, -1), 'prev_self_reward': np.zeros(self.batch_size), 'is_start': np.ones(self.batch_size, dtype=bool), 'turn': np.zeros(self.batch_size, dtype=int)}

    def snapshot_partner_state(self):
        return (self.type_ids.copy(), self.states.copy(), self.prev_x.copy())

    def restore_partner_state(self, snapshot):
        ids, states, prev = snapshot
        if not np.array_equal(ids, self.type_ids) or np.shape(states) != (self.batch_size,) or np.shape(prev) != (self.batch_size,): raise ValueError('snapshot type mismatch')
        self.states, self.prev_x = np.asarray(states).copy(), np.asarray(prev).copy()

    def step(self, focal_actions, opp_actions=None):
        if self.turn >= self.horizon: raise ValueError('episode finished')
        x = np.asarray(focal_actions)
        if x.shape != (self.batch_size,) or not np.issubdtype(x.dtype, np.integer) or np.any((x < 0) | (x > 3)): raise ValueError('invalid focal actions')
        y = self.out[self.type_ids,self.states] if opp_actions is None else np.asarray(opp_actions)
        if y.shape != (self.batch_size,) or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y > 3)): raise ValueError('invalid opponent actions')
        rf, ro = self.rf[x,y,self.prev_x], self.ro[x,y,self.prev_x]
        self.states = self.next[self.type_ids,self.states,x]
        self.prev_x = x.copy(); self.turn += 1
        return {'prev_self_action': x.copy(), 'prev_opp_action': y.copy(), 'prev_self_reward': rf.copy(), 'is_start': np.zeros(self.batch_size, dtype=bool), 'turn': np.full(self.batch_size, self.turn)}, rf, ro, y.copy()
