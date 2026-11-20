# portfolio env and reward for the gflownet library (alexhernandezgarcia/gflownet)
# same rules as model/env.py and model/reward.py, but one state at a time like the library wants

from gflownet.envs.base import GFlowNetEnv
from gflownet.proxy.base import Proxy
from gflownet.utils.common import tfloat

from model.env import K, MAX_NAME, MAX_SECTOR
from model.reward import utility
from pipeline.loader import EnergyData


class Portfolio(GFlowNetEnv):
    # state = list with the parcels of each asset, last one is cash
    # action (i,) adds one parcel to asset i, after K parcels the only action is eos

    def __init__(self, sectors, tradable, **kwargs):
        self.N = len(sectors)
        self.sectors = list(sectors)
        self.tradable = [bool(m) for m in tradable]
        self.source = [0] * (self.N + 1)
        self.eos = (-1,)
        super().__init__(**kwargs)

    def get_action_space(self):
        return [(i,) for i in range(self.N + 1)] + [self.eos]

    def get_mask_invalid_actions_forward(self, state=None, done=None):
        # True means the action is not allowed
        state = self._get_state(state)
        done = self._get_done(done)
        if done:
            return [True] * self.action_space_dim
        if sum(state) == K:
            return [True] * (self.N + 1) + [False]
        per_sector = {}
        for i in range(self.N):
            per_sector[self.sectors[i]] = per_sector.get(self.sectors[i], 0) + state[i]
        mask = []
        for i in range(self.N):
            ok = self.tradable[i] and state[i] < MAX_NAME and per_sector[self.sectors[i]] < MAX_SECTOR
            mask.append(not ok)
        return mask + [False, True]  # cash always ok, eos only at the end

    def get_parents(self, state=None, done=None, action=None):
        state = self._get_state(state)
        done = self._get_done(done)
        if done:
            return [state], [self.eos]
        parents, actions = [], []
        for i in range(self.N + 1):
            if state[i] > 0:
                parent = state.copy()
                parent[i] -= 1
                parents.append(parent)
                actions.append((i,))
        return parents, actions

    def step(self, action, skip_mask_check=False):
        do_step, self.state, action = self._pre_step(action, skip_mask_check=skip_mask_check or self.skip_mask_check)
        if not do_step:
            return self.state, action, False
        full = sum(self.state) == K
        if action == self.eos:
            if not full:
                return self.state, action, False
            self.done = True
        else:
            if full:
                return self.state, action, False
            self.state = self.state.copy()
            self.state[action[0]] += 1
        self.n_actions += 1
        return self.state, action, True

    def _get_max_trajectory_length(self):
        return K + 1

    def state2readable(self, state=None):
        return " ".join(str(x) for x in self._get_state(state))

    def readable2state(self, readable):
        return [int(x) for x in readable.split()]

    def states2policy(self, states):
        return tfloat(states, device=self.device, float_type=self.float) / K

    def states2proxy(self, states):
        # weights
        return tfloat(states, device=self.device, float_type=self.float) / K


class PortfolioProxy(Proxy):
    # proxy = U clipped to [-5, 5], with reward_function exponential R = exp(beta * proxy)

    def __init__(self, date="2024-06-28", horizon=20, lam_cvar=20.0, lam_hhi=10.0, **kwargs):
        super().__init__(**kwargs)
        self.snap = EnergyData(horizon=horizon).snapshot(date)
        self.horizon = horizon
        self.lam_cvar = lam_cvar
        self.lam_hhi = lam_hhi

    def __call__(self, states):
        w = tfloat(states, device=self.device, float_type=self.float)
        u = utility(w, self.snap, self.horizon, lam_cvar=self.lam_cvar, lam_hhi=self.lam_hhi)
        return u.clamp(-5.0, 5.0).to(self.float)
