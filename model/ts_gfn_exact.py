#Exact terminal-distribution diagnostic for a SMALL portfolio universe only.
#Enumerates every feasible state, then propagates each head's probability mass
#through the DAG. This is a correctness diagnostic
#No empirical-histogram sampling error, importance weights, or invented oracle labels.

import itertools
import numpy as np
import pandas as pd
import torch

from model.env import K, MAX_NAME, MAX_SECTOR
from model.reward import utility, log_reward


class ExactReference:
    def __init__(self, env, snapshot, cfg, max_states=50000):
        active = env.M.cpu().numpy().astype(bool)
        bound = (MAX_NAME + 1) ** int(active.sum()) * (K + 1)
        if bound > max_states:
            raise ValueError('Exact diagnostic is restricted to a small universe (normally <=5 tradable assets). '
                             'Use exact=False for the full portfolio experiment.')
        ranges = [range(MAX_NAME + 1) if ok else (0,) for ok in active]
        stocks = torch.tensor(list(itertools.product(*ranges)), dtype=torch.long)
        allowed = (stocks.sum(1) <= K) & ((stocks.float() @ env.onehot <= MAX_SECTOR).all(1))
        stocks = stocks[allowed]
        self.layers, self.masks, self.indices = [], [], []
        for t in range(K + 1):
            subset = stocks[stocks.sum(1) <= t]
            layer = torch.cat([subset, (t - subset.sum(1))[:, None]], dim=1)
            self.layers.append(layer)
        if sum(map(len, self.layers)) > max_states:
            raise ValueError('Too many exact states')
        for t in range(K):
            current, following = self.layers[t], self.layers[t + 1]
            index = {tuple(s): i for i, s in enumerate(following.tolist())}
            mask = env.mask(current)
            destinations = torch.zeros_like(current)
            for row, state in enumerate(current.tolist()):
                for action in torch.where(mask[row])[0].tolist():
                    child = state.copy()
                    child[action] += 1
                    destinations[row, action] = index[tuple(child)]
            self.masks.append(mask)
            self.indices.append(destinations)
        self.states = self.layers[-1]
        with torch.no_grad():
            self.utilities = utility(env.weights(self.states), snapshot,
                                     lam_cvar=cfg.lam_cvar, lam_hhi=cfg.lam_hhi).double()
            log_r = log_reward(self.utilities, cfg.beta)
            self.logZ = float(torch.logsumexp(log_r, dim=0))
            self.target = log_r.softmax(0)
            self.target_utility = float(self.target @ self.utilities)

    @torch.no_grad()
    def terminal_probabilities(self, policy):
        # Each column starts with total mass one. Mix only after complete trajectories.
        mass = torch.ones((1, policy.n_heads), dtype=torch.float64)
        for t, states in enumerate(self.layers[:-1]):
            x = torch.cat([states.float() / K, torch.full((len(states), 1), t / K)], dim=1)
            probs = policy(x).masked_fill(~self.masks[t][:, None, :], -torch.inf).double().softmax(-1)
            flows = (mass[:, :, None] * probs).permute(0, 2, 1).reshape(-1, policy.n_heads)
            next_mass = torch.zeros((len(self.layers[t + 1]), policy.n_heads), dtype=torch.float64)
            next_mass.index_add_(0, self.indices[t].flatten(), flows)
            mass = next_mass
        if not torch.allclose(mass.sum(0), torch.ones(policy.n_heads, dtype=torch.float64), atol=1e-9):
            raise AssertionError('Exact terminal probability mass is not normalized')
        return mass

    @torch.no_grad()
    def evaluate(self, policy):
        probabilities = self.terminal_probabilities(policy)
        mixture = probabilities.mean(dim=1)
        return {
            'exact_target_tv': float(.5 * (mixture - self.target).abs().sum()),
            'exact_head_tv_mean': float(.5 * (probabilities - self.target[:, None]).abs().sum(0).mean()),
            'exact_model_utility': float(mixture @ self.utilities),
            'exact_target_utility': self.target_utility,
            'exact_logz_abs_error': abs(float(policy.logZ.detach()) - self.logZ),
        }

    def table(self, tickers):
        result = pd.DataFrame(self.states.numpy(), columns=list(tickers) + ['Cash'])
        result['target_probability'] = self.target.numpy()
        result['utility'] = self.utilities.numpy()
        return result


class SmallSyntheticData:
    #Deterministic, three-asset unit-test environment; NOT actual market data.

    #With 15% caps, at least 55% cash is unavoidable here. This small
    #state space exists only to test correctness against an exactly known target.
    
    horizon = 20
    tickers = ['SYNTH_A', 'SYNTH_B', 'SYNTH_C']
    sectors = ['sector_A', 'sector_B', 'sector_C']

    def snapshot(self, date):
        rng = np.random.default_rng(42)
        x = np.zeros((3, 60, 16), dtype=np.float32)
        x[:, :, 0] = rng.normal(0, .01, (3, 60))
        return {'M': np.ones(3, dtype=bool),
                'X': x, 'Sigma': np.eye(3, dtype=np.float32) * .04,
                'fwd': np.array([.03, -.02, .08], dtype=np.float32), 'rf': .04}
