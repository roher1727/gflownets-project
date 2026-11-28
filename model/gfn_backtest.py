# trains a small gflownet on each rebalance date with only past data and compares it with the benchmarks
# python -m model.gfn_backtest

import sys

import numpy as np
import pandas as pd
import torch

from model.benchmarks import backtest, summary
import model.env as E
from model.env import PortfolioEnv
from model.reward import log_reward, utility
from pipeline.loader import EnergyData

BETA = 8.0
STEPS = 1000
BATCH = 64
SAMPLES = 1000


def past_snap(s, horizon):
    # same snapshot but fwd is the mean of the last 60 days, so the reward does not see the future
    s = dict(s)
    s["fwd"] = s["X"][:, :, 0].mean(axis=1) * horizon
    return s


def sample(env, policy, batch):
    state = env.reset(batch)
    log_pf = torch.zeros(batch)
    log_pb = torch.zeros(batch)
    for t in range(E.K):
        x = torch.cat([state.float() / E.K, torch.full((batch, 1), t / E.K)], dim=1)
        logits = policy(x).masked_fill(~env.mask(state), -float("inf"))
        logp = torch.log_softmax(logits, dim=1)
        action = torch.multinomial(logp.exp(), 1).squeeze(1)
        log_pf = log_pf + logp[torch.arange(batch), action]
        state = env.step(state, action)
        log_pb = log_pb + env.log_pb(state)
    return state, log_pf, log_pb


def train_gfn(s, sectors, horizon):
    # tb on one date, the reward only uses the past
    torch.manual_seed(0)
    s = past_snap(s, horizon)
    env = PortfolioEnv(sectors, s["M"])
    n = env.N
    policy = torch.nn.Sequential(
        torch.nn.Linear(n + 2, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, n + 1),
    )
    logZ = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([{"params": policy.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])
    for it in range(STEPS):
        state, log_pf, log_pb = sample(env, policy, BATCH)
        logR = log_reward(utility(env.weights(state), s, horizon), BETA)
        loss = ((logZ + log_pf - logR - log_pb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        state = sample(env, policy, SAMPLES)[0]
        w = env.weights(state)
        u = utility(w, s, horizon)
    # mean of the samples (still inside the caps) and the sample with the best past utility
    return w.mean(dim=0).numpy(), w[u.argmax()].numpy()


if __name__ == "__main__":
    # python -m model.gfn_backtest 20 (or 5), and the number of parcels at the end (default 20)
    horizon = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    if len(sys.argv) > 2:
        # smaller parcels but the same 15% per name and 40% per sector
        E.K = int(sys.argv[2])
        E.MAX_NAME = int(0.15 * E.K)
        E.MAX_SECTOR = int(0.4 * E.K)
    data = EnergyData(horizon=horizon)
    dates = pd.DatetimeIndex(np.concatenate([f["test"] for f in data.splits()]))
    last = {}

    def gfn_mean(s):
        # trains once per date, gfn best uses the same run
        last["mean"], last["best"] = train_gfn(s, data.sectors, horizon)
        return last["mean"]

    df = backtest(data, dates, extra={"gfn mean": gfn_mean, "gfn best": lambda s: last["best"]})
    df.to_csv(f"logs/gfn_backtest_{horizon}_k{E.K}.csv", index=False)
    print(summary(df, horizon))
