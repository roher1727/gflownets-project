# grid over lam_cvar, lam_hhi and beta. trains tb on 6 days and prints how the sampled portfolios look
# python -m model.grid   (about 15 min with 10 cores)
# this is in sample (the reward sees the real returns), the final values have to be chosen on the val folds

import itertools
import os
from multiprocessing import Pool

import numpy as np
import torch

from model.env import K, PortfolioEnv
from model.reward import log_reward, utility
from pipeline.loader import EnergyData

LC = [0, 10, 20, 40]
LH = [0, 5, 10, 20]
BETAS = [4, 8, 16]
ITERS = 800
BATCH = 64

data = None


def init():
    global data
    torch.set_num_threads(1)
    data = EnergyData(horizon=20)


def sample(env, policy, batch):
    state = env.reset(batch)
    log_pf = torch.zeros(batch)
    log_pb = torch.zeros(batch)
    for t in range(K):
        x = torch.cat([state.float() / K, torch.full((batch, 1), t / K)], dim=1)
        logits = policy(x).masked_fill(~env.mask(state), -float("inf"))
        logp = torch.log_softmax(logits, dim=1)
        action = torch.multinomial(logp.exp(), 1).squeeze(1)
        log_pf = log_pf + logp[torch.arange(batch), action]
        state = env.step(state, action)
        log_pb = log_pb + env.log_pb(state)
    return state, log_pf, log_pb


def run(job):
    day, lc, lh, beta = job
    torch.manual_seed(0)
    s = data.snapshot(day)
    env = PortfolioEnv(data.sectors, s["M"])
    N = env.N
    policy = torch.nn.Sequential(
        torch.nn.Linear(N + 2, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 128), torch.nn.ReLU(),
        torch.nn.Linear(128, N + 1),
    )
    logZ = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([{"params": policy.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])
    losses = []
    for it in range(ITERS):
        state, log_pf, log_pb = sample(env, policy, BATCH)
        logR = log_reward(utility(env.weights(state), s, lam_cvar=lc, lam_hhi=lh), beta)
        loss = ((logZ + log_pf - logR - log_pb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    with torch.no_grad():
        state = sample(env, policy, 1000)[0]
        w = env.weights(state)
        sharpe = utility(w, s, lam_cvar=0, lam_hhi=0)
        cvar = sharpe - utility(w, s, lam_cvar=1, lam_hhi=0)
        u = sharpe - lc * cvar - lh * (w ** 2).sum(1)
    names = (state[:, :-1] > 0).sum(1).float().mean().item()
    clip = (u.abs() > 5).float().mean().item() * 100
    unique = len(set(map(tuple, state.tolist()))) / 10
    return [sharpe.mean().item(), cvar.mean().item() * 100, names, w[:, -1].mean().item() * 100, clip, unique, np.mean(losses[-100:])]


if __name__ == "__main__":
    days = EnergyData(horizon=20).dates()[:-20]
    days = days[days >= "2013-01-01"]
    days = [str(d.date()) for d in days[np.linspace(0, len(days) - 1, 6).astype(int)]]
    print("days:", days)
    jobs = list(itertools.product(days, LC, LH, BETAS))
    with Pool(os.cpu_count(), initializer=init) as pool:
        res = dict(zip(jobs, pool.map(run, jobs)))

    print("beta lam_cvar lam_hhi | sharpe cvar% names cash% clip% unique% loss")
    for beta, lc, lh in itertools.product(BETAS, LC, LH):
        m = np.mean([res[(day, lc, lh, beta)] for day in days], axis=0).round(2)
        print(beta, lc, lh, "|", *m)
