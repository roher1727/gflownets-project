# quick check that env + reward train with tb (one day and a small mlp, not the real model)
# python -m model.tb_check

import torch

from model.env import K, PortfolioEnv
from model.reward import log_reward, utility
from pipeline.loader import EnergyData

torch.manual_seed(0)
BETA = 8.0
BATCH = 64

data = EnergyData(horizon=20)
s = data.snapshot("2024-06-28")
env = PortfolioEnv(data.sectors, s["M"])
N = env.N

policy = torch.nn.Sequential(
    torch.nn.Linear(N + 2, 128), torch.nn.ReLU(),
    torch.nn.Linear(128, 128), torch.nn.ReLU(),
    torch.nn.Linear(128, N + 1),
)
logZ = torch.nn.Parameter(torch.zeros(1))
opt = torch.optim.Adam([{"params": policy.parameters(), "lr": 1e-3}, {"params": [logZ], "lr": 0.1}])


def sample(batch, random=False):
    state = env.reset(batch)
    log_pf = torch.zeros(batch)
    log_pb = torch.zeros(batch)
    for t in range(K):
        x = torch.cat([state.float() / K, torch.full((batch, 1), t / K)], dim=1)
        logits = torch.zeros(batch, N + 1) if random else policy(x)
        logits = logits.masked_fill(~env.mask(state), -float("inf"))
        logp = torch.log_softmax(logits, dim=1)
        action = torch.multinomial(logp.exp(), 1).squeeze(1)
        log_pf = log_pf + logp[torch.arange(batch), action]
        state = env.step(state, action)
        log_pb = log_pb + env.log_pb(state)
    return state, log_pf, log_pb


with torch.no_grad():
    u_rand = utility(env.weights(sample(2000, random=True)[0]), s)

for it in range(1501):
    state, log_pf, log_pb = sample(BATCH)
    logR = log_reward(utility(env.weights(state), s), BETA)
    loss = ((logZ + log_pf - logR - log_pb) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 250 == 0:
        print(it, "loss", round(loss.item(), 3), "logZ", round(logZ.item(), 2))

with torch.no_grad():
    state = sample(2000)[0]
    u = utility(env.weights(state), s)
print("U random", round(u_rand.mean().item(), 3), "trained", round(u.mean().item(), 3))
print("above random p90:", round((u > u_rand.quantile(0.9)).float().mean().item(), 2))
print("unique portfolios:", len(set(map(tuple, state.tolist()))), "/ 2000")
