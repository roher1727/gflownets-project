# train with the gflownet library on one day, like model/tb_check.py but with their agent
# python -m model.gfn_train
# change values from the command line, e.g. python -m model.gfn_train gflownet.optimizer.n_train_steps=100

import sys

import torch
from omegaconf import OmegaConf

from gflownet.utils.common import gflownet_from_config
from model.env import K
from model.gfn_env import Portfolio
from model.reward import utility
from pipeline.loader import EnergyData

config = OmegaConf.merge(OmegaConf.load("model/gfn.yaml"), OmegaConf.from_cli(sys.argv[1:]))
torch.manual_seed(0)

data = EnergyData(horizon=config.proxy.horizon)
s = data.snapshot(config.proxy.date)
env = Portfolio(data.sectors, s["M"])

gfn = gflownet_from_config(config, env=env)
gfn.train()
gfn.logger.save()

# compare with random portfolios, same numbers as tb_check
batch, _ = gfn.sample_batch(n_forward=2000, train=False)
state = torch.tensor(batch.get_terminating_states())
u = utility(state.float() / K, s)
rand = [env.copy().reset().trajectory_random()[0] for _ in range(2000)]
u_rand = utility(torch.tensor(rand).float() / K, s)
print("U random", round(u_rand.mean().item(), 3), "trained", round(u.mean().item(), 3))
print("above random p90:", round((u > u_rand.quantile(0.9)).float().mean().item(), 2))
print("unique portfolios:", len(set(map(tuple, state.tolist()))), "/ 2000")
