# portfolio environment (spec section 4)
# state = number of 5% parcels of each asset, last column is cash

import torch

K = 20  # parcels of 5%
MAX_NAME = 3  # 15% per stock, cash has no limit
MAX_SECTOR = 8  # 40% per sub-sector


class PortfolioEnv:
    def __init__(self, sectors, M, device="cpu"):
        # sectors: list with the sector of the N stocks, M: (N,) or (B, N) tradable mask
        self.N = len(sectors)
        names = sorted(set(sectors))
        ids = torch.tensor([names.index(s) for s in sectors])
        self.onehot = torch.nn.functional.one_hot(ids, len(names)).float().to(device)  # (N, S)
        self.M = torch.as_tensor(M, dtype=torch.bool, device=device)
        self.device = device

    def reset(self, batch):
        return torch.zeros(batch, self.N + 1, dtype=torch.long, device=self.device)

    def mask(self, state):
        # True if the asset can get one more parcel
        stocks = state[:, :-1]
        full = (stocks.float() @ self.onehot >= MAX_SECTOR).float() @ self.onehot.T  # (B, N)
        ok = self.M & (stocks < MAX_NAME) & (full == 0)
        cash = torch.ones(len(state), 1, dtype=torch.bool, device=self.device)
        return torch.cat([ok, cash], dim=1)

    def step(self, state, action):
        state = state.clone()
        state[torch.arange(len(state)), action] += 1
        return state

    def log_pb(self, state):
        # uniform backward policy over the assets with parcels
        return -torch.log((state > 0).sum(dim=1).float())

    def weights(self, state):
        return state.float() / K
