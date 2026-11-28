# multi date gflownet: one policy per fold trained on all its train dates, it sees the features of each asset
# the reward uses the real fwd return of the train dates, val picks the checkpoint, test is out of sample
# python -m model.cond_gfn 20 100 10   (horizon, number of parcels and lam_hhi)

import copy
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

import model.env as E
from model.benchmarks import backtest, summary
from model.env import PortfolioEnv
from model.reward import log_reward, utility
from pipeline.features import L
from pipeline.loader import EnergyData

BETA = 8.0
DATES = 8  # dates per step
TRAJ = 16  # trajectories per date
FIRST_STEPS = 750  # first fold, the next ones start from the last model
STEPS = 500
EVAL_EVERY = 250
SAMPLES = 1000
LAM_HHI = 10.0
TOP = 20  # names for ridge top
# the 25 names with 3 of the 4 fundamentals most of the days (experiment E)
FULL = ["AR", "CTRA", "DVN", "EOG", "EQT", "FANG", "HES", "MRO", "OXY", "PXD", "ENB", "EPD", "ET", "KMI", "OKE",
        "TRGP", "WMB", "MPC", "PBF", "PSX", "VLO", "HAL", "NOV", "COP", "XOM"]


def corr_features(data):
    # (D, N, 3) with the last 60 days: beta to XLE, mean corr with the others, mean corr with its sector
    D, N = data.M.shape
    r = np.nan_to_num(data.X[:, :, 0])
    xle = data.tickers.index("XLE")
    sec = np.array(data.sectors)
    same = (sec[:, None] == sec[None, :]) & ~np.eye(N, dtype=bool)
    out = np.zeros((D, N, 3), dtype=np.float32)
    for t in range(L - 1, D):
        w = r[t - L + 1:t + 1]
        m = data.M[t]
        c = np.nan_to_num(np.corrcoef(w.T))
        var = w[:, xle].var() + 1e-12
        out[t, :, 0] = ((w - w.mean(0)) * (w[:, xle] - w[:, xle].mean())[:, None]).mean(0) / var
        others = m[None, :] & ~np.eye(N, dtype=bool)
        out[t, :, 1] = (c * others).sum(1) / others.sum(1).clip(1)
        out[t, :, 2] = (c * (same & m[None, :])).sum(1) / (same & m[None, :]).sum(1).clip(1)
    return out


def asset_features(data):
    # (D, N, F): the 16 features of the last day, momentum 20 and 60, has fundamentals, the 3 corr features
    # z-score across the tradable names of each day, so the scale does not change over time
    r = pd.DataFrame(np.nan_to_num(data.X[:, :, 0]))
    mom20 = r.rolling(20, min_periods=1).sum().to_numpy()
    mom60 = r.rolling(L, min_periods=1).sum().to_numpy()
    fund = pd.read_csv("data/raw/fundamentals.csv")["ticker"].unique()
    has_fund = np.isin(data.tickers, fund).astype(np.float32)
    D, N = data.M.shape
    F = np.concatenate([np.nan_to_num(data.X), mom20[..., None], mom60[..., None],
                        np.broadcast_to(has_fund, (D, N))[..., None], corr_features(data)], axis=2).astype(np.float32)
    M = data.M[..., None]
    n = M.sum(axis=1, keepdims=True).clip(1)
    mean = (F * M).sum(axis=1, keepdims=True) / n
    std = np.sqrt((((F - mean) * M) ** 2).sum(axis=1, keepdims=True) / n) + 1e-6
    Z = np.clip((F - mean) / std, -5, 5) * M
    return torch.tensor(Z, dtype=torch.float32)


class Policy(torch.nn.Module):
    # the same small net scores every asset, so it works with any number of assets
    def __init__(self, f, g, s, h=64):
        super().__init__()
        self.enc = torch.nn.Sequential(
            torch.nn.Linear(f + g + s, h), torch.nn.ReLU(),
            torch.nn.Linear(h, h), torch.nn.ReLU(),
        )
        self.out = torch.nn.Linear(h, 4)  # logit = a + b*u + c*u^2 + d*v
        self.cash = torch.nn.Sequential(torch.nn.Linear(g + h, h), torch.nn.ReLU(), torch.nn.Linear(h, 3))
        self.logz = torch.nn.Sequential(torch.nn.Linear(g + h, h), torch.nn.ReLU(), torch.nn.Linear(h, 1))

    def forward(self, x, g, sec, m):
        # x (B, N, f), g (B, g), sec (N, s), m (B, N), done once per date
        B, N, _ = x.shape
        h = self.enc(torch.cat([x, g[:, None].expand(B, N, -1), sec.expand(B, N, -1)], dim=2))
        pooled = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        ctx = torch.cat([g, pooled], dim=1)
        return self.out(h), self.cash(ctx), self.logz(ctx).squeeze(1)


def logits(coef, cash, state, t, env):
    # u = share of the name cap used, v = share of the sector cap used
    stocks = state[:, :-1].float()
    u = stocks / E.MAX_NAME
    v = (stocks @ env.onehot / E.MAX_SECTOR) @ env.onehot.T
    a = coef[..., 0] + coef[..., 1] * u + coef[..., 2] * u**2 + coef[..., 3] * v
    c = cash[:, 0] + cash[:, 1] * state[:, -1] / E.K + cash[:, 2] * t / E.K
    return torch.cat([a, c[:, None]], dim=1)


class Data:
    # everything the policy and the reward need for each day
    def __init__(self, data):
        self.data = data
        self.Z = asset_features(data)
        self.G_raw = np.nan_to_num(data.G)
        self.G = None
        self.M = torch.tensor(data.M)
        names = sorted(set(data.sectors))
        self.sec = torch.nn.functional.one_hot(torch.tensor([names.index(s) for s in data.sectors])).float()
        self.cache = {}

    def set_fold(self, fold):
        # global features normalized only with the train days of the fold
        train = self.G_raw[self.data.days.get_indexer(fold["train"])]
        self.G = torch.tensor((self.G_raw - train.mean(0)) / (train.std(0) + 1e-6), dtype=torch.float32)

    def snap(self, t):
        # small snapshot for utility(), Sigma is cached
        if t not in self.cache:
            r = np.nan_to_num(self.data.X[t - L + 1:t + 1, :, 0])
            self.cache[t] = {
                "fwd": self.data.fwd[t],
                "Sigma": (LedoitWolf().fit(r).covariance_ * 252).astype(np.float32),
                "X": r.T[:, :, None],
                "rf": float(np.nan_to_num(self.data.rf[t])),
            }
        return self.cache[t]


def sample(policy, D, idx, traj, grad=True):
    # traj trajectories for each day in idx
    with torch.set_grad_enabled(grad):
        coef, cash, logz = policy(D.Z[idx], D.G[idx], D.sec, D.M[idx].float())
        rep = lambda x: x.repeat_interleave(traj, dim=0)
        coef, cash, logz = rep(coef), rep(cash), rep(logz)
        env = PortfolioEnv(D.data.sectors, rep(D.M[idx]))
        B = len(coef)
        state = env.reset(B)
        log_pf = torch.zeros(B)
        log_pb = torch.zeros(B)
        for t in range(E.K):
            lg = logits(coef, cash, state, t, env).masked_fill(~env.mask(state), -float("inf"))
            logp = torch.log_softmax(lg, dim=1)
            action = torch.multinomial(logp.exp(), 1).squeeze(1)
            log_pf = log_pf + logp[torch.arange(B), action]
            state = env.step(state, action)
            log_pb = log_pb + env.log_pb(state)
    return env.weights(state), log_pf, log_pb, logz


def mean_weights(policy, D, t, n=SAMPLES):
    with torch.no_grad():
        return sample(policy, D, [t], n, grad=False)[0].mean(dim=0)


def score(policy, D, days, horizon):
    # mean real utility of the mean portfolio on the val days
    return np.mean([utility(mean_weights(policy, D, t, 200)[None], D.snap(t), horizon, lam_hhi=LAM_HHI).item()
                    for t in days])


def val_sharpe(policy, D, days, horizon):
    # same measure for every lam_hhi, so we can pick lam_hhi with val
    ex = []
    for t in days:
        w = mean_weights(policy, D, t, 200).numpy()
        rf = D.snap(t)["rf"] * horizon / 252
        ex.append(w[:-1] @ np.expm1(np.nan_to_num(D.data.fwd[t])) + w[-1] * rf - rf)
    return np.mean(ex) / (np.std(ex) + 1e-9) * np.sqrt(252 / horizon)


def train_fold(policy, D, fold, horizon, steps):
    pos = lambda dates: D.data.days.get_indexer(dates)
    train, val = pos(fold["train"]), pos(fold["val"])[::5]
    train = train[train >= L - 1]
    opt = torch.optim.Adam([
        {"params": [p for n, p in policy.named_parameters() if not n.startswith("logz")], "lr": 1e-3},
        {"params": policy.logz.parameters(), "lr": 1e-2},
    ])
    best, best_score = copy.deepcopy(policy.state_dict()), score(policy, D, val, horizon)
    for it in range(1, steps + 1):
        idx = np.random.choice(train, DATES, replace=False)
        w, log_pf, log_pb, logz = sample(policy, D, idx, TRAJ)
        u = torch.cat([utility(w[j * TRAJ:(j + 1) * TRAJ], D.snap(t), horizon, lam_hhi=LAM_HHI)
                       for j, t in enumerate(idx)])
        loss = ((logz + log_pf - log_reward(u, BETA) - log_pb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % EVAL_EVERY == 0:
            s = score(policy, D, val, horizon)
            print(f"  step {it} loss {loss.item():.2f} train U {u.mean().item():.3f} val U {s:.3f}", flush=True)
            if s > best_score:
                best, best_score = copy.deepcopy(policy.state_dict()), s
    policy.load_state_dict(best)
    return policy, val_sharpe(policy, D, val, horizon)


def ridge_top(D, fold, t, horizon):
    # same features, ridge predicts the fwd return, then the best n names with the same weight and the sector cap
    n = TOP
    pos = D.data.days.get_indexer(fold["train"])
    pos = pos[pos >= L - 1]
    m = D.M[pos].numpy()
    g = D.G[pos].numpy()[:, None].repeat(D.Z.shape[1], axis=1)
    x = np.concatenate([D.Z[pos].numpy(), g], axis=2)[m]
    y = D.data.fwd[pos][m]
    ok = ~np.isnan(y)
    model = Ridge(alpha=10.0).fit(x[ok], y[ok])
    xt = np.concatenate([D.Z[t].numpy(), D.G[t].numpy()[None].repeat(D.Z.shape[1], axis=0)], axis=1)
    pred = np.where(D.M[t].numpy(), model.predict(xt), -np.inf)
    w = np.zeros(len(pred) + 1)
    per_sector = {}
    for i in np.argsort(-pred):
        if len(np.flatnonzero(w[:-1])) == n or pred[i] == -np.inf:
            break
        s = D.data.sectors[i]
        if per_sector.get(s, 0) < int(0.4 * n):
            w[i] = 1 / n
            per_sector[s] = per_sector.get(s, 0) + 1
    w[-1] = 1 - w[:-1].sum()
    return w


if __name__ == "__main__":
    horizon = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    E.K = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    E.MAX_NAME = int(0.15 * E.K)
    E.MAX_SECTOR = int(0.4 * E.K)
    LAM_HHI = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    name = f"{horizon}_k{E.K}_hhi{sys.argv[3] if len(sys.argv) > 3 else 10}"
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)

    data = EnergyData(horizon=horizon)
    if len(sys.argv) > 4 and sys.argv[4] == "25":
        # only the 25 names with fundamentals, the benchmarks use the same mask
        data.M &= np.isin(data.tickers, FULL)
        TOP = 10
        name += "_n25"
    D = Data(data)
    folds = data.splits()
    D.set_fold(folds[0])
    policy = Policy(D.Z.shape[2], D.G.shape[1], D.sec.shape[1])

    # logZ is in the hundreds with 100 parcels, start it from a first guess so tb does not take forever
    idx = np.random.choice(data.days.get_indexer(folds[0]["train"][L:]), DATES, replace=False)
    with torch.no_grad():
        w, log_pf, log_pb, _ = sample(policy, D, idx, TRAJ, grad=False)
        u = torch.cat([utility(w[j * TRAJ:(j + 1) * TRAJ], D.snap(t), horizon, lam_hhi=LAM_HHI)
                       for j, t in enumerate(idx)])
        policy.logz[-1].bias.fill_((log_reward(u, BETA) + log_pb - log_pf).mean().item())

    # weights of each test rebalance date, with the model of its fold
    dates = pd.DatetimeIndex(np.concatenate([f["test"] for f in folds]))
    gfn, ridge, vals = [], [], []
    for k, fold in enumerate(folds):
        print(f"fold {k} train to {fold['train'][-1].date()}", flush=True)
        D.set_fold(fold)
        policy, vs = train_fold(policy, D, fold, horizon, FIRST_STEPS if k == 0 else STEPS)
        vals.append(vs)
        print(f"  val sharpe {vs:.3f}", flush=True)
        for T in dates[::horizon]:
            if T in fold["test"]:
                t = data.days.get_loc(T)
                gfn.append(mean_weights(policy, D, t).numpy())
                ridge.append(ridge_top(D, fold, t, horizon))
    torch.save(policy.state_dict(), f"logs/cond_gfn_{name}.pt")
    print("mean val sharpe", round(float(np.mean(vals)), 3))

    gi, ri = iter(gfn), iter(ridge)
    df = backtest(data, dates, extra={"cond gfn": lambda s: next(gi), f"ridge top {TOP}": lambda s: next(ri)})
    df.to_csv(f"logs/cond_gfn_{name}.csv", index=False)
    print(summary(df, horizon))
