# multi-date conditional GFlowNet for energy portfolio allocation
# python -m model.cond_gfn [horizon] [parcels]

import copy
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

import model.env as E
from model.benchmarks import backtest, summary
from model.env import PortfolioEnv
from model.reward import COST, EPS, log_reward, utility
from pipeline.features import L
from pipeline.loader import EnergyData

BETA_START = 4.0
BETA_END = 14.0
DATES = 8
TRAJ = 16
REPLAY_CAP = 4096
REPLAY_BATCH = 32
FIRST_STEPS = 1200
STEPS = 300
EVAL_EVERY = 150
SAMPLES = 1000
TOP_FRAC = 0.10
INFER_TEMP = 0.75


def asset_features(data):
    # cross-sectionally z-scored daily asset features of shape (D, N, F)
    ret = pd.DataFrame(np.nan_to_num(data.X[:, :, 0]))
    mom20 = ret.rolling(20, min_periods=1).sum().to_numpy()
    mom60 = ret.rolling(L, min_periods=1).sum().to_numpy()

    try:
        fund_tickers = pd.read_csv("data/raw/fundamentals.csv")["ticker"].unique()
        has_fund = np.isin(data.tickers, fund_tickers).astype(np.float32)
    except FileNotFoundError:
        has_fund = np.zeros(len(data.tickers), dtype=np.float32)

    n_days, n_assets = data.M.shape
    feat = np.concatenate(
        [
            np.nan_to_num(data.X),
            mom20[..., None],
            mom60[..., None],
            np.broadcast_to(has_fund, (n_days, n_assets))[..., None],
        ],
        axis=2,
    ).astype(np.float32)

    mask = data.M[..., None]
    count = mask.sum(axis=1, keepdims=True).clip(1)
    mean = (feat * mask).sum(axis=1, keepdims=True) / count
    std = np.sqrt((((feat - mean) * mask) ** 2).sum(axis=1, keepdims=True) / count) + 1e-6
    z = np.clip((feat - mean) / std, -5.0, 5.0) * mask
    return torch.tensor(z, dtype=torch.float32)


class Policy(nn.Module):
    # temporal Conv1d + cross-asset attention policy with per-date logZ head

    def __init__(self, f_dim, g_dim, s_dim, h_dim=64):
        super().__init__()
        self.h_dim = h_dim
        self.temp_conv = nn.Sequential(
            nn.Conv1d(f_dim, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=3, padding=2),
            nn.GELU(),
        )
        in_dim = f_dim + 32 + g_dim + s_dim + 1
        self.proj = nn.Sequential(nn.Linear(in_dim, h_dim), nn.GELU())
        self.attn = nn.MultiheadAttention(h_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(h_dim)
        self.ffn = nn.Sequential(
            nn.Linear(h_dim, h_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h_dim * 2, h_dim),
        )
        self.norm2 = nn.LayerNorm(h_dim)

        self.out = nn.Linear(h_dim, 5)
        self.cash = nn.Sequential(
            nn.Linear(g_dim + h_dim + 1, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, 3),
        )
        self.logz = nn.Sequential(
            nn.Linear(g_dim + h_dim + 1, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, 1),
        )

    def encode(self, z_win, g, sec, m, w_prev):
        batch, n_assets, win, f_dim = z_win.shape
        x_seq = z_win.reshape(batch * n_assets, win, f_dim).transpose(1, 2)
        t_emb = self.temp_conv(x_seq).mean(dim=-1).reshape(batch, n_assets, 32)

        z_cur = z_win[:, :, -1, :]
        g_exp = g[:, None].expand(batch, n_assets, -1)
        s_exp = sec[None].expand(batch, n_assets, -1)
        wp_stocks = w_prev[:, :-1, None]

        h = self.proj(torch.cat([z_cur, t_emb, g_exp, s_exp, wp_stocks], dim=-1))
        pad_mask = ~m.bool()
        # avoid all-masked rows producing NaNs inside MultiheadAttention
        safe_mask = pad_mask & ~pad_mask.all(dim=1, keepdim=True)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=safe_mask, need_weights=False)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))

        m_f = m.float()[..., None]
        pooled = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        ctx = torch.cat([g, pooled, w_prev[:, -1:]], dim=1)
        return self.out(h), self.cash(ctx), self.logz(ctx).squeeze(1)


def step_logits(coef, cash, state, t, env, sigma):
    stocks = state[:, :-1].float()
    name_frac = stocks / E.MAX_NAME
    sector_frac = (stocks @ env.onehot / E.MAX_SECTOR) @ env.onehot.T
    w_cur = stocks / E.K
    marg_risk = torch.bmm(sigma, w_cur.unsqueeze(-1)).squeeze(-1) * 10.0

    asset_logits = (
        coef[..., 0]
        + coef[..., 1] * name_frac
        + coef[..., 2] * (name_frac ** 2)
        + coef[..., 3] * sector_frac
        + coef[..., 4] * marg_risk
    )
    cash_logit = cash[:, 0] + cash[:, 1] * (state[:, -1].float() / E.K) + cash[:, 2] * (t / E.K)
    return torch.cat([asset_logits, cash_logit[:, None]], dim=1)


class Data:
    def __init__(self, data):
        self.data = data
        self.Z = asset_features(data)
        g = np.nan_to_num(data.G)
        self.G = torch.tensor((g - g.mean(0)) / (g.std(0) + 1e-6), dtype=torch.float32)
        self.M = torch.tensor(data.M, dtype=torch.bool)
        sector_names = sorted(set(data.sectors))
        self.sec = F.one_hot(torch.tensor([sector_names.index(s) for s in data.sectors])).float()
        self.fwd = torch.tensor(np.nan_to_num(data.fwd), dtype=torch.float32)
        self.rf = torch.tensor(np.nan_to_num(data.rf), dtype=torch.float32)
        self.ret = torch.tensor(np.nan_to_num(data.X[:, :, 0]), dtype=torch.float32)
        self.cache = {}

        vol = self.ret.unfold(0, L, 1).std(dim=-1).mean(dim=-1)
        self.day_vol = torch.cat([torch.full((L - 1,), vol[0].item()), vol])

    def z_window(self, idx):
        return torch.stack([self.Z[t - L + 1 : t + 1].transpose(0, 1) for t in idx], dim=0)

    def snap(self, t):
        if t not in self.cache:
            r = self.ret[t - L + 1 : t + 1].numpy()
            sigma = (LedoitWolf().fit(r).covariance_ * 252).astype(np.float32)
            sigma_reg = sigma + 1e-5 * np.eye(sigma.shape[0], dtype=np.float32)
            chol = np.linalg.cholesky(sigma_reg).astype(np.float32)

            fwd_raw = torch.nan_to_num(torch.as_tensor(self.data.fwd[t], dtype=torch.float32))
            m = self.M[t]
            if m.any():
                mu_m = fwd_raw[m].mean()
                sd_m = fwd_raw[m].std().clamp(min=1e-4)
                fwd_win = fwd_raw.clamp(mu_m - 3.0 * sd_m, mu_m + 3.0 * sd_m)
            else:
                fwd_win = fwd_raw

            self.cache[t] = {
                "fwd": self.data.fwd[t],
                "fwd_win": fwd_win,
                "Sigma": sigma,
                "X": r.T[:, :, None],
                "rf": self.rf[t].item(),
                "Sigma_t": torch.tensor(sigma, dtype=torch.float32),
                "chol_t": torch.tensor(chol, dtype=torch.float32),
                "hist_t": torch.tensor(r, dtype=torch.float32),
            }
        return self.cache[t]


def utility_batch(w, snaps, horizon, w_prev, fwd_override=None, lam_cvar=20.0, lam_hhi=10.0):
    mu = fwd_override if fwd_override is not None else torch.stack([s["fwd_win"] for s in snaps])
    sigma = torch.stack([s["Sigma_t"] for s in snaps]) * (horizon / 252.0)
    hist = torch.stack([s["hist_t"] for s in snaps])
    rf = torch.tensor([s["rf"] * horizon / 252.0 for s in snaps], dtype=torch.float32)

    stocks, cash = w[:, :-1], w[:, -1]
    excess = (stocks * mu).sum(dim=1) + cash * rf - rf
    turnover = (w - w_prev).abs().sum(dim=1)
    quad = torch.bmm(stocks.unsqueeze(1), torch.bmm(sigma, stocks.unsqueeze(-1))).squeeze(-1).squeeze(-1)
    vol = torch.sqrt(quad + EPS)
    sharpe = (excess - COST * turnover) / vol

    daily = torch.bmm(stocks.unsqueeze(1), hist.transpose(1, 2)).squeeze(1) + cash[:, None] * (rf[:, None] / horizon)
    n_tail = max(1, int(0.05 * daily.shape[1]))
    cvar = -daily.topk(n_tail, dim=1, largest=False).values.mean(dim=1)
    hhi = (stocks ** 2).sum(dim=1)
    return sharpe - lam_cvar * cvar - lam_hhi * hhi


class ReplayBuffer:
    # prioritized buffer of terminal portfolio states for off-policy TB updates

    def __init__(self, cap=REPLAY_CAP):
        self.cap = cap
        self.items = []
        self._sorted = True

    def add_batch(self, t_indices, states, utilities, w_prevs):
        for t, s, u, wp in zip(t_indices, states.detach(), utilities.detach(), w_prevs.detach()):
            self.items.append((u.item(), int(t), s.clone(), wp.clone()))
        self._sorted = False

        if len(self.items) > self.cap:
            self.items.sort(key=lambda x: x[0], reverse=True)
            top = self.items[: self.cap // 2]
            rest = self.items[self.cap // 2 :]
            np.random.shuffle(rest)
            self.items = top + rest[: self.cap - len(top)]

    def sample(self, batch_size):
        if len(self.items) < batch_size:
            return None
        if not self._sorted:
            self.items.sort(key=lambda x: x[0], reverse=True)
            self._sorted = True
        n = len(self.items)
        probs = np.linspace(2.0, 0.2, n)
        probs /= probs.sum()
        chosen = np.random.choice(n, size=batch_size, replace=False, p=probs)
        t_idx = [self.items[i][1] for i in chosen]
        states = torch.stack([self.items[i][2] for i in chosen])
        w_prevs = torch.stack([self.items[i][3] for i in chosen])
        return t_idx, states, w_prevs


def _cash_weights(batch, n_assets):
    w = torch.zeros(batch, n_assets + 1)
    w[:, -1] = 1.0
    return w


def sample_on_policy(policy, D, idx, traj, w_prev=None, eps=0.0, temp=1.0, jitter=False, grad=True):
    with torch.set_grad_enabled(grad):
        z_win = D.z_window(idx)
        if jitter:
            z_win = z_win + 0.05 * torch.randn_like(z_win)

        wp_dates = _cash_weights(len(idx), D.Z.shape[1]) if w_prev is None else w_prev
        coef, cash, logz = policy.encode(z_win, D.G[idx], D.sec, D.M[idx], wp_dates)

        coef_r = coef.repeat_interleave(traj, dim=0)
        cash_r = cash.repeat_interleave(traj, dim=0)
        logz_r = logz.repeat_interleave(traj, dim=0)
        wp_r = wp_dates.repeat_interleave(traj, dim=0)
        m_r = D.M[idx].repeat_interleave(traj, dim=0)
        snaps = [D.snap(int(t)) for t in np.repeat(idx, traj)]
        sigma_r = torch.stack([s["Sigma_t"] for s in snaps])

        env = PortfolioEnv(D.data.sectors, m_r)
        batch = len(coef_r)
        rows = torch.arange(batch)
        state = env.reset(batch)
        log_pf = torch.zeros(batch)
        log_pb = torch.zeros(batch)

        for t in range(E.K):
            mask = env.mask(state)
            logits = (step_logits(coef_r, cash_r, state, t, env, sigma_r) / temp).masked_fill(~mask, -float("inf"))
            logp = F.log_softmax(logits, dim=1)
            if eps > 0.0:
                probs = (1.0 - eps) * logp.exp() + eps * (mask.float() / mask.float().sum(dim=1, keepdim=True))
                action = torch.multinomial(probs, 1).squeeze(1)
            else:
                action = torch.multinomial(logp.exp(), 1).squeeze(1)
            log_pf = log_pf + logp[rows, action]
            state = env.step(state, action)
            log_pb = log_pb + env.log_pb(state)

        return env.weights(state), state, log_pf, log_pb, logz_r, snaps, wp_r


def eval_backward_trajectories(policy, D, t_idx, terminal_states, w_prevs):
    # sample backward paths from terminal states and score their forward log-probs
    batch = len(t_idx)
    rows = torch.arange(batch)

    uniq_t, inv = np.unique(t_idx, return_inverse=True)
    z_win = D.z_window(uniq_t)[inv]
    coef, cash, logz = policy.encode(z_win, D.G[t_idx], D.sec, D.M[t_idx], w_prevs)
    snaps = [D.snap(int(t)) for t in t_idx]
    sigma = torch.stack([s["Sigma_t"] for s in snaps])
    env = PortfolioEnv(D.data.sectors, D.M[t_idx])

    states_seq = [None] * E.K
    actions_seq = [None] * E.K
    cur = terminal_states.clone()
    log_pb = torch.zeros(batch)
    for t in range(E.K - 1, -1, -1):
        log_pb = log_pb + env.log_pb(cur)
        nonzero = (cur > 0).float()
        act = torch.multinomial(nonzero / nonzero.sum(dim=1, keepdim=True), 1).squeeze(1)
        actions_seq[t] = act
        cur = cur.clone()
        cur[rows, act] -= 1
        states_seq[t] = cur

    log_pf = torch.zeros(batch)
    for t in range(E.K):
        st = states_seq[t]
        mask = env.mask(st)
        logits = step_logits(coef, cash, st, t, env, sigma).masked_fill(~mask, -float("inf"))
        logp = F.log_softmax(logits, dim=1)
        log_pf = log_pf + logp[rows, actions_seq[t]]

    return env.weights(terminal_states), log_pf, log_pb, logz, snaps


def mean_weights(policy, D, t, n=SAMPLES, w_prev=None):
    # average top-k sampled portfolios ranked by trajectory flow (log P_F - log P_B)
    policy.eval()
    if w_prev is None:
        wp = _cash_weights(1, D.Z.shape[1])
    else:
        wp = torch.as_tensor(w_prev, dtype=torch.float32).view(1, -1)

    w, _, log_pf, log_pb, _, _, _ = sample_on_policy(
        policy, D, [t], n, w_prev=wp, eps=0.0, temp=INFER_TEMP, jitter=False, grad=False
    )
    k_top = max(1, int(TOP_FRAC * n))
    top_idx = (log_pf - log_pb).topk(k_top).indices
    return w[top_idx].mean(dim=0)


def score(policy, D, days, horizon):
    return float(np.mean([utility(mean_weights(policy, D, t, 200)[None], D.snap(t), horizon).item() for t in days]))


def train_fold(policy, D, fold, horizon, steps, buf):
    train = D.data.days.get_indexer(fold["train"])
    train = train[train >= L - 1]
    val = D.data.days.get_indexer(fold["val"])[::5]

    vols = D.day_vol[train].numpy()
    p_mix = 0.5 / len(train) + 0.5 * (vols / vols.sum())

    opt = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in policy.named_parameters() if not n.startswith("logz")],
                "lr": 1e-3,
                "weight_decay": 1e-4,
            },
            {"params": policy.logz.parameters(), "lr": 1e-2, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    best = copy.deepcopy(policy.state_dict())
    best_score = score(policy, D, val, horizon)

    for it in range(1, steps + 1):
        policy.train()
        frac = it / steps
        beta = BETA_START + (BETA_END - BETA_START) * frac
        eps = 0.05 * (1.0 - frac)

        idx = np.random.choice(train, DATES, replace=False, p=p_mix)
        wp_dates = _cash_weights(DATES, D.Z.shape[1])
        if len(buf.items) >= DATES:
            _, rp_st, _ = buf.sample(DATES)
            mask_half = torch.rand(DATES) < 0.5
            wp_dates[mask_half] = rp_st[mask_half].float() / E.K

        w, st, log_pf, log_pb, logz, snaps, wp_r = sample_on_policy(
            policy, D, idx, TRAJ, w_prev=wp_dates, eps=eps, temp=1.0, jitter=True, grad=True
        )
        fwd_mat = torch.stack([s["fwd_win"] for s in snaps])
        chols = torch.stack([s["chol_t"] for s in snaps]) * np.sqrt(horizon / 252.0) * 0.1
        jitter_mask = (torch.rand(len(snaps), 1) < 0.5).float()
        fwd_aug = fwd_mat + jitter_mask * torch.bmm(chols, torch.randn(len(snaps), chols.shape[1], 1)).squeeze(-1)

        u = utility_batch(w, snaps, horizon, wp_r, fwd_override=fwd_aug)
        log_r = log_reward(u, beta)

        with torch.no_grad():
            u_clean = utility_batch(w, snaps, horizon, wp_r)
            buf.add_batch(np.repeat(idx, TRAJ), st, u_clean, wp_r)

        tb_res = log_pf - log_r - log_pb
        l_vg = tb_res.view(DATES, TRAJ).var(dim=1, unbiased=False).mean()
        l_tb = ((logz + tb_res) ** 2).mean()
        loss = 0.7 * l_vg + 0.3 * l_tb

        rep = buf.sample(REPLAY_BATCH)
        if rep is not None:
            r_idx, r_st, r_wp = rep
            r_w, r_pf, r_pb, r_logz, r_snaps = eval_backward_trajectories(policy, D, r_idx, r_st, r_wp)
            r_u = utility_batch(r_w, r_snaps, horizon, r_wp)
            loss = loss + 0.5 * ((r_logz + r_pf - log_reward(r_u, beta) - r_pb) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step()
        sched.step()

        if it % EVAL_EVERY == 0:
            val_u = score(policy, D, val, horizon)
            print(f"  step {it} loss {loss.item():.2f} train U {u_clean.mean().item():.3f} val U {val_u:.3f}", flush=True)
            if val_u > best_score:
                best, best_score = copy.deepcopy(policy.state_dict()), val_u

    policy.load_state_dict(best)
    return policy


def ridge_top(D, fold, t, horizon, n=20):
    # equal-weight top-n stocks predicted by Ridge under the 40% sector cap
    pos = D.data.days.get_indexer(fold["train"])
    pos = pos[pos >= L - 1]
    m = D.M[pos].numpy()
    x = D.Z[pos].numpy()[m]
    y = D.data.fwd[pos][m]
    ok = ~np.isnan(y)

    reg = Ridge(alpha=10.0).fit(x[ok], y[ok])
    pred = np.where(D.M[t].numpy(), reg.predict(D.Z[t].numpy()), -np.inf)

    w = np.zeros(len(pred) + 1)
    per_sector = {}
    for i in np.argsort(-pred):
        if len(np.flatnonzero(w[:-1])) == n or pred[i] == -np.inf:
            break
        s = D.data.sectors[i]
        if per_sector.get(s, 0) < 8:
            w[i] = 1.0 / n
            per_sector[s] = per_sector.get(s, 0) + 1
    w[-1] = 1.0 - w[:-1].sum()
    return w


if __name__ == "__main__":
    horizon = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    E.K = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    E.MAX_NAME = int(0.15 * E.K)
    E.MAX_SECTOR = int(0.4 * E.K)
    torch.manual_seed(0)
    np.random.seed(0)

    data = EnergyData(horizon=horizon)
    D = Data(data)
    folds = data.splits()
    policy = Policy(D.Z.shape[2], D.G.shape[1], D.sec.shape[1])
    buf = ReplayBuffer()

    idx = np.random.choice(data.days.get_indexer(folds[0]["train"][L:]), DATES, replace=False)
    with torch.no_grad():
        w, _, log_pf, log_pb, _, snaps, wp_r = sample_on_policy(policy, D, idx, TRAJ, grad=False)
        u = utility_batch(w, snaps, horizon, wp_r)
        policy.logz[-1].bias.fill_((log_reward(u, BETA_START) + log_pb - log_pf).mean().item())

    dates = pd.DatetimeIndex(np.concatenate([f["test"] for f in folds]))
    gfn, ridge = [], []
    w_prev_gfn = np.zeros(len(data.tickers) + 1, dtype=np.float32)
    w_prev_gfn[-1] = 1.0

    for k, fold in enumerate(folds):
        print(f"fold {k} train to {fold['train'][-1].date()}", flush=True)
        policy = train_fold(policy, D, fold, horizon, FIRST_STEPS if k == 0 else STEPS, buf)
        for day in dates[::horizon]:
            if day in fold["test"]:
                t = data.days.get_loc(day)
                w_out = mean_weights(policy, D, t, w_prev=w_prev_gfn).numpy()
                w_prev_gfn = w_out.astype(np.float32)
                gfn.append(w_out)
                ridge.append(ridge_top(D, fold, t, horizon))

    torch.save(policy.state_dict(), f"logs/cond_gfn_{horizon}_k{E.K}.pt")
    gi, ri = iter(gfn), iter(ridge)
    df = backtest(data, dates, extra={"cond gfn": lambda s: next(gi), "ridge top 20": lambda s: next(ri)})
    df.to_csv(f"logs/cond_gfn_{horizon}_k{E.K}.csv", index=False)
    print(summary(df, horizon))
