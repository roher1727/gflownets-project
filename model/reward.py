# reward (spec section 5)

import torch

COST = 0.001  # 10 bps
EPS = 1e-6


def utility(w, snap, horizon=20, w_prev=None, lam_cvar=20.0, lam_hhi=10.0):
    # w: (B, N+1) weights with cash last, snap: EnergyData.snapshot(T)
    # sharpe over the horizon, not annual. annual sharpe of 20 days is too noisy and a lot of U hit the clip
    # lam_cvar and lam_hhi are not in the spec, we have to tune them
    dev = w.device
    mu = torch.nan_to_num(torch.as_tensor(snap["fwd"], device=dev))
    sigma = torch.as_tensor(snap["Sigma"], device=dev) * horizon / 252
    hist = torch.as_tensor(snap["X"][:, :, 0], device=dev).T  # (60, N) daily log returns
    rf = snap["rf"] * horizon / 252
    if w_prev is None:
        # no previous holdings, we start from cash
        w_prev = torch.zeros_like(w[0])
        w_prev[-1] = 1.0

    stocks, cash = w[:, :-1], w[:, -1]
    excess = stocks @ mu + cash * rf - rf
    turnover = (w - w_prev).abs().sum(dim=1)
    vol = torch.sqrt(((stocks @ sigma) * stocks).sum(dim=1) + EPS)
    sharpe = (excess - COST * turnover) / vol

    # 95% historical cvar of the last 60 days, as a positive daily loss
    daily = stocks @ hist.T + cash[:, None] * rf / horizon
    n_tail = max(1, int(0.05 * daily.shape[1]))
    cvar = -daily.topk(n_tail, dim=1, largest=False).values.mean(dim=1)

    hhi = (stocks ** 2).sum(dim=1)
    return sharpe - lam_cvar * cvar - lam_hhi * hhi


def log_reward(u, beta):
    # R = exp(beta * clip(U, -5, 5)), we keep the log for the tb loss
    return beta * u.clamp(-5.0, 5.0)
