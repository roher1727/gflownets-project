# classic benchmarks with skfolio: 1/N, inverse vol, max sharpe and mean-cvar
# python -m model.benchmarks

import numpy as np
import pandas as pd
from skfolio import RiskMeasure
from skfolio.exceptions import ConvexOptimizationError
from skfolio.moments import LedoitWolf
from skfolio.optimization import EqualWeighted, InverseVolatility, MeanRisk, ObjectiveFunction
from skfolio.prior import EmpiricalPrior

from model.env import K, MAX_NAME, MAX_SECTOR
from model.reward import COST
from pipeline.loader import EnergyData


def models(sectors, rf):
    # max sharpe and mean-cvar have the same caps as the env (15% per name, 40% per sector)
    caps = dict(
        max_weights=MAX_NAME / K,
        groups=[sectors],
        linear_constraints=[f"{s} <= {MAX_SECTOR / K}" for s in set(sectors)],
        risk_free_rate=rf,
    )
    return {
        "1/N": EqualWeighted(),
        "inverse vol": InverseVolatility(),
        "max sharpe": MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=RiskMeasure.VARIANCE,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
            **caps,
        ),
        "mean cvar": MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=RiskMeasure.CVAR,
            **caps,
        ),
    }


def weights(snap, sectors):
    # weights (N+1,) of each benchmark, last one is cash, only with the past 60 days
    active = np.flatnonzero(snap["M"])
    ret = np.expm1(snap["X"][active, :, 0].T)  # (60, n) daily returns
    out = {}
    for name, model in models([sectors[i] for i in active], snap["rf"] / 252).items():
        w = np.zeros(len(sectors) + 1)
        try:
            w[active] = model.fit(ret).weights_
        except (ConvexOptimizationError, ValueError):
            # no capped portfolio beats the tbill in the last 60 days (big sell offs), so all cash
            w[-1] = 1.0
        out[name] = w
    return out


def backtest(data, dates, extra=None):
    # rebalance every horizon days and use the realized fwd return, extra = {name: f(snap) -> w}
    cash = np.zeros(len(data.tickers) + 1)
    cash[-1] = 1.0
    prev, rows = {}, []
    for T in dates[:: data.horizon]:
        s = data.snapshot(T)
        fwd = np.expm1(np.nan_to_num(s["fwd"]))
        rf = s["rf"] * data.horizon / 252
        ws = weights(s, data.sectors)
        for name, f in (extra or {}).items():
            ws[name] = np.asarray(f(s), dtype=float)
        for name, w in ws.items():
            turnover = np.abs(w - prev.get(name, cash)).sum()
            ret = w[:-1] @ fwd + w[-1] * rf - COST * turnover
            rows.append({"date": T, "method": name, "excess": ret - rf, "hhi": (w**2).sum(), "turnover": turnover})
            prev[name] = w
    return pd.DataFrame(rows)


def summary(df, horizon):
    out = {}
    for name, g in df.groupby("method", sort=False):
        x = g["excess"].to_numpy()
        wealth = np.cumprod(1 + x)
        n_tail = max(1, int(0.05 * len(x)))
        out[name] = {
            "mean %": 100 * x.mean(),
            "sharpe (annual)": x.mean() / x.std() * np.sqrt(252 / horizon),
            "cvar 5% %": -100 * np.sort(x)[:n_tail].mean(),
            "max dd %": 100 * (1 - wealth / np.maximum.accumulate(wealth)).max(),
            "hhi": g["hhi"].mean(),
            "turnover": g["turnover"].mean(),
        }
    return pd.DataFrame(out).T.round(3)


if __name__ == "__main__":
    data = EnergyData(horizon=20)
    # test dates of all the folds, out of sample
    dates = pd.DatetimeIndex(np.concatenate([f["test"] for f in data.splits()]))
    df = backtest(data, dates)
    print(len(dates[:: data.horizon]), "rebalances from", dates[0].date(), "to", dates[-1].date())
    print(summary(df, data.horizon))
