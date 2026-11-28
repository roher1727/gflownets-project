# features for the energy gflownet (spec section 3)

import numpy as np
import pandas as pd

from pipeline.universe import DELISTED, SECTOR_OF, TICKERS

L = 60  # lookback days

ASSET_COLS = [
    "log_ret", "oc_ret", "hl_range", "dollar_vol", "vol_ratio", "rv20", "rv60",
    "rsi14", "macd_hist", "beta_wti", "beta_ng", "beta_crack",
    "ev_ebitdax", "fcf_yield", "nd_ebitda", "sh_yield",
]
FUND_COLS = ["ev_ebitdax", "fcf_yield", "nd_ebitda", "sh_yield"]

GLOBAL_COLS = [
    "wti_curve", "brent_curve", "crack_321", "ng_spread", "wti_brent", "eia_crude_z",
    "eia_dist_z", "rigs", "ovx", "dxy", "breakeven", "tbill",
]


def on_days(df, days):
    # forward fill to the trading days, no interpolation
    return df.reindex(df.index.union(days)).ffill().reindex(days)


def zscore(df):
    # cross sectional z-score each day, clipped to [-3, 3]
    z = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
    return z.clip(-3, 3)


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta).clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def macd_hist(close):
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return macd - macd.ewm(span=9, adjust=False).mean()


def rolling_beta(ret, factor):
    cov = ret.rolling(L, min_periods=40).cov(factor)
    var = factor.rolling(L, min_periods=40).var()
    return cov.div(var, axis=0)


def log_diff(s):
    return np.log(s.where(s > 0)).diff()


def fundamentals(fund, close, days):
    # point in time: a filing is used from the day after the sec filing date
    fund = fund.copy()
    fund["date"] = pd.to_datetime(fund["filed"]).dt.normalize() + pd.Timedelta(days=1)
    raw = {}
    for col in ["ebitdax", "ebitda", "fcf", "payout", "net_debt", "shares"]:
        wide = fund.pivot_table(index="date", columns="ticker", values=col, aggfunc="last")
        raw[col] = on_days(wide, days).reindex(columns=TICKERS)

    # ratios with the price of each day
    mcap = close * raw["shares"]
    ratios = {
        "ev_ebitdax": (mcap + raw["net_debt"]) / raw["ebitdax"],
        "fcf_yield": raw["fcf"] / mcap,
        "nd_ebitda": raw["net_debt"] / raw["ebitda"],
        "sh_yield": raw["payout"] / mcap,
    }

    # rank inside each sub-sector between -0.5 and 0.5, missing = sector median = 0
    out = {}
    for col, wide in ratios.items():
        ranked = []
        for sector in set(SECTOR_OF.values()):
            names = [t for t in TICKERS if SECTOR_OF[t] == sector]
            x = wide[names].replace([np.inf, -np.inf], np.nan)
            n = x.notna().sum(axis=1)
            ranked.append(x.rank(axis=1).sub(1).div(n - 1, axis=0) - 0.5)
        out[col] = pd.concat(ranked, axis=1)[TICKERS].fillna(0.0)
    return out


def asset_features(prices, market, days, fund=None):
    wide = [
        prices.pivot(index="date", columns="ticker", values=col).reindex(index=days, columns=TICKERS)
        for col in ["open", "high", "low", "close", "adj_close", "volume"]
    ]
    o, h, lo, c, ac, v = wide

    ret = np.log(ac / ac.shift(1))
    dollar = c * v
    adv20 = dollar.rolling(20).mean()

    m = on_days(market, days)
    crack = (2 * m["gasoline_spot"] * 42 + m["ulsd_spot"] * 42 - 3 * m["wti_spot"]) / 3

    feats = {
        "log_ret": ret,
        "oc_ret": np.log(c / o),
        "hl_range": (h - lo) / c,
        "dollar_vol": zscore(np.log1p(dollar)),
        "vol_ratio": zscore(v / v.rolling(20).mean()),
        "rv20": zscore(ret.rolling(20).std() * np.sqrt(252)),
        "rv60": zscore(ret.rolling(L).std() * np.sqrt(252)),
        "rsi14": rsi(ac) / 100 - 0.5,
        "macd_hist": macd_hist(ac) / ac,
        "beta_wti": rolling_beta(ret, log_diff(m["wti_spot"])),
        "beta_ng": rolling_beta(ret, log_diff(m["ng_spot"])),
        "beta_crack": rolling_beta(ret, crack.diff()),
    }
    if fund is not None:
        feats.update(fundamentals(fund, c, days))
    else:
        feats.update({col: pd.DataFrame(0.0, index=days, columns=TICKERS) for col in FUND_COLS})

    # trading, 60 days of history and 20 day ADV above 25M
    tradable = c.notna() & (adv20 > 25e6) & (c.notna().astype(float).rolling(L).sum() == L)
    for ticker, last in DELISTED.items():
        # deal is public months before, block the last month
        tradable.loc[tradable.index > pd.Timestamp(last) - pd.Timedelta(days=30), ticker] = False

    # after a delisting the last price is the final payoff
    p = ac.ffill()
    fwd = {f"fwd_{h}": np.log(p.shift(-h) / ac) for h in (5, 20, 60)}

    cols = {**feats, "tradable": tradable, **fwd}
    panel = pd.DataFrame({k: v.stack(future_stack=True) for k, v in cols.items()})
    panel.index.names = ["date", "ticker"]
    panel = panel.replace([np.inf, -np.inf], np.nan)
    panel["sector"] = panel.index.get_level_values("ticker").map(SECTOR_OF)
    return panel.reset_index()


def eia_surprise(stocks):
    # weekly change vs the same week of the last 5 years
    chg = stocks.diff()
    by_week = chg.groupby(chg.index.isocalendar().week)
    mean = by_week.transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    std = by_week.transform(lambda s: s.shift(1).rolling(5, min_periods=3).std())
    z = (chg - mean) / std
    # eia publish on wednesday the week that ends the friday before
    z.index = z.index + pd.Timedelta(days=5)
    return z


def global_features(market, eia, days, curves=None, rigs=None):
    m = on_days(market, days)
    g = pd.DataFrame(np.nan, index=days, columns=GLOBAL_COLS)
    g["crack_321"] = (2 * m["rbob"] * 42 + m["ho"] * 42 - 3 * m["wti"]) / 3
    g["wti_brent"] = m["wti"] - m["brent"]
    g["eia_crude_z"] = on_days(eia_surprise(eia["crude_stocks"]), days)
    g["eia_dist_z"] = on_days(eia_surprise(eia["dist_stocks"]), days)
    for col in ["ovx", "dxy", "breakeven", "tbill"]:
        g[col] = m[col]

    # these ones are not free, they come from optional csv files
    if curves is not None:
        cv = on_days(curves, days)
        g["wti_curve"] = (cv["CL1"] - cv["CL6"]) / cv["CL1"]
        g["brent_curve"] = (cv["CO1"] - cv["CO6"]) / cv["CO1"]
        g["ng_spread"] = (cv["NG1"] - cv["NG3"]) / cv["NG1"]
    if rigs is not None:
        g["rigs"] = on_days(rigs["rigs"], days)
    return g
