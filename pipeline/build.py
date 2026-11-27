# builds data/processed from data/raw
# run from the repo folder: python -m pipeline.build

from pathlib import Path

import pandas as pd

from pipeline.features import asset_features, global_features
from pipeline.universe import DELISTED, TICKERS

RAW = Path("data/raw")
OUT = Path("data/processed")


def read_optional(name, **kwargs):
    # data we dont have for free (futures curves, rig counts, fundamentals)
    path = RAW / name
    if not path.exists():
        print(f"warning: {path} not found, these features will be 0")
        return None
    return pd.read_csv(path, **kwargs)


if __name__ == "__main__":
    prices = pd.read_parquet(RAW / "prices.parquet")
    observed = prices.dropna(subset=["close", "adj_close"])["ticker"].unique()
    missing = set(TICKERS).difference(DELISTED, observed)
    if missing:
        print("warning: no price history for " + ", ".join(sorted(missing))
              + ". These tickers will be masked. Run python -m pipeline.download to refresh prices.")
    market = pd.read_parquet(RAW / "market.parquet")
    eia = pd.read_parquet(RAW / "eia.parquet")
    fund = read_optional("fundamentals.csv")
    curves = read_optional("curves.csv", index_col="date", parse_dates=True)
    # weekly baker hughes if you have it, if not the monthly one from eia
    rigs_file = "rigs.csv" if (RAW / "rigs.csv").exists() else "rigs_monthly.csv"
    rigs = read_optional(rigs_file, index_col="date", parse_dates=True)

    # nyse trading days, XLE trades all of them
    days = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == "XLE", "date"].unique()), name="date")

    OUT.mkdir(parents=True, exist_ok=True)
    assets = asset_features(prices, market, days, fund)
    assets.to_parquet(OUT / "asset_daily.parquet", index=False)
    glob = global_features(market, eia, days, curves, rigs)
    glob.to_parquet(OUT / "global_daily.parquet")
    print("assets:", assets.shape, "global:", glob.shape)
