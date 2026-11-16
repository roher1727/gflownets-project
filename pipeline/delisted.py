# prices of the delisted names from tiingo (yahoo dont have them)
# TIINGO_API_KEY=your_key python -m pipeline.delisted

import os

import pandas as pd
import requests

from pipeline.download import RAW, START
from pipeline.universe import DELISTED

URL = "https://api.tiingo.com/tiingo/daily/{}/prices"


def tiingo_prices(ticker, key):
    headers = {"Authorization": f"Token {key}"}
    r = requests.get(URL.format(ticker), params={"startDate": START}, headers=headers, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

    # yahoo close is adjusted by splits, tiingo no
    split = df["splitFactor"][::-1].cumprod()[::-1].shift(-1, fill_value=1)
    out = pd.DataFrame({"Date": df["date"]})
    for col in ["open", "high", "low", "close"]:
        out[col.capitalize()] = df[col] / split
    out["Adj Close"] = df["adjClose"]
    out["Volume"] = df["volume"] * split
    return out


if __name__ == "__main__":
    key = os.environ["TIINGO_API_KEY"]
    (RAW / "delisted").mkdir(parents=True, exist_ok=True)
    for ticker in DELISTED:
        df = tiingo_prices(ticker, key)
        df.to_csv(RAW / "delisted" / f"{ticker}.csv", index=False)
        print(ticker, len(df), "days, last", df["Date"].max().date())
