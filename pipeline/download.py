# downloads the raw data to data/raw
# run from the repo folder: python -m pipeline.download

import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from pipeline.universe import DELISTED, FIRST_DAY, TICKERS

START = "2012-01-01"
RAW = Path("data/raw")

# front month futures (not adjusted) and dollar index
YAHOO = {
    "CL=F": "wti",
    "BZ=F": "brent",
    "NG=F": "ng",
    "RB=F": "rbob",
    "HO=F": "ho",
    "DX-Y.NYB": "dxy",
}

# spot prices are for the betas, they dont have roll jumps
FRED = {
    "DCOILWTICO": "wti_spot",
    "DHHNGSP": "ng_spot",
    "DGASNYH": "gasoline_spot",
    "DDFUELNYH": "ulsd_spot",
    "OVXCLS": "ovx",
    "T10YIE": "breakeven",
    "DTB3": "tbill",
}

# weekly stocks in thousand barrels
EIA = {
    "crude_stocks": "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls",
    "dist_stocks": "https://www.eia.gov/dnav/pet/hist_xls/WDISTUS1w.xls",
}

# us oil and gas rigs, monthly average of the baker hughes weekly count
# the weekly file from baker hughes can not be downloaded with a script, eia has the monthly one
RIGS = "https://www.eia.gov/dnav/ng/hist_xls/E_ERTRR0_XR0_NUS_Cm.xls"


def clean_cols(df):
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    return df


def download_prices():
    # yahoo reuses old tickers for new companies, so the delisted ones only come from tiingo
    active = [t for t in TICKERS if t not in DELISTED]
    data = yf.download(active, start=START, auto_adjust=False, progress=False, threads=False)
    prices = clean_cols(data.stack(level="Ticker", future_stack=True).reset_index())
    prices = prices.dropna(subset=["close"])

    for ticker, last in DELISTED.items():
        path = RAW / "delisted" / f"{ticker}.csv"
        if not path.exists():
            print(f"warning: no prices for {ticker}, put them in {path}")
            continue
        old = clean_cols(pd.read_csv(path, parse_dates=["Date"]))
        old["ticker"] = ticker
        # tiingo has some stray rows after the last day
        prices = pd.concat([prices, old[old.date <= last]])

    for ticker, first in FIRST_DAY.items():
        prices = prices[(prices.ticker != ticker) | (prices.date >= first)]

    return prices[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]]


def download_market():
    data = yf.download(list(YAHOO), start=START, auto_adjust=False, progress=False, threads=False)
    market = data["Close"].rename(columns=YAHOO)

    fred = {}
    for sid, name in FRED.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        fred[name] = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]

    market = market.join(pd.DataFrame(fred), how="outer")
    market = market.loc[START:]
    market.index.name = "date"
    market.columns.name = None
    return market


def download_eia():
    series = {}
    for name, url in EIA.items():
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        df = pd.read_excel(io.BytesIO(r.content), sheet_name="Data 1", skiprows=2)
        series[name] = df.set_index("Date").iloc[:, 0]
    eia = pd.DataFrame(series)
    eia.index.name = "date"
    return eia


def download_rigs():
    r = requests.get(RIGS, timeout=60)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="Data 1", skiprows=2)
    # the average of a month is known when the month ends, use it from the 1st of the next month
    df["date"] = df["Date"] + pd.offsets.MonthBegin(1)
    df["rigs"] = df.iloc[:, 1]
    return df.loc[df["date"] >= START, ["date", "rigs"]]


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    download_prices().to_parquet(RAW / "prices.parquet", index=False)
    download_market().to_parquet(RAW / "market.parquet")
    download_eia().to_parquet(RAW / "eia.parquet")
    download_rigs().to_csv(RAW / "rigs_monthly.csv", index=False)
    print("done")
