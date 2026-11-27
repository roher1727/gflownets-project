# energy universe for the portfolio gflownet (spec section 2)
# the cash node is SHV, we use the 3m tbill rate as its return

import csv
from pathlib import Path

# Keep the action space, portfolio caps and SEC inputs on the same universe.
SECTORS = {}
CIK = {}
REPORTING_CURRENCY = {}
with Path(__file__).with_suffix(".csv").open(newline="") as f:
    for row in csv.DictReader(f):
        ticker = row["ticker"]
        SECTORS.setdefault(row["sector"], []).append(ticker)
        if row["cik"]:
            CIK[ticker] = int(row["cik"])
            REPORTING_CURRENCY[ticker] = row["reporting_currency"]

# acquired names and their last trading day
# yahoo does not have these tickers anymore, prices go in data/raw/delisted/<TICKER>.csv
DELISTED = {
    "PXD": "2024-05-02",  # bought by XOM
    "MRO": "2024-11-21",  # bought by COP
    "HES": "2025-07-17",  # bought by CVX
    "CTRA": "2026-05-06",  # merged with DVN on 2026-05-07
}

TICKERS = [t for names in SECTORS.values() for t in names]
SECTOR_OF = {t: s for s, names in SECTORS.items() for t in names}
