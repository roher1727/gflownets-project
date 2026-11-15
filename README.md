# gflownets-project

Generative Flow Nets - Seminar 2026

## Energy portfolio data pipeline

Data for the energy sector portfolio GFlowNet (spec sections 2 and 3).

### Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Run

From the repo folder:

```
.venv/bin/python -m pipeline.download       # raw data -> data/raw
.venv/bin/python -m pipeline.fundamentals   # sec edgar -> data/raw/fundamentals.csv
.venv/bin/python -m pipeline.build          # features -> data/processed
```

### Use

```python
from pipeline.loader import EnergyData

data = EnergyData(horizon=20)  # horizon 5 or 20
s = data.snapshot("2024-06-28")
s["X"]      # (N, 60, 16) asset features
s["G"]      # (60, 12) global energy context
s["Sigma"]  # (N, N) ledoit-wolf covariance, annualized
s["M"]      # (N,) tradability mask
s["fwd"]    # (N,) forward log returns
s["rf"]     # 3m tbill rate, return of the cash node (SHV)
```

`data.tickers` and `data.sectors` give the order of the N assets. N is fixed (39), names that are not trading on T have `M = False`.

Walk forward splits (5 years train expanding, 6 months val, 6 months test, 20 days purge):

```python
for fold in data.splits():
    fold["train"], fold["val"], fold["test"]  # lists of dates for snapshot()
```

### Features

Asset (16): `log_ret, oc_ret, hl_range, dollar_vol, vol_ratio, rv20, rv60, rsi14, macd_hist, beta_wti, beta_ng, beta_crack, ev_ebitdax, fcf_yield, nd_ebitda, sh_yield`

Global (12): `wti_curve, brent_curve, crack_321, ng_spread, wti_brent, eia_crude_z, eia_dist_z, rigs, ovx, dxy, breakeven, tbill`

### Data sources

| data | source |
|---|---|
| stock and ETF prices | yahoo finance |
| front month futures CL, BZ, NG, RB, HO and DXY | yahoo finance |
| spot WTI, Henry Hub, NYH gasoline and ULSD (for betas) | FRED |
| OVX, 10y breakeven, 3m tbill | FRED |
| crude and distillate weekly stocks | EIA |
| US oil and gas rig count (monthly average of baker hughes) | EIA |
| fundamentals from 10-Q and 10-K | SEC EDGAR (xbrl company facts) |

Not free, put them in `data/raw/` if you have them (if not the features are 0):

- `curves.csv`: `date, CL1, CL6, CO1, CO6, NG1, NG3`
- `rigs.csv`: `date, rigs` (baker hughes US total, weekly on friday), if it is there it is used instead of the monthly one from eia
- `delisted/<TICKER>.csv`: `Date, Open, High, Low, Close, Adj Close, Volume` for PXD, MRO, HES and CTRA, yahoo does not have them anymore

### Notes

- Betas use spot prices so there are no futures roll jumps.
- EIA data is used from the wednesday release, fundamentals from the day after the filing.
- The rig count from eia is monthly, the value of a month is used from the 1st of the next month. The spec asks weekly but baker hughes blocks downloads by script.
- Global features are not normalized.
- Fundamentals are trailing 12 months (last 4 quarters), the ratios use the price of each day.
- SHEL, TTE, BP (20-F, ifrs) and ENB (reports in CAD) have no fundamentals, they get 0 (sector median).
- PSX and COP use their own xbrl tags for capex and income before taxes, then we use the investing cash flow for capex and net income + taxes for ebit.
