# gflownets-project

Generative Flow Nets - Seminar 2026

## data pipeline (energy portfolio)

Data for the energy gflownet, sections 2 and 3 of the spec.

install:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run from the repo folder. The first command backfills the four delisted tickers with a Tiingo key. If you skip it, any delisted ticker without price history stays masked.

```
TIINGO_API_KEY=your_key .venv/bin/python -m pipeline.delisted
.venv/bin/python -m pipeline.download
.venv/bin/python -m pipeline.fundamentals
.venv/bin/python -m pipeline.build
```

use:

```python
from pipeline.loader import EnergyData

data = EnergyData(horizon=20)  # 5 or 20
s = data.snapshot("2024-06-28")
# s["X"] (N, 60, 16), s["G"] (60, 12), s["Sigma"] (N, N), s["M"] (N,), s["fwd"] (N,), s["rf"]

for fold in data.splits():  # 5y train (expanding), 6m val, 6m test, 20 days purge
    fold["train"], fold["val"], fold["test"]
```

Each rebuilt snapshot has **250 tickers plus a separate cash action**. There are 224 companies and 26 funds. The original 39 instruments are included. The additions span oil and gas, electric and gas utilities, power equipment, renewables, storage and charging, nuclear, coal and tanker shipping. The ticker order and sector assignments come from [the universe file](pipeline/universe.csv).

The number of available stocks and funds varies by date. A ticker needs 60 consecutive trading days of prices and 20-day average dollar volume above $25 million. The mask also excludes the last month before a known delisting. Inspect the choices on a training date with `int(s["M"].sum())`. The fixed research universe was selected retrospectively, so historical results are subject to survivorship bias.

If you have the 39-ticker dataset, rerun the download, fundamentals and build commands above before training. Retrain saved policies for the new action dimension.

asset features: log_ret, oc_ret, hl_range, dollar_vol, vol_ratio, rv20, rv60, rsi14, macd_hist, beta_wti, beta_ng, beta_crack, ev_ebitdax, fcf_yield, nd_ebitda, sh_yield

global features: wti_curve, brent_curve, crack_321, ng_spread, wti_brent, eia_crude_z, eia_dist_z, rigs, ovx, dxy, breakeven, tbill

### env and reward (spec sections 4 and 5)

```python
from model.env import PortfolioEnv, K
from model.reward import utility, log_reward

env = PortfolioEnv(data.sectors, s["M"])
state = env.reset(batch)  # (batch, N+1), last one is cash
for t in range(K):
    mask = env.mask(state)  # logits = -inf where mask is False
    # action = sample from your policy
    state = env.step(state, action)
    # env.log_pb(state) for the tb loss
logR = log_reward(utility(env.weights(state), s), beta)
```

sharpe is over the horizon, not annual (with the annual one about 25% of U hit the clip at 5). cvar is daily. lam_cvar and lam_hhi are not in the spec, 20 and 10 for now (with 10 and 1 they did almost nothing). with this scale beta should be around 8.

The timings and training results below were measured on the original 39-ticker universe.

`python -m model.tb_check` trains a small mlp with tb on one day to check that env and reward work together (about 15s, U goes from -1.7 random to -1.1).

`python -m model.grid` does the same for lam_cvar (0, 10, 20, 40), lam_hhi (0, 5, 10, 20) and beta (4, 8, 16) on 6 days (about 15 min). what we got: beta 4 is almost random, beta 16 does not converge and with lam_hhi=0 it can collapse to cash, beta 8 with lam_cvar 20-40 and lam_hhi 5-10 looks good. lam_hhi does not add many names (the 15% and 40% caps already do that) but tb trains better with it. this is in sample, the final values have to be chosen on the val folds with the real model.

### gflownet library

the [gflownet library](https://github.com/alexhernandezgarcia/gflownet) is in requirements.txt (it installs torch 2.5.1). `model/gfn_env.py` has the same env and reward written for it (`Portfolio` and `PortfolioProxy`), so we can use their agent, losses and policies.

`python -m model.gfn_train` trains their tb agent on one day with the config in `model/gfn.yaml`. values can be changed from the command line, e.g. `python -m model.gfn_train gflownet.optimizer.n_train_steps=100 proxy.date=2023-06-30`.

### sources

- Listed symbols were checked against the [Nasdaq Trader symbol directory](https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt). The universe file pins the research universe and its SEC issuer identifiers.
- prices: yahoo, delisted ones (PXD, MRO, HES, CTRA) from tiingo
- futures front month and dxy: yahoo
- spot prices for betas, ovx, breakeven, tbill: FRED
- crude and distillate stocks, rig count (monthly): EIA
- fundamentals: SEC EDGAR company facts

we dont have the futures curves (CL6, CO6, NG3), if someone has them put `data/raw/curves.csv` with columns date, CL1, CL6, CO1, CO6, NG1, NG3. if not wti_curve, brent_curve and ng_spread are 0. same for weekly rigs from baker hughes in `data/raw/rigs.csv` (date, rigs).

### notes

- betas with spot prices so no roll jumps
- EIA from the wednesday release, fundamentals from the day after the filing, monthly rigs from the 1st of next month
- global features are not normalized
- fundamentals are last 4 quarters, or the full year when the quarters dont add up. if a company has two tags for the same balance item we use the one it uses more
- SHEL, TTE and BP come from their 20-F and 6-K (ifrs), only from 2018, before that they get 0 (sector median). BP has no share count in the sec data so it only has nd_ebitda. one SHEL adr is 2 shares and one BP adr is 6
- CAD-reporting companies use the FRED rate (DEXCAUS) on the filing day to convert fundamentals to USD. Funds and missing filings use the sector-median feature value of zero
- PSX and COP use their own tags for capex and pretax income, we use investing cash flow and net income + taxes
