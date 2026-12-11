# gflownets-project

Generative Flow Nets - Seminar 2026

## data pipeline (energy portfolio)

Data for the energy gflownet, sections 2 and 3 of the spec.

install:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

run from the repo folder (delisted needs a free tiingo account, the key is in account > api):

```
TIINGO_API_KEY=your_key .venv/bin/python -m pipeline.delisted
.venv/bin/python -m pipeline.download
.venv/bin/python -m pipeline.fundamentals
.venv/bin/python -m pipeline.build
```

use:

```python
from pipeline.loader import EnergyData

data = EnergyData(horizon=20)  # 5, 20 or 60
s = data.snapshot("2024-06-28")
# s["X"] (N, 60, 16), s["G"] (60, 12), s["Sigma"] (N, N), s["M"] (N,), s["fwd"] (N,), s["rf"]

for fold in data.splits():  # 5y train (expanding), 6m val, 6m test, purge = horizon
    fold["train"], fold["val"], fold["test"]
```

N = 148 always (`data.tickers`, `data.sectors`): 142 energy stocks and 6 etfs, 57 of them are delisted (bought or bankrupt) so the backtest has no survivorship bias. if a name is not trading that day, or its 20 day ADV is below 25M, M is False. about 85 names are tradable each day.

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

sharpe is over the horizon, not annual (with the annual one about 25% of U hit the clip at 5). cvar is daily. hhi is computed on stock weights only (cash is excluded). lam_cvar and lam_hhi are not in the spec, 20 and 10 for now (with 10 and 1 they did almost nothing). with this scale beta should be around 8.

`python -m model.tb_check` trains a small mlp with tb on one day to check that env and reward work together (about 15s, U goes from -1.7 random to -1.1).

`python -m model.grid` does the same for lam_cvar (0, 10, 20, 40), lam_hhi (0, 5, 10, 20) and beta (4, 8, 16) on 6 days (about 15 min). what we got: beta 4 is almost random, beta 16 does not converge and with lam_hhi=0 it can collapse to cash, beta 8 with lam_cvar 20-40 and lam_hhi 5-10 looks good. lam_hhi does not add many names (the 15% and 40% caps already do that) but tb trains better with it. this is in sample, the final values have to be chosen on the val folds with the real model.

### gflownet library

the [gflownet library](https://github.com/alexhernandezgarcia/gflownet) is in requirements.txt (it installs torch 2.5.1). `model/gfn_env.py` has the same env and reward written for it (`Portfolio` and `PortfolioProxy`), so we can use their agent, losses and policies.

`python -m model.gfn_train` trains their tb agent on one day with the config in `model/gfn.yaml`. values can be changed from the command line, e.g. `python -m model.gfn_train gflownet.optimizer.n_train_steps=100 proxy.date=2023-06-30`.

### benchmarks

`python -m model.benchmarks` runs 4 classic portfolios with [skfolio](https://skfolio.org): 1/N, inverse vol, max sharpe and mean-cvar. they only use the past 60 days of returns, max sharpe and mean-cvar have the same caps as the env (15% per name, 40% per sector). it rebalances every 20 days on the test dates of all the folds (out of sample) and uses fwd only to measure, with 10 bps of cost.

what we got with the 148 names (95 rebalances, 2017-10 to 2026-09, returns per 20 days):

- 1/N: mean 1.43%, sharpe 0.41, max dd 74%
- inverse vol: mean 1.29%, sharpe 0.41, max dd 71%
- max sharpe: mean 0.51%, sharpe 0.17, max dd 72%
- mean-cvar: mean 0.50%, sharpe 0.17, max dd 75%

with the old 39 names 1/N had sharpe 0.45 and max dd 67%, most of the difference is the bankrupt names that were missing. when no capped portfolio beats the tbill in the last 60 days max sharpe and mean-cvar go all cash. to compare the gflownet pass it as `backtest(data, dates, extra={"gfn": f})` with `f(snapshot) -> weights (N+1,)`.

### gflownet backtest

`python -m model.gfn_backtest 20 100` trains a gflownet on each rebalance date (horizon 20, 100 parcels of 1%, the caps stay 15% and 40%). the reward only sees the past: fwd is the mean of the last 60 days times the horizon. it compares the mean of 1000 samples and the best sample with the benchmarks. with 148 names and 20 days: 5% parcels sharpe 0.38, 1% parcels 0.41, almost the same portfolio as 1/N.

`python -m model.cond_gfn 20 100` is the multi date version: one policy per fold trained on all its train dates with the real fwd return as reward, val picks the checkpoint, compared against ridge top 20 on the same features. the current version uses a temporal conv1d + cross-asset attention encoder conditioned on previous weights, a marginal risk term in step logits, a prioritized replay buffer with off-policy TB + VarGrad, beta annealing (4 -> 14), and averages the top 10% of samples by `log P_F - log P_B`. experiment logs and tables for the earlier runs (A to E) are in `results/README.md`.

### sources

- prices: yahoo, delisted ones (57 names) from tiingo. yahoo reuses old tickers for new companies so the delisted ones only come from tiingo, CHRD starts in 2020-11 (before that yahoo has the old oasis)
- futures front month and dxy: yahoo
- spot prices for betas, ovx, breakeven, tbill: FRED
- crude and distillate stocks, rig count (monthly): EIA
- fundamentals: SEC EDGAR company facts

we dont have the futures curves (CL6, CO6, NG3), if someone has them put `data/raw/curves.csv` with columns date, CL1, CL6, CO1, CO6, NG1, NG3. if not wti_curve, brent_curve and ng_spread are 0. same for weekly rigs from baker hughes in `data/raw/rigs.csv` (date, rigs).

### notes

- betas with spot prices so no roll jumps
- EIA from the wednesday release, fundamentals from the day after the filing, monthly rigs from the 1st of next month
- global features are not normalized
- fundamentals are only for the first 33 stocks, the other 109 and the etfs get 0 (sector median)
- fundamentals are last 4 quarters, or the full year when the quarters dont add up. if a company has two tags for the same balance item we use the one it uses more
- SHEL, TTE and BP come from their 20-F and 6-K (ifrs), only from 2018, before that they get 0 (sector median). BP has no share count in the sec data so it only has nd_ebitda. one SHEL adr is 2 shares and one BP adr is 6
- ENB reports in CAD, we pass it to USD with the FRED rate (DEXCAUS) of the filing day
- PSX and COP use their own tags for capex and pretax income, we use investing cash flow and net income + taxes

## thompson sampling gflownet

`model/ts_gfn.py` implements TS-GFN (Rector-Brooks et al., 2023) on single-date snapshots of `PortfolioEnv` to compare against standard TB-GFN. `model/ts_gfn_exact.py` checks exact TV distance and `logZ` error on a small 3-asset synthetic universe. plots are in `ts_gfn_comparison.ipynb`.

```
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/benchmark_ts_gfn_exact.py
```

## GRID

`GRID/` is copied from [anony-sub-papers/GRID](https://github.com/anony-sub-papers/GRID) for macro tail-risk scenario generation. see `GRID/README.md` for install and usage (it has its own `pyproject.toml` and uses a local mlflow server).
