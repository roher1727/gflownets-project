# experiments

all runs up to 2026-11-28 (A to E). each csv has one row per rebalance and method (date, method, excess return over the tbill, hhi, turnover), `model.benchmarks.summary(df, horizon)` gives the tables below.

## same in every run

- universe: 148 names (142 energy stocks + 6 etfs, 57 delisted). each date only the tradable ones (about 85): trading that day, 60 days of history, 20 day ADV above 25M
- test: out of sample, test windows of the 18 walk forward folds (5y train expanding, 6m val, 6m test, purge = horizon), 2017-10 to 2026-09
- rebalance every horizon days (95 rebalances with h=20, 434 with h=5), 10 bps per unit of turnover, start from cash
- caps: 15% per name, 40% per sector, cash has no cap (1/N and inverse vol do not use the sector cap)
- reward: R = exp(8 * clip(U, -5, 5)), U = sharpe over h - 20 * cvar95 (daily, last 60 days) - lam_hhi * hhi
- sharpe in the tables is annual: mean / std * sqrt(252 / h)

## A. benchmarks

`python -m model.benchmarks`. 1/N, inverse vol, max sharpe (ledoit wolf) and mean-cvar with skfolio, only the last 60 days of returns. max sharpe and mean-cvar go all cash when no capped portfolio beats the tbill.

| | 39 names h=20 | 39 names h=5 | 148 names h=20 | 148 names h=5 |
|---|---|---|---|---|
| 1/N | 0.45 | 0.45 | 0.41 | 0.37 |
| inverse vol | 0.43 | 0.44 | 0.41 | 0.41 |
| max sharpe | 0.16 | 0.48 | 0.17 | 0.24 |
| mean cvar | 0.24 | 0.44 | 0.17 | 0.11 |

with 39 names (old universe, almost no bankrupt names) everything looks better, 1/N max dd goes from 67% to 74% with 148. max sharpe at h=5 with 39 names was good because it went to cash 18 times in the sell offs, with 148 names only 6 times.

## B. gflownet per date

`python -m model.gfn_backtest <h> <K>`. a new gflownet on each rebalance date. mlp 128x2 that only sees the parcels (n/K, t/K), tb, 1000 steps, batch 64, lam_hhi 10. the reward only sees the past: fwd = mean of the last 60 days * h. gfn mean = mean of 1000 samples, gfn best = sample with the best past U.

| run | names | h | K | gfn mean | gfn best | 1/N | file |
|---|---|---|---|---|---|---|---|
| B1 | 39 | 20 | 20 (5%) | 0.41 | 0.33 | 0.45 | b1_gfn_date_39_h20_k20.csv |
| B2 | 39 | 5 | 20 (5%) | 0.43 | 0.22 | 0.45 | b2_gfn_date_39_h5_k20.csv |
| B3 | 148 | 20 | 20 (5%) | 0.38 | 0.30 | 0.41 | b3_gfn_date_148_h20_k20.csv |
| B4 | 148 | 5 | 20 (5%) | 0.39 | 0.22 | 0.37 | b4_gfn_date_148_h5_k20.csv |
| B5 | 148 | 20 | 100 (1%) | 0.41 | 0.35 | 0.41 | b5_gfn_date_148_h20_k100.csv |

gfn mean is almost 1/N in all of them (hhi 0.012-0.028, same as 1/N). with 1% parcels it can spread over all the names and it is the same as 1/N. gfn best chases the noise of the last 60 days.

## C. multi date gflownet (v1)

`python -m model.cond_gfn 20 100`. one policy per fold trained on all its train dates with the real fwd return as reward, val U picks the checkpoint. first fold 2000 steps, the next ones 500 starting from the last model, 8 dates x 16 trajectories per step, K=100, h=20, lam_hhi 10. the same small net scores each asset from 19 features (16 of the pipeline on the last day, momentum 20 and 60, has fundamentals) + sector + 12 global features, logZ depends on the date. ridge top 20 is a ridge on the 19 asset features that buys the best 20 names with 5% each.

| | sharpe | max dd % | hhi | turnover |
|---|---|---|---|---|
| 1/N | 0.41 | 74.4 | 0.012 | 0.12 |
| cond gfn | 0.40 | 73.6 | 0.012 | 0.16 |
| ridge top 20 | 0.29 | 70.8 | 0.050 | 0.56 |

files: c_cond_gfn_148_h20_k100.csv and .log (train loss, train U and val U every 250 steps).

cond gfn has correlation 1.00 with 1/N and 1.8% annual tracking error, the 90% block bootstrap interval of its sharpe minus 1/N is [-0.02, 0.01]. with lam_hhi 10 going from 1/N (hhi 0.012) to 20 names of 5% (hhi 0.05) costs about 0.38 of U on average, and the sharpe part is almost the same for both, so spreading is the best answer for this reward. ridge, with no hhi penalty, is worse than 1/N ([-0.27, 0.14]).

known problems of this run: the global features were normalized with all the dates (also test), and ridge did not get the global features.

## D. multi date v2, lam_hhi grid (148 names)

`python -m model.cond_gfn 20 100 <lam_hhi>`. same as C but: global features normalized only with the train days of each fold, 3 corr features (beta to XLE, mean corr with the others, mean corr with its sector, last 60 days) so 22 asset features, ridge also gets the global features, first fold 750 steps. val sharpe (same measure for every lam) is the mean over the 18 folds.

| lam_hhi | val sharpe | test sharpe | max dd % | hhi | turnover |
|---|---|---|---|---|---|
| 0 | 0.62 | 0.41 | 72.8 | 0.012 | 0.16 |
| 1 | 0.63 | 0.40 | 73.0 | 0.012 | 0.16 |
| 2 | 0.63 | 0.41 | 72.8 | 0.012 | 0.16 |
| 5 | 0.63 | 0.41 | 73.0 | 0.012 | 0.15 |
| 10 | 0.63 | 0.41 | 73.1 | 0.012 | 0.15 |
| 1/N | | 0.41 | 74.4 | 0.012 | 0.12 |
| ridge top 20 | | 0.34 | 68.0 | 0.050 | 0.56 |

files: d_cond_gfn_148_hhi<lam>.csv and .log

## E. only the 25 names with fundamentals

`python -m model.cond_gfn 20 100 <lam_hhi> 25`. same as D but the tradable mask only has the 25 names below (the benchmarks too), ridge buys the best 10 with 10% each.

| lam_hhi | val sharpe | test sharpe | max dd % | hhi | turnover |
|---|---|---|---|---|---|
| 0 | 0.70 | 0.44 | 64.6 | 0.042 | 0.09 |
| 1 | 0.70 | 0.45 | 64.7 | 0.042 | 0.09 |
| 2 | 0.70 | 0.45 | 64.3 | 0.042 | 0.09 |
| 5 | 0.70 | 0.45 | 64.4 | 0.042 | 0.09 |
| 10 | 0.71 | 0.45 | 64.3 | 0.041 | 0.09 |
| 1/N | | 0.49 | 66.4 | 0.041 | 0.03 |
| inverse vol | | 0.45 | 65.8 | 0.046 | 0.10 |
| max sharpe | | 0.23 | 73.5 | 0.207 | 1.07 |
| mean cvar | | 0.22 | 73.7 | 0.210 | 1.09 |
| ridge top 10 | | 0.37 | 64.5 | 0.100 | 0.84 |

files: e_cond_gfn_25_hhi<lam>.csv and .log

D and E: lam_hhi does not change anything, the val sharpe and the test portfolio are the same for 0 to 10 and the hhi is the one of 1/N. the reason is that cond gfn is the mean of 1000 samples: each sample can be concentrated but they pick different names, so the mean is spread like 1/N whatever lam is. with the 25 names with full fundamentals it is still not better than 1/N (0.45 vs 0.49) and ridge is worse again, so the fundamentals do not add a signal we can use at 20 days.

## what the features have

- the 12 price features are there for all names (99% of the days)
- 3 global features are always 0 (wti_curve, brent_curve, ng_spread, we dont have the futures curves)
- fundamentals only for the first 33 stocks, 25 of them have 3 of the 4 most of the days (AR CTRA DVN EOG EQT FANG HES MRO OXY PXD ENB EPD ET KMI OKE TRGP WMB MPC PBF PSX VLO HAL NOV COP XOM). the other 115 names get 0

## later code changes (not re-run yet)

runs C to E above were run before two later changes on main, so those csvs and logs are still from the v1/v2 mlp version:
- `model/reward.py` (`a32e8e1`): hhi now only sums over stock weights, cash is not penalized
- `model/cond_gfn.py` (`78afca8`): switched to a 60d conv1d + 4-head cross-asset attention encoder conditioned on `w_prev`, added a marginal risk term in step logits, prioritized replay buffer with off-policy tb + vargrad, beta annealing (4 -> 14), and `mean_weights` now averages the top 10% of 1000 samples by `log P_F - log P_B` (temp 0.75). note it dropped the 3 v2 corr features and normalizes G globally again.

## next

- re-run `model/cond_gfn.py` after those changes and compare against C to E (also check single random sample vs top-1 vs top-10% mean)
- F: multi date with h=5
- G: same check with the gflownet library (date in the state, vargrad with one date per batch)
