# gives the 5 arrays of the spec (section 3.3) for a date T

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from pipeline.features import ASSET_COLS, GLOBAL_COLS, L
from pipeline.universe import SECTOR_OF


class EnergyData:
    def __init__(self, folder="data/processed", horizon=20):
        assets = pd.read_parquet(f"{folder}/asset_daily.parquet").set_index(["date", "ticker"])
        glob = pd.read_parquet(f"{folder}/global_daily.parquet")
        self.days = glob.index
        self.horizon = horizon
        self.tickers = list(assets.index.unique("ticker"))
        self.sectors = [SECTOR_OF[t] for t in self.tickers]

        assets = assets.reindex(pd.MultiIndex.from_product([self.days, self.tickers]))
        D, N = len(self.days), len(self.tickers)
        self.X = assets[ASSET_COLS].to_numpy(np.float32).reshape(D, N, len(ASSET_COLS))
        self.M = assets["tradable"].eq(True).to_numpy().reshape(D, N)
        self.fwd = assets[f"fwd_{horizon}"].to_numpy(np.float32).reshape(D, N)
        self.G = glob[GLOBAL_COLS].to_numpy(np.float32)
        self.rf = glob["tbill"].to_numpy() / 100

    def dates(self):
        # dates with a full lookback window
        return self.days[L - 1:]

    def splits(self, train_years=5, months=6, purge=20):
        # expanding walk forward (spec section 5): train from the start, then 6 months val
        # and 6 months test. we drop the first `purge` days of val and test so the
        # forward returns of the end of train (and val) do not overlap with them
        days = self.dates()[:-self.horizon]  # last days have no forward return yet
        folds = []
        end = days[0] + pd.DateOffset(years=train_years)
        while end + pd.DateOffset(months=2 * months) <= days[-1]:
            val_end = end + pd.DateOffset(months=months)
            test_end = val_end + pd.DateOffset(months=months)
            folds.append({
                "train": days[days < end],
                "val": days[(days >= end) & (days < val_end)][purge:],
                "test": days[(days >= val_end) & (days < test_end)][purge:],
            })
            end = end + pd.DateOffset(months=months)
        return folds

    def snapshot(self, T):
        t = self.days.get_loc(pd.Timestamp(T))
        if t < L - 1:
            raise ValueError("not enough history for this date")
        window = slice(t - L + 1, t + 1)
        returns = np.nan_to_num(self.X[window, :, 0])  # (L, N)
        sigma = LedoitWolf().fit(returns).covariance_ * 252
        return {
            "X": np.nan_to_num(self.X[window]).transpose(1, 0, 2),  # (N, L, 16)
            "G": np.nan_to_num(self.G[window]),  # (L, 12)
            "Sigma": sigma.astype(np.float32),  # (N, N)
            "M": self.M[t],  # (N,)
            "fwd": self.fwd[t],  # (N,) nan in the last days, no future yet
            "rf": float(np.nan_to_num(self.rf[t])),
        }
