import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model.env import PortfolioEnv
from pipeline.features import ASSET_COLS, GLOBAL_COLS, L, asset_features
from pipeline.loader import EnergyData
from pipeline.universe import CIK, DELISTED, REPORTING_CURRENCY, SECTOR_OF, SECTORS, TICKERS


class TestPortfolioUniverse(unittest.TestCase):
    def test_universe_and_company_metadata(self):
        self.assertEqual(len(TICKERS), 250)
        self.assertEqual(len(set(TICKERS)), 250)
        self.assertNotIn("SHV", TICKERS)  # cash is a separate action
        self.assertTrue(DELISTED.keys() <= set(TICKERS))
        companies = set(TICKERS) - set(SECTORS["etfs"])
        self.assertEqual(CIK.keys(), companies)
        self.assertEqual(REPORTING_CURRENCY.keys(), companies)
        self.assertTrue(all(cik > 0 for cik in CIK.values()))
        self.assertEqual(set(REPORTING_CURRENCY.values()), {"CAD", "USD"})

    def test_price_panel_to_policy_mask(self):
        days = pd.bdate_range("2024-06-03", periods=L + 20, name="date")
        # GEV has liquid history, XLE has low volume and PXD is past its delisting.
        prices = pd.MultiIndex.from_product(
            [days, ["GEV", "XLE", "PXD"]], names=["date", "ticker"]
        ).to_frame(index=False)
        for field in ["open", "high", "low", "close", "adj_close"]:
            prices[field] = 100.0
        prices["volume"] = np.where(prices.ticker == "XLE", 100, 1_000_000)
        market = pd.DataFrame(1.0, index=days, columns=[
            "gasoline_spot", "ulsd_spot", "wti_spot", "ng_spot",
        ])
        panel = asset_features(prices, market, days)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            panel.to_parquet(folder / "asset_daily.parquet", index=False)
            pd.DataFrame(0.0, index=days, columns=GLOBAL_COLS).to_parquet(folder / "global_daily.parquet")
            data = EnergyData(folder)
            snap = data.snapshot(days[L - 1])

            # Older processed files still load with their original action order.
            legacy = panel[panel.ticker.isin(["GEV", "XLE"])]
            legacy.to_parquet(folder / "asset_daily.parquet", index=False)
            with self.assertWarnsRegex(UserWarning, "Loaded 2 tickers"):
                archived = EnergyData(folder)
            self.assertEqual(archived.tickers, list(legacy.ticker.unique()))
        self.assertEqual(data.tickers, TICKERS)
        self.assertEqual(data.sectors, [SECTOR_OF[t] for t in TICKERS])
        self.assertEqual(snap["X"].shape, (250, L, len(ASSET_COLS)))
        self.assertEqual(snap["Sigma"].shape, (250, 250))
        self.assertEqual(snap["fwd"].shape, (250,))
        env = PortfolioEnv(data.sectors, snap["M"])
        mask = env.mask(env.reset(1))[0]
        self.assertEqual(tuple(mask.shape), (251,))
        self.assertEqual(mask.nonzero().flatten().tolist(), [TICKERS.index("GEV"), 250])
