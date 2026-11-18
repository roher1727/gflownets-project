# downloads fundamentals from sec edgar (xbrl company facts) to data/raw/fundamentals.csv
# run from the repo folder: python -m pipeline.fundamentals
# SHEL, TTE and BP file 20-F and 6-K with ifrs tags (only from 2018), ENB reports in CAD

import time

import pandas as pd
import requests

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
HEADERS = {"User-Agent": "gflownets-project research"}

CIK = {
    "XOM": 34088, "CVX": 93410, "COP": 1163165,
    "EOG": 821189, "DVN": 1090012, "FANG": 1539838, "OXY": 797468, "CTRA": 858470,
    "EQT": 33213, "AR": 1433270, "HES": 4447, "PXD": 1038357, "MRO": 101778,
    "MPC": 1510295, "VLO": 1035002, "PSX": 1534701, "DINO": 1915657, "PBF": 1534504,
    "SHEL": 1306965, "TTE": 879764, "BP": 313807, "ENB": 895728,
    "KMI": 1506307, "WMB": 107263, "OKE": 1039684, "EPD": 1061219, "ET": 1276187, "TRGP": 1389170,
    "SLB": 87347, "HAL": 45012, "BKR": 1701605, "NOV": 1021860, "FTI": 1681459,
}
# ordinary shares per adr, the price we have is the adr
ADR = {"SHEL": 2, "BP": 6}

# companies use different xbrl tags for the same thing, first one in the list wins
FLOWS = {
    "ebit": [
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "ProfitLossFromOperatingActivities",
        "ProfitLossBeforeTax",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "taxes": ["IncomeTaxExpenseBenefit", "IncomeTaxExpenseContinuingOperations"],
    "dda": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "Depreciation",
        "DepreciationAmortisationAndImpairmentLossReversalOfImpairmentLossRecognisedInProfitOrLoss",
        "AdjustmentsForDepreciationAndAmortisationExpenseAndImpairmentLossReversalOfImpairmentLossRecognisedInProfitOrLoss",
        "DepreciationAndAmortisationExpense",
    ],
    "exploration": ["ExplorationExpense"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "CashFlowsFromUsedInOperatingActivities",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireOilAndGasPropertyAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOilAndGasProperty",
        "PaymentsToExploreAndDevelopOilAndGasProperties",
        "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
        "PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets",
    ],
    "dividends": [
        "PaymentsOfDividends",
        "PaymentsOfDividendsCommonStock",
        "PaymentsOfOrdinaryDividends",
        "PaymentsOfCapitalDistribution",
        "DistributionMadeToLimitedPartnerCashDistributionsPaid",
        "DividendsCommonStock",
        "DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities",
        "DividendsPaidClassifiedAsFinancingActivities",
    ],
    "buybacks": [
        "PaymentsForRepurchaseOfCommonStock",
        "PaymentsForRepurchaseOfCommonUnits",
        "PaymentsForRepurchaseOfEquity",
        "PaymentsToAcquireOrRedeemEntitysShares",
    ],
    "investing": [
        "NetCashProvidedByUsedInInvestingActivities",
        "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
        "CashFlowsFromUsedInInvestingActivities",
    ],
}
BALANCE = {
    "debt_lt": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebt",
        "LongtermBorrowings",
        "NoncurrentPortionOfNoncurrentBorrowings",
    ],
    "debt_st": [
        "DebtCurrent",
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings",
        "ShorttermBorrowings",
    ],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalents",  # ifrs, before Cash because there Cash is only the cash on hand
        "Cash",
    ],
}
SHARES = [
    "EntityCommonStockSharesOutstanding",
    "CommonStockSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "WeightedAverageShares",
    "NumberOfSharesIssued",
]


def get_facts(facts, tags, unit="USD"):
    rows = []
    for i, tag in enumerate(tags):
        for f in facts.get(tag, {}).get("units", {}).get(unit, []):
            if f.get("form") in ("10-Q", "10-K", "6-K", "20-F", "40-F"):
                rows.append([f.get("start"), f["end"], f["val"], f["accn"], f["filed"], i])
    df = pd.DataFrame(rows, columns=["start", "end", "val", "accn", "filed", "priority"])
    for col in ["start", "end", "filed"]:
        df[col] = pd.to_datetime(df[col])
    # only the current period of each filing, not the old comparatives
    return df[df["end"] == df.groupby("accn")["end"].transform("max")]


def ttm(df):
    # 10-Q flows are year to date, we make them quarters and sum the last 4
    df = df.dropna(subset=["start"]).copy()
    df["days"] = (df["end"] - df["start"]).dt.days
    # full year values are already ttm, we use them when the quarters dont work (TTE has no 9 months)
    year = df[df["days"].between(350, 380)].sort_values("priority").drop_duplicates("accn")
    year = year.sort_values("filed").drop_duplicates("end").set_index("filed")["val"]

    df = df.sort_values(["priority", "days"], ascending=[True, False]).drop_duplicates("accn")
    df = df.sort_values("filed").drop_duplicates(["start", "end"]).sort_values("end")
    prev_end = df.groupby("start")["end"].shift(1).fillna(df["start"])
    df["q"] = df["val"] - df.groupby("start")["val"].shift(1).fillna(0)
    df = df[(df["end"] - prev_end).dt.days.between(80, 100)]
    ok = df["end"].diff(3).dt.days.between(250, 300)
    quarters = df["q"].rolling(4).sum().where(ok).set_axis(df["filed"]).dropna()
    # if both are on the same day the quarters win
    return pd.concat([year, quarters])


def latest(df):
    # balance sheet value at the end of each filing period
    # the tag the company uses in more filings goes first (ENB puts a small thing in LongTermDebtNoncurrent in the 10-K)
    df["n"] = df.groupby("priority")["accn"].transform("nunique")
    df = df.sort_values(["n", "priority"], ascending=[False, True]).drop_duplicates("accn")
    df = df.sort_values("filed").drop_duplicates("end")
    return df.set_index("filed")["val"]


def usd_per_cad():
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXCAUS"
    cad = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return 1 / cad.dropna()


def company(ticker, cik):
    r = requests.get(URL.format(cik), headers=HEADERS, timeout=60)
    r.raise_for_status()
    facts = r.json()["facts"]
    # TTE also has a couple of us-gaap tags, the real ones are in ifrs-full
    facts = {**(facts.get("ifrs-full") or facts.get("us-gaap", {})), **facts.get("dei", {})}
    unit = "CAD" if ticker == "ENB" else "USD"

    items = {k: ttm(get_facts(facts, tags, unit)) for k, tags in FLOWS.items()}
    items.update({k: latest(get_facts(facts, tags, unit)) for k, tags in BALANCE.items()})
    items["shares"] = latest(get_facts(facts, SHARES, unit="shares")) / ADR.get(ticker, 1)

    # one row per filing date, keep the last value for max 4 filings
    df = pd.DataFrame({k: s.groupby(level=0).last() for k, s in items.items()}).sort_index().ffill(limit=4)

    out = pd.DataFrame(index=df.index)
    # PSX and COP use their own tags for income before taxes, then net income + taxes
    ebit = df["ebit"].fillna(df["net_income"] + df["taxes"].fillna(0))
    out["ebitda"] = ebit + df["dda"]
    out["ebitdax"] = out["ebitda"] + df["exploration"].fillna(0)
    # PSX and COP (after 2022) use their own tag for capex, then we use all the investing cash flow
    out["fcf"] = df["cfo"] - df["capex"].fillna(-df["investing"])
    out["payout"] = df["dividends"].fillna(0) + df["buybacks"].fillna(0)
    out["net_debt"] = df["debt_lt"] + df["debt_st"].fillna(0) - df["cash"].fillna(0)
    out["shares"] = df["shares"]
    if unit == "CAD":
        # ENB to USD with the rate of the filing day
        fx = usd_per_cad().reindex(out.index, method="ffill")
        for col in ["ebitda", "ebitdax", "fcf", "payout", "net_debt"]:
            out[col] = out[col] * fx
    out["ticker"] = ticker
    return out.rename_axis("filed").reset_index()


if __name__ == "__main__":
    rows = []
    for ticker, cik in CIK.items():
        print(ticker)
        rows.append(company(ticker, cik))
        time.sleep(0.2)  # sec allows max 10 requests per second
    pd.concat(rows).to_csv("data/raw/fundamentals.csv", index=False)
    print("done")
