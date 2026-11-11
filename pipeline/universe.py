# energy universe for the portfolio gflownet (spec section 2)
# the cash node is SHV, we use the 3m tbill rate as its return

SECTORS = {
    "majors": ["XOM", "CVX", "SHEL", "TTE", "BP", "COP"],
    "upstream": ["EOG", "DVN", "FANG", "OXY", "CTRA", "EQT", "AR", "HES", "PXD", "MRO"],
    "refiners": ["MPC", "VLO", "PSX", "DINO", "PBF"],
    "midstream": ["ENB", "KMI", "WMB", "OKE", "EPD", "ET", "TRGP"],
    "services": ["SLB", "HAL", "BKR", "NOV", "FTI"],
    "etfs": ["XLE", "XOP", "OIH", "AMLP", "USO", "UNG"],
}

# acquired names and their last trading day
# yahoo does not have these tickers anymore, prices go in data/raw/delisted/<TICKER>.csv
DELISTED = {
    "PXD": "2024-05-02",  # bought by XOM
    "MRO": "2024-11-21",  # bought by COP
    "HES": "2025-07-17",  # bought by CVX
    "CTRA": "2026-05-06",  # merged with DVN, check exact day
}

TICKERS = [t for names in SECTORS.values() for t in names]
SECTOR_OF = {t: s for s, names in SECTORS.items() for t in names}
