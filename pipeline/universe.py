# energy universe for the portfolio gflownet (spec section 2)
# the cash node is SHV, we use the 3m tbill rate as its return
# 148 names: us listed energy stocks with 20 day ADV above 25M at some point since 2012, and 6 etfs

SECTORS = {
    "majors": [
        "BP", "CNQ", "COP", "CVE", "CVX", "E", "EQNR", "IMO", "PBR", "SHEL", "SU", "TTE", "XOM"
    ],
    "upstream": [
        "APA", "AR", "BBG", "CHK", "CHRD", "CIVI", "CNX", "CPE", "CRC", "CRGY", "CRK", "CRZO", "CTRA",
        "CXO", "DNR", "DVN", "EGN", "EOG", "EQT", "ERF", "EXE", "FANG", "GPOR", "HES", "HPR", "JAG", "KOS",
        "MGY", "MRO", "MTDR", "MUR", "NBL", "NOG", "OAS", "OVV", "OXY", "PDCE", "PE", "PR", "PXD", "QEP",
        "RRC", "RSPP", "SD", "SM", "SRCI", "SWN", "TALO", "VRN", "VTLE", "WLL", "WPX", "XEC"
    ],
    "refiners": [
        "ALJ", "ANDV", "CVI", "DINO", "DK", "MPC", "NTI", "PARR", "PBF", "PSX", "VLO", "WNR"
    ],
    "midstream": [
        "AM", "ANDX", "BPL", "CEQP", "CQP", "DCP", "DTM", "EEP", "ENB", "ENBL", "ENLC", "EPB", "EPD", "EQM",
        "ET", "ETP", "ETRN", "HEP", "HESM", "KMI", "KMP", "KNTK", "LNG", "MMP", "MPLX", "NS", "OKE", "OKS",
        "PAA", "PAGP", "PSXP", "SEP", "SHLX", "SUN", "TRGP", "TRP", "WES", "WMB", "WPZ"
    ],
    "services": [
        "AROC", "ATW", "BKR", "CHX", "CLB", "DO", "FTI", "HAL", "HLX", "HP", "LBRT", "NBR", "NE", "NOV",
        "OII", "PTEN", "RDC", "RES", "RIG", "SDRL", "SLB", "TDW", "TS", "WFRD", "WHD"
    ],
    "etfs": [
        "AMLP", "OIH", "UNG", "USO", "XLE", "XOP"
    ],
}

# delisted names (acquired or bankrupt) and their last trading day
# yahoo does not have them, prices from tiingo go in data/raw/delisted/<TICKER>.csv
# CHK is cut at the 2021 bankruptcy, after that the stock is in EXE
DELISTED = {
    "EPB": "2014-11-26",
    "KMP": "2014-11-26",
    "NTI": "2016-06-23",
    "WNR": "2017-06-01",
    "ALJ": "2017-06-30",
    "OKS": "2017-06-30",
    "ATW": "2017-10-05",
    "BBG": "2018-03-19",
    "RSPP": "2018-07-18",
    "WPZ": "2018-08-10",
    "ANDV": "2018-09-28",
    "ETP": "2018-10-18",
    "EGN": "2018-11-29",
    "SEP": "2018-12-14",
    "EEP": "2018-12-19",
    "RDC": "2019-04-10",
    "ANDX": "2019-08-07",
    "BPL": "2019-10-31",
    "CRZO": "2019-12-20",
    "JAG": "2020-01-09",
    "SRCI": "2020-01-14",
    "EQM": "2020-06-16",
    "DNR": "2020-07-29",
    "NBL": "2020-10-02",
    "OAS": "2020-11-20",
    "WPX": "2021-01-06",
    "PE": "2021-01-12",
    "CXO": "2021-01-15",
    "CHK": "2021-02-09",
    "QEP": "2021-03-16",
    "HPR": "2021-04-01",
    "XEC": "2021-09-30",
    "ENBL": "2021-12-02",
    "PSXP": "2022-03-08",
    "WLL": "2022-06-30",
    "SHLX": "2022-10-18",
    "DCP": "2023-06-14",
    "PDCE": "2023-08-04",
    "MMP": "2023-09-22",
    "CEQP": "2023-11-02",
    "HEP": "2023-11-30",
    "CPE": "2024-03-28",
    "PXD": "2024-05-02",
    "NS": "2024-05-02",
    "ERF": "2024-05-30",
    "ETRN": "2024-07-19",
    "DO": "2024-09-03",
    "SWN": "2024-09-30",
    "MRO": "2024-11-21",
    "ENLC": "2025-01-31",
    "VRN": "2025-05-09",
    "CHX": "2025-07-16",
    "HES": "2025-07-18",
    "VTLE": "2025-12-12",
    "CIVI": "2026-01-29",
    "CTRA": "2026-05-06",
    "HLX": "2026-09-01",
}

# yahoo glued the old oasis prices to CHRD, use it only after the merger
FIRST_DAY = {"CHRD": "2020-11-20"}

TICKERS = [t for names in SECTORS.values() for t in names]
SECTOR_OF = {t: s for s, names in SECTORS.items() for t in names}
