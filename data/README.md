# Data

No data are stored in this repository. Everything is downloaded from public sources at run time.

## Source

- **Provider:** Yahoo Finance, through the open-source `yfinance` package (version 1.7.0).
- **Fields:** daily closing price, dividends, and capital-gain distributions (`auto_adjust=False`, `actions=True`).
- **Securities:** 126 U.S. mutual funds and ETFs (52 U.S. equity, 40 bond, 34 international) plus three benchmarks (SPY, AGG, EFA). The ticker list is `FUNDS` and `BENCH` in `src/nav_m2.py`; per-fund details (asset class, vehicle, portfolio group, holdout flag, daily-accrual flag) are in `results/m2/e0_universe.csv`.
- **Period:** May 1, 2021 to August 31, 2026.
- **Retrieved:** November 23, 2026, for the results in this repository.

## How to obtain the data lawfully

The data are public market prices. Running `python src/experiments/m2_e0_data_audit.py` (or `bash run_ka2.sh`) downloads them through `yfinance` and caches the raw download as `data/raw_m2.pkl`, with the built panel in `data/panel_m2.pkl`. Both files are excluded from version control. Yahoo Finance data are for personal and research use under Yahoo's terms; this repository does not redistribute them.

## Labels

There are no real labels. NAV errors are injected by `nav_m2.inject_errors` with seed 42, and every event is logged in `results/m2/e0_events.csv` (type, severity, size, fund, dates). No proprietary, client, or personal data are used anywhere.

## Known data issues handled in the pipeline

1. Benchmark returns use total return (price plus distributions).
2. Thirteen daily-accrual bond mutual funds are detected from the data; their regular monthly income is left out of the NAV return.
3. Share classes of the same portfolio are grouped so they never straddle a train/test split.
4. NAVs are rounded to the cent, as published.
5. For ETFs, the closing price is the market price, not the NAV; the final paper tests mutual funds and ETFs separately.

## Nondeterminism

Yahoo revises historical prices and distributions. A fresh download can therefore shift counts slightly. All results here come from the cached download of November 23, 2026; with that cache, a clean rerun reproduces every result file exactly.
