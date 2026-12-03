# Catching NAV Errors Before Release

Reproducibility repository for **"Catching NAV Errors Before Release: What Supervised and Label-Free Detectors Learn From Injected Errors"**, the final research paper for ANLY 530 (Principles and Applications of Machine Learning), Harrisburg University, Fall 2026, by Agastya Chowdhary.

The manuscript and the Research Showcase slides are in [`manuscript/`](manuscript/).

## Research questions

Mutual funds and ETFs publish a net asset value (NAV) every trading day. An analyst can review only a small share of fund-days before release. The project asks:

- **RQ1.** At a fixed review budget (1%, 2%, 5%, 10% of fund-days), do machine-learning models catch more injected NAV error events than the industry's 50 bps rule and an expert rule given the same information?
- **RQ2.** Does the advantage hold on unseen funds in a later period?
- **RQ3.** Why does recall collapse on error types missing from training, and do label-free or guarded designs avoid it?

Validity checks then test whether the models learn genuine anomalies or the error generator's signature.

## Main results

All values are event recall at a 5% review budget. Full tables are in `results/m2/tables/`.

| Result | Value |
|---|---|
| Baseline logistic regression (3 features) vs. adjusted 50 bps rule, 25 fund-group folds | .50 vs. .28 (corrected *p* < .001) |
| Expert rule given the same flags | .38 |
| Unseen funds, 2025-2026, scored once | .58 [.51, .64] vs. .21 [.15, .28] |
| Full stale prices removed from training: logistic vs. label-free isolation forest | .12 vs. .97 |
| Guarded control (expert flags first, then logistic) on unseen stale prices | .92, with no in-sample cost |
| Placebo injection (labels kept, errors removed) | Within .04 of chance for 5 of 6 types; missed dividends leak through ex-date placement |
| Mutual funds only (published NAVs) | .45 vs. .30 for the rule |
| Reviews needed for equal recall (per 100 funds per day) | 5 (model) vs. 16 (rule at its own threshold) |

## Repository layout

```
nav-anomaly-detection/
├── README.md                  this file
├── LICENSE                    MIT
├── requirements.txt           pinned package versions
├── run_ka2.sh                 reproduces every number, table, and figure in the final paper
├── run_m2.sh                  the Milestone 2 subset
├── manuscript/                final paper (.docx, .pdf) and Research Showcase slides (.pptx)
├── data/README.md             data source, lawful retrieval, known data issues (no data committed)
├── src/
│   ├── nav_m2.py              universe, data fixes, error injection, point-in-time features, metrics
│   ├── m2_models.py           rules, course models, isolation forest, hybrid, Nadeau-Bengio test
│   ├── nav_data.py            Milestone 1 pipeline (kept for the weekly course scripts)
│   └── experiments/
│       ├── m2_e0_data_audit.py      data fixes, evaluation cells, error-generator audit
│       ├── m2_e1_cv.py              RQ1: 5x5 fund-group cross-validation
│       ├── m2_e3_unseen_types.py    RQ3: leave-one-error-type-out diagnosis
│       ├── m2_e4_holdout.py         RQ2: time-forward unseen-fund holdout, fund-cluster bootstrap
│       ├── m2_tables_figures.py     tables and figures 1-3
│       ├── ka2_e5_robustness.py     guarded control, calibration, error-size mix, injection rate
│       ├── ka2_e6_validity.py       placebo injection, generic model, agreement, real-NAV reversals, ETF vs. NAV
│       ├── ka2_figures.py           final Figure 3, Figure 4, workload table
│       └── week*.py, nav_target_test.py   weekly course experiments (Milestone 1)
├── results/m2/                every result as CSV; tables/ holds the paper's tables
├── figures/                   m2_fig1-2, ka2_fig3-4 (paper figures)
└── notebooks/01_exploration.ipynb   Milestone 1 exploration
```

## Data

Public daily prices and distributions from Yahoo Finance through `yfinance`; nothing is committed. See [`data/README.md`](data/README.md) for the source, retrieval, and the data issues the pipeline fixes. Labels are synthetic: six error types injected on about 1% of fund-days with seed 42, every event logged in `results/m2/e0_events.csv`. No proprietary, client, or personal data are used.

## How to reproduce

```bash
git clone https://github.com/ac9130koa/nav-anomaly-detection.git
cd nav-anomaly-detection
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # Python 3.13; numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, scipy 1.18.1, yfinance 1.7.0
bash run_ka2.sh                    # about 35 minutes on two cores
```

`run_ka2.sh` runs the scripts in this order: E0 audit, E1 cross-validation, E3 unseen types, E4 holdout, tables and figures, E5 robustness, E6 validity, final figures. The first step downloads the prices once and caches them in `data/`; every later step uses that cache. On Windows without bash, run the eight `python` lines in `run_ka2.sh` one by one.

**Where each paper item comes from**

| Paper item | File |
|---|---|
| Table 1 | `results/m2/e0_data_fixes.csv`, `results/m2/e0_cells.csv` |
| Table 2, Figure 1 | `results/m2/e0_error_types.csv`, `e0_single_feature.csv`, `e6_placebo.csv` |
| Table 3, Figure 2 | `results/m2/tables/t_main_5pct.csv`, `t_event_recall_by_budget.csv`, `results/m2/e5_guarded_cv.csv` |
| Table 4 | `results/m2/tables/t_recall_by_type.csv`, `t_recall_by_size.csv`, `results/m2/e5_size_mix.csv` |
| Table 5 | `results/m2/tables/t_holdout.csv`, `results/m2/e5_guarded_holdout.csv` |
| Table 6 | `results/m2/e6_*.csv` |
| Table 7 | `results/m2/e5_calibration.csv`, `e5_injection_rate.csv` |
| Table 8, Figure 4 | `results/m2/tables/t_operational.csv` |
| Figure 3 | `results/m2/tables/t_unseen_types_final.csv` |

## Design choices that prevent leakage

- Every feature uses only data available at NAV strike (rolling windows end the day before).
- Splits hold out whole portfolio groups (share classes of one portfolio stay together), stratified by asset class.
- The holdout (20% of groups, seed 42; 2025-2026, with December 2024 dropped as an embargo) is fixed in code and scored once; no model choice used it.
- Scaling, the hybrid weight, and Platt recalibration are fit inside training folds only.

## Sources of nondeterminism and known limitations

- Yahoo revises histories, so a fresh download can shift counts slightly. With the cached download of November 23, 2026, a clean rerun reproduces every result file exactly.
- Labels are synthetic and placed uniformly in time; real errors may cluster at month-ends, ex-dates, and stressed markets.
- ETF closing prices stand in for NAVs; results on mutual funds (published NAVs) are reported separately.
- The universe is 126 large, liquid funds; smaller funds may be harder.

## License

MIT (see `LICENSE`). Yahoo Finance data are not covered by this license and are not redistributed.
