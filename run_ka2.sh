#!/usr/bin/env bash
# Reproduce every number, table, and figure in the KA2 final paper (about 35 minutes on two cores).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/m2 figures
python src/experiments/m2_e0_data_audit.py      # downloads once to data/; data fixes, holdout cells, generator audit
python src/experiments/m2_e1_cv.py              # RQ1: 5x5 fund-group cross-validation, budgets 1/2/5/10%
python src/experiments/m2_e3_unseen_types.py    # RQ3: leave-one-error-type-out diagnosis
python src/experiments/m2_e4_holdout.py         # RQ2: time-forward unseen-fund holdout, scored once
python src/experiments/m2_tables_figures.py     # tables in results/m2/tables, figures 1-3
python src/experiments/ka2_e5_robustness.py     # guarded control, calibration, error-size mix, injection rate
python src/experiments/ka2_e6_validity.py       # placebo injection, generic model, agreement, real-NAV reversals, ETF vs NAV
python src/experiments/ka2_figures.py           # final Figure 3, Figure 4, workload table
