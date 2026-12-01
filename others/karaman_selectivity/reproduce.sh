#!/usr/bin/env bash
# Run from the repository root: bash others/karaman_selectivity/reproduce.sh
# KARAMAN_METRICS_PYTHON needs RDKit and scikit-learn. KARAMAN_STATS_PYTHON
# needs SciPy, statsmodels and Matplotlib. KARAMAN_FULLPOOL_PYTHON uses the
# original NumPy tie ordering for the full-pool classifiers.
set -eu
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'HELP'
Run from the repository root: bash others/karaman_selectivity/reproduce.sh
Reads the bundled Kd values, frozen prediction scores and observed training priors.
Writes Figure5.pdf, drug metrics, Data S15 contrasts and S17/S20 data in reproduced/.
KARAMAN_OUTPUT overrides that directory. The following versions reproduce the reported
tie handling and tests. Assign different Python executables to these variables when needed.
  KARAMAN_METRICS_PYTHON    RDKit, scikit-learn, NumPy 1.26.4, pandas 2.3.0
  KARAMAN_STATS_PYTHON      SciPy 1.16.3, statsmodels, Matplotlib, NumPy 2.3.5
  KARAMAN_FULLPOOL_PYTHON   NumPy 2.2.5, scikit-learn, pandas 2.3.3
HELP
  exit 0
fi
if [[ "$#" -ne 0 ]]; then
  echo "Usage: bash reproduce.sh [--help]" >&2
  exit 2
fi
here="$(cd -- "$(dirname -- "$0")" && pwd)"
"${KARAMAN_METRICS_PYTHON:-python}" "$here/drug_metrics.py"
"${KARAMAN_STATS_PYTHON:-python}" "$here/paired_statistics.py"
"${KARAMAN_FULLPOOL_PYTHON:-python}" "$here/supplementary.py"
