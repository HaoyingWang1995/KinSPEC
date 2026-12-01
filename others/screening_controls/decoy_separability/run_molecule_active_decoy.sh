#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
kin_python="${KIN_PYTHON:-python3}"
if [[ -z "${KIN_PYTHON:-}" && -x "$HOME/Anaconda/envs/KinSPEC/bin/python" ]]; then
    kin_python="$HOME/Anaconda/envs/KinSPEC/bin/python"
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
review_dir="$("$kin_python" -c 'from common import ROOT; print(ROOT)')"
mkdir -p "$review_dir/logs"
"$kin_python" -u molecule_active_decoy_inputs.py 2>&1 | tee "$review_dir/logs/molecule_active_decoy_70_10_20_inputs.log"
"$kin_python" -u molecule_active_decoy_model.py 2>&1 | tee "$review_dir/logs/molecule_active_decoy_70_10_20_model.log"
