#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs
log_path="logs/strengthen_$(date -u +%Y%m%dT%H%M%SZ).log"

{
  date -u
  hostname
  pwd

  export PYTHONPATH=src
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

  python_bin="${PYTHON_BIN:-/cache/home/nt612/.conda/envs/ml_core/bin/python}"

  "$python_bin" -m lbi.cli backtest --config configs/project.yml --mode full --force
  "$python_bin" -m lbi.cli run-diagnostics --config configs/project.yml --mode full
  "$python_bin" -m lbi.cli make-figures --config configs/project.yml --mode full
  "$python_bin" -m lbi.cli make-dashboard --config configs/project.yml --mode full
  "$python_bin" scripts/summarize_results.py
} 2>&1 | tee "$log_path"

