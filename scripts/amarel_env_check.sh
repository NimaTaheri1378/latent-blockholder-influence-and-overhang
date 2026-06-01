#!/usr/bin/env bash
set -euo pipefail

echo "host=$(hostname)"
echo "user=$(whoami)"
echo "slurm_job_id=${SLURM_JOB_ID:-missing}"
nvidia-smi || true

PY="$HOME/.conda/envs/ml_core/bin/python"
if [ ! -x "$PY" ]; then
  PY=python
fi

"$PY" - <<'PY'
from pathlib import Path
import importlib

mods = ["pandas", "numpy", "pyarrow", "sklearn", "statsmodels", "requests", "yaml"]
for mod in mods:
    importlib.import_module(mod)
print("python_env_ok")
p = Path.home() / ".pgpass"
print("pgpass_exists", p.exists())
print("pgpass_permissions", oct(p.stat().st_mode)[-3:] if p.exists() else "missing")
PY

