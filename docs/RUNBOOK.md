# Runbook

## 1. Local Guards

Run before committing or syncing outputs:

```powershell
python -m lbi.cli scan-secrets --config configs/project.yml
git status --short
```

## 2. Amarel Probe

Use the main Amarel host:

```powershell
ssh -o BatchMode=yes -i "$env:USERPROFILE\.ssh\id_ed25519_amarel_codex" nt612@amarel.rutgers.edu "hostname; squeue -j 55316108"
```

If job `55316108` is not visible, stop.

## 3. Remote Stage Pattern

Use `scripts/run_remote_stage.ps1` so heavy work attaches to the existing allocation:

```powershell
.\scripts\run_remote_stage.ps1 -Stage audit-schema
.\scripts\run_remote_stage.ps1 -Stage extract -Mode smoke
.\scripts\run_remote_stage.ps1 -Stage pipeline -Mode smoke
.\scripts\run_remote_stage.ps1 -Stage pipeline -Mode full
```

For the current full-run downstream refresh, use the compute node only:

```powershell
ssh -o BatchMode=yes -o HostKeyAlias=amarel.rutgers.edu -i "$env:USERPROFILE\.ssh\id_ed25519_amarel_codex" nt612@172.16.94.35 "srun --jobid=55316108 --chdir=/scratch/nt612/Github --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=120G --time=01:30:00 bash -lc 'cd Latent\ Blockholder\ Influence\ and\ Overhang && export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 && /cache/home/nt612/.conda/envs/ml_core/bin/python -m lbi.cli run-diagnostics --config configs/project.yml --mode full && /cache/home/nt612/.conda/envs/ml_core/bin/python -m lbi.cli make-figures --config configs/project.yml --mode full && /cache/home/nt612/.conda/envs/ml_core/bin/python -m lbi.cli make-dashboard --config configs/project.yml --mode full'"
```

## 4. WRDS Discipline

- Probe schemas before large queries.
- Pull narrow columns and date shards.
- Write one manifest per extract.
- Reuse valid Parquet caches.
- Do not reconnect aggressively if authentication fails.

## 5. Current Frontier

Read these first when resuming:

- `docs/RESULTS_SUMMARY.md`
- `docs/READINESS_AUDIT.md`
- `data/manifest/features_monthly_full.json`
- `data/manifest/ml_full.json`
- `data/manifest/backtest_full.json`
- `data/manifest/diagnostics_full.json`

Do not rerun WRDS extraction unless a manifest is missing or fails validation.
