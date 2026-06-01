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

## 4. WRDS Discipline

- Probe schemas before large queries.
- Pull narrow columns and date shards.
- Write one manifest per extract.
- Reuse valid Parquet caches.
- Do not reconnect aggressively if authentication fails.

