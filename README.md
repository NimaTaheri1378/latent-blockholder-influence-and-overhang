# Latent Blockholder Influence and Overhang

This repository implements the proposal in `Latent Blockholder Influence and Overhang.md`.
It builds a point-in-time WRDS/EDGAR research pipeline that separates Schedule 13D/13G
blockholder filings into two firm-level state variables:

- `BII`: Blockholder Influence Index.
- `BOI`: Blockholder Overhang Index.

The target deliverables are data manifests, validated feature stores, event-study and
asset-pricing tables, ML predictions, cost-aware portfolio results, static figures, and an
interactive dashboard. Raw WRDS data, logs, private caches, API keys, and credentials are
never committed.

## Safe Execution

Local work is limited to this working directory. Amarel work is limited to:

```text
/scratch/nt612/Github/Latent Blockholder Influence and Overhang
```

Compute-heavy work must run through the existing Amarel allocation:

```text
job 55316108, partition cgpu-redhat, node gpuc004
```

No GitHub push is part of the current phase.

## Pipeline

```bash
python -m lbi.cli audit-schema --config configs/project.yml
python -m lbi.cli extract --config configs/project.yml --mode smoke
python -m lbi.cli enrich-edgar --config configs/project.yml --mode smoke
python -m lbi.cli build-features --config configs/project.yml
python -m lbi.cli extract-event-daily --config configs/project.yml
python -m lbi.cli run-econ --config configs/project.yml
python -m lbi.cli run-ml --config configs/project.yml
python -m lbi.cli backtest --config configs/project.yml
python -m lbi.cli run-diagnostics --config configs/project.yml
python -m lbi.cli make-figures --config configs/project.yml
python -m lbi.cli make-dashboard --config configs/project.yml
```

Use `scripts/run_remote_stage.ps1` from Windows to copy code to Amarel and attach stages to
the existing allocation with `srun --jobid=55316108`.

## Current Full-Run Status

See `docs/RESULTS_SUMMARY.md` and `docs/READINESS_AUDIT.md` for the 2026-06-02 full-run
results and proposal-coverage audit.

Key outputs from the final cleaned run:

- Feature panel: 1,216,365 firm-months, zero duplicate `permno`-month keys.
- Full 13D-family SEC text/header enrichment: 154,120 attempted unique fetches and
  154,118 successful fetches.
- Matched CRSP daily event windows: 2,068,442 event-day rows and 26,799 events.
- LightGBM mean monthly rank IC: 0.0428 over 71 OOS months.
- Controlled OOS Fama-MacBeth slope on the LightGBM score rank: 0.0128 per month,
  Newey-West t-stat 2.29.
- Best 25 bps Sharpe variant: `pred_lightgbm_q90_r1_signal_vt16_lag6_cap100`,
  annual return 25.2%, Sharpe 1.48, Sortino 2.82, FF4 alpha 22.0%, alpha
  t-stat 3.86, Newey-West t-stat 4.02.
- Higher-return 25 bps production variant: `pred_lightgbm_q90_r1_signal_vt20_lag6_cap150`,
  annual return 33.5%, Sharpe 1.44, FF4 alpha 29.6%, alpha t-stat 3.69.
- Dashboard index: `artifacts/dashboard/index_full.html` in the private-output workspace.

Remaining evidence caveats before manuscript-style claims:

- TAQ-calibrated cost evidence is not yet available;
- 2025 OOS performance is incomplete because CRSP monthly currently ends in 2024-12-31;
- the final standalone Fama-MacBeth `managed_signal` slope is positive but not strong enough
  to be the headline result;
- 100 bps cost results remain weak and should not be described as a strong tradable result.
