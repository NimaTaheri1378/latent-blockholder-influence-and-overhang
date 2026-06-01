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

See `docs/RESULTS_SUMMARY.md` and `docs/READINESS_AUDIT.md` for the 2026-06-01 full-run
results and proposal-coverage audit.

Key outputs from the cleaned run:

- Feature panel: 1,216,365 firm-months, zero duplicate `permno`-month keys.
- Fama-MacBeth `managed_signal` slope: 0.0109, Newey-West t-stat 2.42.
- Best 25 bps strategy variant: `pred_elastic_net_smooth3_q90_r1`, annual return 10.0%,
  Sharpe 0.65.
- LightGBM mean monthly rank IC: 0.0483 over 71 OOS months.
- Dashboard index: `artifacts/dashboard/index_full.html` in the private-output workspace.

Heavy extensions still required before making paper claims about text or daily CARs:

- full 13D accession-level Item 4 text enrichment;
- matched-event-window CRSP daily pulls;
- TAQ-calibrated cost appendix.
