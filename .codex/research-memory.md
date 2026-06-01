# Research Memory: Latent Blockholder Influence and Overhang

## Current Objective

Implement the full proposal-grade WRDS/EDGAR empirical pipeline, including BII/BOI signals,
econometric tests, ML/GPU modeling, backtests, visuals, dashboard, manifests, and public-safe
release preparation. Manuscript writing is out of scope.

## Guardrails

- Local operations only inside `F:\Github\Latent Blockholder Influence and Overhang`.
- Amarel operations only inside `/scratch/nt612/Github/Latent Blockholder Influence and Overhang`.
- Use Amarel main cluster `amarel.rutgers.edu`, not Newark.
- Use only allocation `55316108` on `cgpu-redhat/gpuc004`; stop if it is not visible.
- Never write API keys, WRDS credentials, server passwords, `.pgpass` contents, or EDGAR
  identity values to code, logs, manifests, commits, or chat summaries.
- Stop if WRDS/Rutgers auth requires a user phone push that is not accepted.

## 2026-06-01 Full-Run Handoff

The full private-data pipeline ran on Amarel allocation `55316108` through feature
construction, Fama-MacBeth/decile tests, ML, backtesting, diagnostics, figures, and
dashboard generation. Safe outputs were downloaded locally; raw data and processed Parquet
stores remain excluded from git.

Core validated artifacts:

- `configs/schema_map.yml`
- `data/manifest/blockholders_full.json`
- `data/manifest/features_monthly_full.json`
- `data/manifest/ml_full.json`
- `data/manifest/backtest_full.json`
- `data/manifest/diagnostics_full.json`
- `data/manifest/figures_full.json`
- `data/manifest/dashboard_full.json`
- `docs/RESULTS_SUMMARY.md`
- `docs/READINESS_AUDIT.md`

Clean full-run facts:

- EDGAR 13D/13G index: 1,412,457 rows, 710,575 unique accessions, 2001-01-02 to 2026-05-28.
- Feature panel: 1,216,365 firm-months, 58 columns, duplicate `permno`-month keys = 0.
- Linked event match rate: 42.5%.
- Fama-MacBeth `managed_signal`: coefficient 0.0109, Newey-West t-stat 2.42.
- OOS ML mean Spearman IC: LightGBM 0.0483, ensemble 0.0454, Elastic Net 0.0211.
- Best gross strategy: `pred_ensemble_q80_r1`, annual return 17.9%, Sharpe 1.05.
- Best 25 bps strategy: `pred_elastic_net_smooth3_q90_r1`, annual return 10.0%, Sharpe 0.65.
- Hazard diagnostics: activation AUC 0.590, overhang-pressure proxy AUC 0.639.

Visual QA:

- Opened and inspected `portfolio_cumulative_full.png`, `ml_rank_ic_full.png`,
  `signal_deciles_full.png`, `family_ablation_full.png`, and the cleaned
  `cost_frontier_full.png`.
- Dashboard bundle has eight full-run HTML pages, with index at
  `artifacts/dashboard/index_full.html`.

Known blockers / forbidden claims:

- Do not claim full Item 4 text evidence yet. Only smoke text parsing is complete; the full
  13D accession-level text enrichment is still a heavy resumable job.
- Do not claim daily 20/60 trading-day CAR evidence yet. CRSP daily full pull was deferred;
  the next job should be matched event-window daily pulls only.
- Do not claim TAQ-calibrated costs. Current strategy evidence uses CRSP-derived liquidity
  proxies and explicit bps haircuts.
- 2025 forward OOS is incomplete because CRSP monthly currently ends at 2024-12-31.

Next useful action:

1. Implement/run resumable 13D-only EDGAR text enrichment over 154,120 unique accessions.
2. Pull matched CRSP daily windows for first 13D and 13G-to-13D events.
3. Regenerate event curves, text-augmented features, ML, backtests, figures, and dashboards.
