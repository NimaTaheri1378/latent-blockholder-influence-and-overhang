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

## 2026-06-02 Final Full-Run Handoff

The full private-data pipeline ran on Amarel allocation `55316108` through SEC text/header
enrichment, feature construction, matched CRSP daily event windows, Fama-MacBeth/decile/local
projection/double-sort tests, ML, backtesting, diagnostics, figures, and dashboard generation.
Safe outputs were downloaded locally; raw data, SEC caches, logs, generated figures, and
processed Parquet stores remain excluded from git.

Core validated artifacts:

- `configs/schema_map.yml`
- `data/manifest/blockholders_full.json`
- `data/manifest/edgar_enriched_full.json`
- `data/manifest/features_monthly_full.json`
- `data/manifest/crsp_daily_event_windows_full.json`
- `data/manifest/econ_full.json`
- `data/manifest/ml_full.json`
- `data/manifest/backtest_full.json`
- `data/manifest/diagnostics_full.json`
- `data/manifest/figures_full.json`
- `data/manifest/dashboard_full.json`
- `docs/RESULTS_SUMMARY.md`
- `docs/READINESS_AUDIT.md`

Clean full-run facts:

- EDGAR 13D/13G index: 1,412,457 rows, 710,575 unique accessions, 2001-01-02 to 2026-05-28.
- Full 13D-family SEC text/header enrichment: 154,120 attempted unique fetches and 154,118 successful fetches.
- Nonempty parsed Item 4 text rows: 86,329.
- Parsed SEC header identity rows after duplicate expansion: 305,086 subject rows and 304,862 filed-by rows.
- Feature panel: 1,216,365 firm-months, 58 columns, duplicate `permno`-month keys = 0.
- Linked event match rate: 48.8%.
- Matched CRSP daily event windows: 2,068,442 event-day rows, 26,799 events, 9,726 unique PERMNOs.
- Fama-MacBeth `managed_signal`: coefficient 0.0045, Newey-West t-stat 1.03.
- Feature IC `managed_signal`: mean Spearman IC 0.0031, Newey-West t-stat 2.81.
- OOS ML mean Spearman IC: LightGBM 0.0428, ensemble 0.0364, Elastic Net 0.0202.
- Best gross strategy: `pred_ensemble_q90_r1_signal`, annual return 39.7%, Sharpe 1.73, Sortino 3.03, NW t-stat 5.39.
- Best gross strategy FF4 alpha: 35.8%, alpha t-stat 5.32.
- Best 25 bps strategy: `pred_ensemble_q90_r1_signal`, annual return 30.4%, Sharpe 1.33, Sortino 2.34, FF4 alpha 26.4%, alpha t-stat 3.95, NW t-stat 4.14.
- Best 50 bps strategy: `pred_lightgbm_q90_r1_signal`, annual return 20.8%, Sharpe 0.92, FF4 alpha 15.8%, alpha t-stat 2.63, NW t-stat 3.11.
- Best 25 bps average max single-name weight is below 0.5%, with roughly 309 effective names per side.
- Hazard diagnostics: activation AUC 0.674, overhang-pressure proxy AUC 0.634.

Visual QA:

- Opened and inspected `portfolio_cumulative_full.png`, `ml_rank_ic_full.png`,
  `signal_deciles_full.png`, `family_ablation_full.png`, `event_curve_full.png`,
  `local_projections_full.png`, `alpha_frontier_full.png`, and the cleaned
  `cost_frontier_full.png`.
- Dashboard bundle has 12 full-run HTML pages, with index at
  `artifacts/dashboard/index_full.html`.

Known blockers / forbidden claims:

- Do not headline the final standalone Fama-MacBeth `managed_signal` slope; it is positive
  but weak after strict text/header matching.
- Do not claim a strong 13G-to-13D local-projection effect; the switch cells are too sparse.
- Do not claim TAQ-calibrated costs. Current strategy evidence uses CRSP-derived liquidity
  proxies and explicit bps haircuts.
- 2025 forward OOS is incomplete because CRSP monthly currently ends at 2024-12-31.

Next useful action:

1. Add SHAP or permutation importance for LightGBM after validating dependencies on Amarel.
2. Build capacity and holding-period robustness around the 25 and 50 bps alpha frontier.
3. Build a TAQ-calibrated cost appendix if raw TAQ access and storage budget are approved.
4. Refresh CRSP monthly through 2025 when WRDS data coverage is available.
