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
- Controlled OOS Fama-MacBeth slope on LightGBM score rank: coefficient 0.0128, Newey-West t-stat 2.29, 71 months.
- Controlled OOS Fama-MacBeth slope on ensemble score rank: coefficient 0.0114, Newey-West t-stat 2.00, 71 months.
- Feature IC `managed_signal`: mean Spearman IC 0.0031, Newey-West t-stat 2.81.
- OOS ML mean Spearman IC: LightGBM 0.0428, ensemble 0.0364, Elastic Net 0.0202.
- Best Sharpe gross strategy after ex-ante vol management: `pred_lightgbm_q90_r1_signal_vt16_lag6_cap100`, annual return 33.0%, Sharpe 1.93, Sortino 3.70, FF4 alpha 29.8%, alpha t-stat 5.05, NW t-stat 5.06.
- Higher-return gross production variant: `pred_lightgbm_q90_r1_signal_vt20_lag6_cap150`, annual return 44.0%, Sharpe 1.88, FF4 alpha 40.1%, alpha t-stat 4.82.
- Best 25 bps Sharpe strategy: `pred_lightgbm_q90_r1_signal_vt16_lag6_cap100`, annual return 25.2%, Sharpe 1.48, Sortino 2.82, FF4 alpha 22.0%, alpha t-stat 3.86, NW t-stat 4.02.
- Higher-return 25 bps production variant: `pred_lightgbm_q90_r1_signal_vt20_lag6_cap150`, annual return 33.5%, Sharpe 1.44, FF4 alpha 29.6%, alpha t-stat 3.69.
- Best 50 bps Sharpe strategy: `pred_ensemble_smooth3_q90_r1_signal_vt16_lag6_cap100`, annual return 17.4%, Sharpe 1.05, FF4 alpha 16.6%, alpha t-stat 2.17, NW t-stat 2.27.
- 100 bps remains weak: best Sharpe 0.47 and alpha t-stat 0.96.
- Best 25 bps average max single-name weight is below 0.5%, with roughly 309 effective names per side.
- Hazard diagnostics: activation AUC 0.674, overhang-pressure proxy AUC 0.634.

Visual QA:

- Opened and inspected `portfolio_cumulative_full.png`, `ml_rank_ic_full.png`,
  `signal_deciles_full.png`, `family_ablation_full.png`, `event_curve_full.png`,
  `local_projections_full.png`, `alpha_frontier_full.png`, `ml_score_fama_macbeth_full.png`,
  and the cleaned `cost_frontier_full.png`.
- Dashboard bundle has 13 full-run HTML pages, with index at
  `artifacts/dashboard/index_full.html`.

Known blockers / forbidden claims:

- Do not headline the final standalone Fama-MacBeth `managed_signal` slope; it is positive
  but weak after strict text/header matching. The stronger pricing evidence is the OOS ML
  score slope and the cost-aware portfolio layer.
- Do not claim a strong 13G-to-13D local-projection effect; the switch cells are too sparse.
- Do not claim TAQ-calibrated costs. Current strategy evidence uses CRSP-derived liquidity
  proxies and explicit bps haircuts.
- 2025 forward OOS is incomplete because CRSP monthly currently ends at 2024-12-31.

Next useful action:

1. Add SHAP or permutation importance for LightGBM after validating dependencies on Amarel.
2. Build capacity and holding-period robustness around the 25 and 50 bps vol-managed alpha frontier.
3. Build a TAQ-calibrated cost appendix if raw TAQ access and storage budget are approved.
4. Refresh CRSP monthly through 2025 when WRDS data coverage is available.
