# Results Summary

Run date: 2026-06-02

This document summarizes the final private-data run currently available in the workspace.
Raw WRDS data, SEC filing caches, processed Parquet stores, logs, and generated figures remain
excluded from git unless explicitly released later.

## Data Scale

- EDGAR 13D/13G index: 1,412,457 rows from 2001-01-02 to 2026-05-28.
- Unique EDGAR accessions: 710,575.
- 13D-family filings: 305,090 rows and 154,120 unique accessions.
- Full 13D-family SEC text/header enrichment: 154,120 attempted unique fetches and 154,118 successful fetches.
- Parsed SEC header identity fields: 305,086 subject rows and 304,862 filed-by rows after duplicate-row expansion.
- Nonempty parsed Item 4 text rows: 86,329.
- CRSP monthly feature panel: 1,216,365 firm-months from 2001-01-31 to 2024-12-31.
- Linked feature panel: 58 columns, zero duplicate `permno`-month keys, and 48.8% matched filing-event rate.
- Matched CRSP daily event windows: 2,068,442 event-day rows, 26,799 events, 9,726 unique PERMNOs, zero duplicate `accession_no`-relative-day keys.

## Main Pricing Results

Fama-MacBeth cross-sections use next-month excess returns with Newey-West inference.

| Term | Coef. | NW t-stat |
|---|---:|---:|
| `bii` | 0.0084 | 1.46 |
| `boi` | 0.0039 | 0.60 |
| `managed_signal` | 0.0045 | 1.03 |
| `turnover` | -0.0006 | -2.43 |
| `illiq_proxy` | 131.44 | 4.33 |

The stricter full-text/header linking raises the event match rate but weakens the simple
cross-sectional `managed_signal` slope relative to the earlier run. The rank-IC layer still
supports directional signal content: `managed_signal` has mean monthly Spearman IC of 0.0031
with NW t-stat 2.81, while `boi` has mean IC of -0.0077 with NW t-stat -5.51.

Local projections provide event-window discipline rather than a headline long-run claim.
First 13D events are followed by negative abnormal return drift over 1, 3, 6, and 12 months
with t-stats from -1.93 to -3.29. The 13G-to-13D switch local projections are too sparse
after strict parsed-holder matching and should not be interpreted.

Double-sort spreads are economically small and statistically weak in the current
specification. The strongest empirical layer is therefore prediction and portfolio formation,
not the univariate Fama-MacBeth slope.

## ML And Strategy Results

Out-of-sample prediction covers 2019-2024 because the CRSP monthly return backbone currently
ends in 2024.

| Model | Mean Spearman IC | Mean Pearson IC | Months |
|---|---:|---:|---:|
| LightGBM | 0.0428 | 0.0390 | 71 |
| Ensemble | 0.0364 | 0.0364 | 71 |
| Elastic Net | 0.0202 | 0.0184 | 71 |
| Random Forest | -0.0059 | 0.0067 | 71 |

The final portfolio engine adds tradability screens, equal-weighted and signal-weighted
variants, turnover, drawdowns, hit rates, Newey-West t-stats, Sortino ratios, Calmar ratios,
skew, tail ratios, single-name weight caps, effective-name counts, liquidity diagnostics, and
in-pipeline Fama-French-Carhart alpha estimates. The signal-weighted top-decile ML variants
are materially stronger than the earlier equal-weight baseline.

| Cost | Best variant | Annual return | Sharpe | FF4 alpha | Alpha t-stat | NW t-stat | Max drawdown |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 bps | `pred_ensemble_q90_r1_signal` | 39.7% | 1.73 | 35.8% | 5.32 | 5.39 | -12.5% |
| 25 bps | `pred_ensemble_q90_r1_signal` | 30.4% | 1.33 | 26.4% | 3.95 | 4.14 | -17.3% |
| 50 bps | `pred_lightgbm_q90_r1_signal` | 20.8% | 0.92 | 15.8% | 2.63 | 3.11 | -20.8% |
| 100 bps | `pred_ensemble_smooth3_q90_r1_signal` | 5.4% | 0.26 | 3.9% | 0.44 | 0.59 | -39.9% |

At 25 bps, the best ensemble strategy has annual return 30.4%, Sharpe 1.33, Sortino 2.34,
Fama-French-Carhart annualized alpha 26.4%, alpha t-stat 3.95, and NW t-stat 4.14. The
average maximum single-name weight is below 0.5%, with roughly 309 effective names per side
for the 25 bps ensemble signal-weighted strategy. At 50 bps, the best LightGBM
signal-weighted variant remains positive and statistically meaningful. At 100 bps, evidence is
weak and the strategy should not be presented as implementable without a stronger trading-cost
design.

## Hazard Diagnostics

The hazard layer uses current-month features to predict next-month filing states.

| Target | AUC | Average precision | Test base rate |
|---|---:|---:|---:|
| Activation: first 13D or 13G-to-13D | 0.674 | 0.020 | 1.07% |
| Overhang-pressure proxy | 0.634 | 0.057 | 2.65% |

The activation model is meaningfully above chance, though the low base rate keeps average
precision modest. The overhang target remains a proxy based on next-month high BOI plus
explicit reduction/exit indicators where available.

## Visual Outputs

Static figures:

- `event_curve_full.png`
- `portfolio_cumulative_full.png`
- `ml_rank_ic_full.png`
- `cost_frontier_full.png`
- `alpha_frontier_full.png`
- `local_projections_full.png`
- `family_ablation_full.png`
- `signal_deciles_full.png`

Interactive dashboard pages:

- `index_full.html`
- `portfolio_full.html`
- `cost_frontier_full.html`
- `alpha_frontier_full.html`
- `filing_flow_full.html`
- `event_curve_full.html`
- `ml_rank_ic_full.html`
- `fama_macbeth_full.html`
- `local_projections_full.html`
- `double_sorts_full.html`
- `family_ablation_full.html`
- `hazard_models_full.html`

All static figures were visually inspected for label collisions and legibility. The dashboard
bundle contains all 12 expected full-run HTML pages, and the index links to the 11 companion
pages.
