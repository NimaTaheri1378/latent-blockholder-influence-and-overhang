# Results Summary

Run date: 2026-06-01

This document summarizes the full private-data run currently available in the workspace.
Raw WRDS/EDGAR data remain excluded from git.

## Data Scale

- EDGAR 13D/13G index: 1,412,457 rows from 2001-01-02 to 2026-05-28.
- Unique EDGAR accessions: 710,575.
- 13D-family filings: 305,090 rows and 154,120 unique accessions.
- CRSP monthly panel: 1,216,365 firm-months from 2001-01-31 to 2024-12-31.
- Linked feature panel: 1,216,365 firm-months, 58 columns, zero duplicate `permno`-month keys.
- Linked filing-event match rate: 42.5%.

## Main Pricing Results

Fama-MacBeth cross-sections use next-month excess returns.

| Term | Coef. | NW t-stat |
|---|---:|---:|
| `managed_signal` | 0.0109 | 2.42 |
| `bii` | 0.0088 | 1.02 |
| `boi` | -0.0021 | -0.18 |
| `turnover` | -0.0007 | -2.46 |
| `illiq_proxy` | 130.80 | 4.32 |

The model-free feature IC layer points in the same direction: `managed_signal` has mean monthly Spearman IC of 0.0039 with NW t-stat 3.34; `boi` has mean IC of -0.0073 with NW t-stat -4.66.

## ML And Strategy Results

Out-of-sample prediction covers 2019-2024 because the CRSP monthly return backbone currently ends in 2024.

| Model | Mean Spearman IC | Mean Pearson IC | Months |
|---|---:|---:|---:|
| LightGBM | 0.0483 | 0.0301 | 71 |
| Ensemble | 0.0454 | 0.0287 | 71 |
| Elastic Net | 0.0211 | 0.0208 | 71 |
| Random Forest | 0.0035 | 0.0122 | 71 |

Best full-run gross strategy:

- Variant: `pred_ensemble_q80_r1`
- Cost: 0 bps
- Annual return: 17.9%
- Sharpe: 1.05
- NW t-stat: 2.58
- Max drawdown: -22.9%

Best 25 bps cost-aware strategy:

- Variant: `pred_elastic_net_smooth3_q90_r1`
- Annual return: 10.0%
- Sharpe: 0.65
- NW t-stat: 1.58
- Max drawdown: -29.3%

At 50 bps, the same variant remains positive but weak: annual return 5.3%, Sharpe 0.34. At 100 bps, the strategy is not economically attractive.

## Hazard Diagnostics

The hazard layer uses current-month features to predict next-month filing states.

| Target | AUC | Average precision | Test base rate |
|---|---:|---:|---:|
| Activation: first 13D or 13G-to-13D | 0.590 | 0.052 | 2.78% |
| Overhang-pressure proxy | 0.639 | 0.055 | 2.63% |

The overhang target is a proxy based on next-month high BOI plus any explicit exit/reduction flags, because the available source fields do not yet provide enough clean raw reduction events for a pure exit-event hazard.

## Visual Outputs

Static figures:

- `portfolio_cumulative_full.png`
- `ml_rank_ic_full.png`
- `cost_frontier_full.png`
- `family_ablation_full.png`
- `signal_deciles_full.png`

Interactive dashboard pages:

- `index_full.html`
- `portfolio_full.html`
- `cost_frontier_full.html`
- `filing_flow_full.html`
- `ml_rank_ic_full.html`
- `fama_macbeth_full.html`
- `family_ablation_full.html`
- `hazard_models_full.html`

All static figures were visually inspected for label collisions and legibility.

