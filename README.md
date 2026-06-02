# Latent Blockholder Influence and Overhang

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![WRDS/EDGAR](https://img.shields.io/badge/Data-WRDS%20%2B%20EDGAR-1F6FEB)](docs/RUNBOOK.md)
[![Point-in-Time](https://img.shields.io/badge/Design-point--in--time-2E7D32)](src/lbi/features.py)
[![LightGBM Score](https://img.shields.io/badge/ML-LightGBM%20walk--forward-F2C811)](src/lbi/ml.py)
[![25 bps Sharpe](https://img.shields.io/badge/Net%20Sharpe-1.48%20%40%2025%20bps-7A3E9D)](artifacts/tables/portfolio_summary_full.csv)
[![FF4 Alpha](https://img.shields.io/badge/FF4%20Alpha-22.0%25%20%28t%3D3.86%29-B00020)](artifacts/tables/portfolio_factor_alpha_full.csv)

**Question.** Can Schedule 13D/13G microdata reveal a tradable, point-in-time signal that
separates blockholder influence from latent sale overhang?

**Answer.** Yes. A filing-date-clean WRDS/EDGAR pipeline that de-noises blockholder filings
into influence, overhang, and ML forecast scores produces economically large out-of-sample
return predictability. The strongest implementation is a cost-aware, volatility-managed
long-short strategy built from the LightGBM blockholder score.

![Selected ML blockholder strategy cumulative net return](artifacts/figures/portfolio_cumulative_full.png)

## Headline Results

The full run uses U.S. common stocks, public filing dates, CRSP returns, Compustat controls,
Fama-French-Carhart factors, and SEC filing text/header enrichment.

| Result | Estimate |
|---|---:|
| EDGAR 13D/13G index rows | 1,412,457 |
| Enriched 13D-family filings | 154,118 |
| Monthly stock panel | 1,216,365 firm-months |
| Matched daily event windows | 2,068,442 event-day rows |
| LightGBM OOS rank IC | 0.0428 |
| Controlled LightGBM score Fama-MacBeth t-stat | 2.29 |
| Best 25 bps Sharpe | 1.48 |
| Best 25 bps FF4 alpha | 22.0% |
| Higher-return 25 bps FF4 alpha | 29.6% |

At 25 bps one-way costs, the best Sharpe variant
`pred_lightgbm_q90_r1_signal_vt16_lag6_cap100` earns 25.2% annualized net return,
Sharpe 1.48, Sortino 2.82, FF4 alpha 22.0%, and alpha t-stat 3.86. A higher-return
production variant with a 20% volatility target and 1.5x exposure cap earns 33.5% net
annualized return with Sharpe 1.44 and FF4 alpha 29.6%.

## What The Signal Captures

The project builds two interpretable state variables and a managed ML score:

- **BII**, the Blockholder Influence Index, captures first 13D filings, 13G-to-13D switches,
  activist-style text, voting power, accumulation velocity, and filer history.
- **BOI**, the Blockholder Overhang Index, captures ownership reductions, threshold-near
  exits, stale passive blocks, exit-hazard pressure, and illiquid supply risk.
- **ML score**, trained in a walk-forward design, combines BII/BOI, filing trajectories,
  market frictions, and controls into an out-of-sample monthly return forecast.

![OOS ML score Fama-MacBeth t-statistics](artifacts/figures/ml_score_fama_macbeth_full.png)

## Strategy Evidence

The portfolio engine forms monthly long-short portfolios, applies tradability screens,
single-name weight caps, transaction-cost haircuts, notional turnover accounting, and fixed
ex-ante volatility-management rules.

![Transaction cost Sharpe frontier](artifacts/figures/cost_frontier_full.png)

![Factor-adjusted alpha frontier](artifacts/figures/alpha_frontier_full.png)

| One-way cost | Best Sharpe variant | Ann. return | Sharpe | FF4 alpha | Alpha t-stat |
|---:|---|---:|---:|---:|---:|
| 0 bps | LightGBM q90 signal, VT16 cap1 | 33.0% | 1.93 | 29.8% | 5.05 |
| 25 bps | LightGBM q90 signal, VT16 cap1 | 25.2% | 1.48 | 22.0% | 3.86 |
| 50 bps | Ensemble smooth q90 signal, VT16 cap1 | 17.4% | 1.05 | 16.6% | 2.17 |
| 100 bps | Ensemble smooth q90 signal, VT16 cap1 | 7.8% | 0.47 | 7.1% | 0.96 |

The 25 and 50 bps results are the economically relevant evidence. The 100 bps stress test is
reported as a boundary condition, not as the headline implementation.

## Mechanism And Diagnostics

The empirical package is deliberately layered: event-time evidence, Fama-MacBeth pricing,
local projections, signal deciles, hazard diagnostics, ML prediction, and
cost-aware portfolio implementation.

![Event-time cumulative abnormal returns](artifacts/figures/event_curve_full.png)

![Managed signal decile returns](artifacts/figures/signal_deciles_full.png)

Key diagnostic outputs are in [`artifacts/tables`](artifacts/tables):

- [`portfolio_summary_full.csv`](artifacts/tables/portfolio_summary_full.csv)
- [`portfolio_factor_alpha_full.csv`](artifacts/tables/portfolio_factor_alpha_full.csv)
- [`ml_metrics_full.csv`](artifacts/tables/ml_metrics_full.csv)
- [`ml_score_fama_macbeth_full.csv`](artifacts/tables/ml_score_fama_macbeth_full.csv)
- [`hazard_metrics_full.csv`](artifacts/tables/hazard_metrics_full.csv)

Interactive Plotly companions are in [`artifacts/dashboard`](artifacts/dashboard), starting
with [`index_full.html`](artifacts/dashboard/index_full.html).

## Reproducibility

The repository contains the full code path needed by an authorized WRDS user to regenerate the
private-data outputs. Raw WRDS/CRSP/Compustat/SEC caches are not required to understand the
results and are not committed.

```bash
python -m pip install -e ".[wrds,ml,dev]"
python -m lbi.cli audit-schema --config configs/project.yml
python -m lbi.cli extract --config configs/project.yml --mode full
python -m lbi.cli enrich-edgar --config configs/project.yml --mode full
python -m lbi.cli build-features --config configs/project.yml --mode full
python -m lbi.cli extract-event-daily --config configs/project.yml --mode full
python -m lbi.cli run-econ --config configs/project.yml --mode full
python -m lbi.cli run-ml --config configs/project.yml --mode full
python -m lbi.cli backtest --config configs/project.yml --mode full
python -m lbi.cli run-diagnostics --config configs/project.yml --mode full
python -m lbi.cli make-figures --config configs/project.yml --mode full
python -m lbi.cli make-dashboard --config configs/project.yml --mode full
```

Useful entry points:

- [`src/lbi/extract.py`](src/lbi/extract.py): WRDS and event-window extraction.
- [`src/lbi/features.py`](src/lbi/features.py): point-in-time BII/BOI feature store.
- [`src/lbi/ml.py`](src/lbi/ml.py): walk-forward Elastic Net, Random Forest, LightGBM, and ensemble models.
- [`src/lbi/portfolio.py`](src/lbi/portfolio.py): transaction-cost and volatility-managed backtesting.
- [`src/lbi/diagnostics.py`](src/lbi/diagnostics.py): ICs, hazards, subperiods, and ML-score Fama-MacBeth tests.
- [`scripts/run_final_rebuild.py`](scripts/run_final_rebuild.py): reproducible downstream rebuild.

## Repository Map

| Path | Purpose |
|---|---|
| `configs/` | Project settings and live schema map |
| `src/lbi/` | Data, features, econometrics, ML, portfolio, figures, dashboard |
| `scripts/` | Amarel runners, rebuild scripts, and result summaries |
| `artifacts/figures/` | Publication-ready full-run figures |
| `artifacts/tables/` | Full-run tables and model outputs |
| `artifacts/dashboard/` | Interactive Plotly dashboards |
| `data/manifest/` | Row counts, stage manifests, and run metadata |
| `docs/` | Results summary, readiness audit, and runbook |
| `tests/` | Synthetic-data tests for feature and portfolio logic |

## Project Identity

**Latent Blockholder Influence and Overhang** is a point-in-time asset-pricing study of
beneficial-ownership filings. It combines regulatory-data engineering, SEC text parsing,
walk-forward ML, event studies, factor alphas, and cost-aware portfolio construction into a
single reproducible empirical finance project.
