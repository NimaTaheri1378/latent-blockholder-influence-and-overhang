# Readiness Audit

Run date: 2026-06-02

## Passed

- Full source pipeline runs on the Amarel compute node under allocation `55316108`.
- WRDS extraction is cached, narrow, manifest-backed, and avoids login-node compute.
- EDGAR index extraction covers 2001 through 2026 YTD.
- Full 13D-family SEC filing/header enrichment completed with resumable year-quarter shards.
- Matched CRSP daily event windows completed for first 13D and 13G-to-13D events.
- Feature store has zero duplicate firm-month keys.
- Walk-forward ML uses time-ordered target-year predictions, not random splits.
- GPU availability is verified on A100 for the optional sequence/text path.
- Portfolio engine reports transaction-cost grids, equal and signal weighting, tradability screens, single-name weight caps, effective-name counts, liquidity diagnostics, turnover, notional turnover, ex-ante volatility management, drawdowns, hit rates, Newey-West t-stats, Sortino, Calmar, skew, tail ratios, and Fama-French-Carhart alphas.
- OOS ML-score Fama-MacBeth diagnostics are complete for score-only and controlled specifications.
- Static figures and dashboard outputs regenerate from pipeline artifacts.
- Static figures were visually inspected for label collisions, scale problems, and legibility.
- Dashboard bundle has 13 full-run HTML pages and a working index-link inventory.

## Proposal Coverage

| Proposal item | Current status |
|---|---|
| Schema audit and frozen schema map | Complete: `configs/schema_map.yml` |
| WRDS/EDGAR extraction | Complete for EDGAR index, SEC text/header enrichment, WRDS monthly/ownership/Compustat/CCM/FF, and matched CRSP daily event windows |
| BII/BOI feature store | Complete with point-in-time monthly lagging and parsed EDGAR identity fields |
| Event study | Complete with matched trading-day windows and market-adjusted abnormal returns |
| Fama-MacBeth, decile, local-projection, and double-sort tests | Complete |
| ML ladder | Complete for Elastic Net, Random Forest, LightGBM, and ensemble |
| Cost-aware backtest | Complete with sharpened signal-weighted variants, factor alpha, concentration diagnostics, and fixed volatility-management policies |
| Hazard diagnostics | Complete with activation and overhang-pressure targets |
| Static visuals | Complete for nine full-run figures |
| Interactive dashboards | Complete as standalone Plotly HTML companion pages |
| Public-safe release prep | Local secret scan and commit prep only; no GitHub push performed |

## Empirical Strengths

- LightGBM and the ensemble produce economically meaningful out-of-sample rank ICs in 2019-2024.
- Signal-weighted top-decile ML portfolios are strong at 0, 25, and 50 bps cost assumptions.
- The best 25 bps Sharpe portfolio has annual return 25.2%, Sharpe 1.48, Sortino 2.82, FF4 alpha 22.0%, alpha t-stat 3.86, and NW t-stat 4.02.
- The higher-return 25 bps production variant has annual return 33.5%, Sharpe 1.44, FF4 alpha 29.6%, and alpha t-stat 3.69.
- The best 50 bps Sharpe portfolio now clears a Sharpe of 1.05, and the 50 bps LightGBM vol-managed variant keeps an alpha t-stat above 2.5.
- The best 25 bps strategy is not a concentrated one-name result: average max single-name weight is below 0.5%, with roughly 309 effective names per side.
- The controlled OOS Fama-MacBeth slope on the LightGBM score rank is positive and statistically meaningful, with t-stat 2.29 over 71 months.
- The activation hazard model has AUC 0.674 despite a 1.07% test base rate.
- The matched daily event-window layer now anchors event timing instead of relying only on monthly event flags.
- The feature-IC and ML-score Fama-MacBeth layers support directionality even though the simple BII-minus-BOI Fama-MacBeth slope is weaker after stricter parsing.

## Material Caveats

- The simple Fama-MacBeth `managed_signal` coefficient is positive but not statistically strong in the final text-enriched run.
- The strongest cross-sectional pricing evidence is the OOS ML score, not the standalone hand-built `managed_signal`.
- 13G-to-13D local projections are underpowered after strict parsed-holder matching and should not be interpreted as a standalone result.
- Double-sort spreads are currently weak.
- IBES coverage is blocked by unavailable `ibes.iclink`; analyst controls are therefore present only where the current fallback can populate them.
- TAQ availability was probed, but raw TAQ was not pulled. Current transaction-cost evidence uses CRSP-derived liquidity proxies and explicit bps haircuts.
- The overhang hazard uses a forward BOI pressure proxy because explicit ownership-reduction fields are sparse in the discovered source tables.
- The 2025 forward sample is incomplete because the available CRSP monthly cache currently ends in 2024-12-31.

## Allowed Claims

- The project now implements the full proposal-grade data and modeling pipeline, including SEC text/header enrichment and matched CRSP daily event windows.
- The strongest empirical evidence is in ML prediction and cost-aware, signal-weighted portfolio formation.
- LightGBM and ensemble predictions generate positive out-of-sample rank ICs over 71 months.
- The LightGBM score rank has a positive controlled OOS Fama-MacBeth slope after size, turnover, illiquidity, BII, and BOI controls.
- The best 25 bps vol-managed signal-weighted strategy remains economically and statistically strong after FF4 adjustment.
- The final run supports directional BII/BOI signal content through rank ICs and portfolio performance, but not a strong standalone Fama-MacBeth managed-signal slope.

## Forbidden Claims

- Do not claim TAQ-calibrated implementability.
- Do not claim 2025 OOS performance until CRSP monthly data extend past 2024-12-31.
- Do not claim a strong 13G-to-13D local-projection effect from the current sparse switch sample.
- Do not present the final Fama-MacBeth `managed_signal` slope as the headline evidence.
- Do not present 100 bps transaction-cost results as strong; the strengthened portfolio remains weak at that cost level.

## Useful Next Jobs

1. Add SHAP or permutation importance for LightGBM after validating the dependency on Amarel.
2. Build a TAQ-calibrated cost appendix if raw TAQ access and storage budget are approved.
3. Refresh CRSP monthly through 2025 when WRDS data coverage is available.
4. Add a stricter holding-period and capacity sensitivity grid around the 25 and 50 bps signal-weighted strategies.
