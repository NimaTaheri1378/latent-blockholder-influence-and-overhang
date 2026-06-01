# Readiness Audit

Run date: 2026-06-01

## Passed

- Full source pipeline runs on Amarel compute node under allocation `55316108`.
- WRDS extraction is cached and manifest-backed.
- EDGAR index extraction covers 2001 through 2026 YTD.
- Feature store has zero duplicate firm-month keys.
- Walk-forward ML uses time-ordered target-year predictions, not random splits.
- GPU availability is verified on A100 for the optional sequence/text path.
- Portfolio engine reports transaction-cost grids, turnover, drawdowns, hit rates, and Newey-West t-stats.
- Static figures and dashboard outputs regenerate from pipeline artifacts.
- Secret scan passes locally.

## Proposal Coverage

| Proposal item | Current status |
|---|---|
| Schema audit and frozen schema map | Complete: `configs/schema_map.yml` |
| WRDS/EDGAR extraction | Complete for EDGAR index, WRDS monthly/ownership/Compustat/CCM/FF |
| BII/BOI feature store | Complete with point-in-time monthly lagging |
| Fama-MacBeth and decile tests | Complete |
| ML ladder | Complete for Elastic Net, Random Forest, LightGBM, and ensemble |
| Cost-aware backtest | Complete |
| Hazard diagnostics | Complete with activation and overhang-pressure targets |
| Static visuals | Complete for five current figures |
| Interactive dashboards | Complete as standalone Plotly HTML companion pages |
| Public-safe release prep | In progress; no push performed |

## Material Caveats

- Full raw EDGAR filing-text enrichment is not complete. The current full run uses EDGAR index metadata plus smoke-tested accession text parsing. A production text pass should process the 154,120 unique 13D-family accessions with a resumable SEC-friendly shard runner before making claims about Item 4 text or embeddings.
- True daily 20/60 trading-day event CARs are not complete. The full CRSP daily universe was intentionally deferred; the next step is a matched-event-window pull for first 13D and 13G-to-13D events only.
- IBES coverage is blocked by unavailable `ibes.iclink`; analyst controls are therefore present only where the current fallback can populate them.
- TAQ availability was probed, but raw TAQ was not pulled. Current transaction-cost evidence uses CRSP-derived turnover and cost haircuts.
- The overhang hazard uses a forward BOI pressure proxy because explicit ownership-reduction fields are sparse in the discovered source tables.
- The 2025 forward sample is incomplete because the available CRSP monthly cache currently ends in 2024-12-31.

## Allowed Claims

- The cleaned full run supports a positive point-in-time managed BII-minus-BOI signal in Fama-MacBeth tests.
- LightGBM and the ensemble produce economically meaningful out-of-sample rank ICs in 2019-2024.
- Gross long-short portfolio results are strong; transaction costs reduce but do not eliminate the 25 bps best variant.
- The result is not yet a final paper claim about Item 4 text, daily CARs, or TAQ-calibrated implementability.

## Next Heavy Jobs

1. Run a resumable 13D-only EDGAR text enrichment job over unique accessions, storing one shard per year-quarter.
2. Pull matched CRSP daily windows for first 13D and 13G-to-13D events, then regenerate `event_curve_full.csv`.
3. Add SHAP or permutation importance for LightGBM after installing/validating the interpretability dependency on Amarel.
4. Refresh CRSP monthly through 2025 when WRDS data coverage is available.

