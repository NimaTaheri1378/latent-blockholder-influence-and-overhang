# Latent Blockholder Influence and Overhang

## Executive summary

The strongest single project I recommend is a **filing-date-clean asset-pricing study of blockholder influence shocks and latent sale overhang**, built around the WRDS **`block_all`** product in your uploaded “accessible yes” inventory, with **CRSP**, **CRSP/Compustat Merged**, **Compustat North America**, **Fama–French benchmark factors**, and optional **IBES**, **TAQ**, and **EDGAR text enrichment**. The core idea is to stop treating large-shareholder filings as one-dimensional corporate-governance events and instead recover **two distinct priced state variables** from Schedule **13D/13G** microdata: an **influence shock** that captures newly revealed governance pressure or activism, and an **overhang shock** that captures future non-fundamental supply pressure from large holders likely to exit. Schedules 13D and 13G are precisely about beneficial ownership above 5%; 13D contains richer disclosures including the **purpose of transaction**, while 13G is the streamlined alternative for passive or otherwise exempt holders. Those filings are submitted through EDGAR, which also hosts third-party filings such as Schedule 13D electronically. citeturn26search0turn16search7turn16news0turn27search0

This project is meaningful for a finance PhD because it combines **point-in-time disclosure timing**, **high-dimensional filing classification**, **event-time governance economics**, **cross-sectional return prediction**, and **state-dependent portfolio implementation** in one coherent research design. It is attractive to a quant employer because it naturally demonstrates end-to-end skill in **regulatory-data engineering**, **survival and hazard modelling**, **panel ML**, **cost-aware backtesting**, **interpretability**, and **production-quality software engineering**. It is also genuinely different from the attached notes, which already span options-implied tail risk, option-surface geometry, insider filings, segment geography, SEC risk text, multiple corporate-bond and bond-to-equity directions, production networks, 13F ownership fragility, human-capital diffusion, gatekeeper frictions, refinancing walls, mutual-fund fire-sale pressure, bank duration/deposit-franchise risk, patents, and as-filed fundamentals. It is therefore orthogonal rather than iterative relative to your existing research slate and the options/PEAD-style public profile referenced in those notes. fileciteturn0file0 fileciteturn0file1 fileciteturn0file2 fileciteturn0file3 fileciteturn0file4 fileciteturn0file7 fileciteturn0file8 fileciteturn0file9 fileciteturn0file10 fileciteturn0file11 fileciteturn0file12 fileciteturn0file13

The best research question is:

> **Can one recover a priced firm-level governance and supply-pressure shock from Schedule 13D/13G filing microdata by separating genuine influence revelation from passive ownership and latent exit overhang in real time?**

My recommendation is to make the project deliberately two-stage. In **stage one**, classify filings and holder trajectories: first filings, amendments, 13G-to-13D switches, activist-style Item 4 text, reductions in beneficial ownership, threshold-near exits, and stale blocks. In **stage two**, aggregate those transaction histories into firm-day and firm-month signals and test whether they price **next-month excess returns**, **post-filing drift**, and **downside-risk outcomes** out of sample. That structure is academically defensible and commercially legible. Recent ML work already shows that activist-target prediction is a viable predictive problem, while modern deep asset-pricing work shows that flexible conditional models can improve Sharpe, pricing errors, and explained variation when used with economically disciplined features. citeturn11academia0turn17academia0

A concise project blueprint is below.

| Component | Recommended choice |
|---|---|
| Working title | **Latent Blockholder Influence and Overhang** |
| Market | U.S. common equities |
| Primary WRDS differentiator | `block_all` |
| Core signal families | **Influence shock** and **overhang shock** |
| Main outcomes | Next-month excess returns, 20/60-trading-day abnormal returns, downside-risk labels |
| Main econometric tools | Event studies, local projections, Fama–MacBeth, discrete-time hazard models |
| Main ML tools | Elastic Net, Random Forest, LightGBM ranker/regressor, text embeddings, optional transformer sequence model |
| Default headline sample | 2004–2023 for main paper, 2024–2025 forward OOS, 2026 YTD reserved for final demo |
| Key value proposition | Distinct from the attached notes and strong for both academic and hiring-quant audiences |

## Why this is the right project

The critical intellectual move is to recognise that not all large-holder filings mean the same thing. A new **SC 13D** often reveals concentrated intent, potential governance pressure, or a shift from passive to active engagement; a **SC 13G** often captures large but non-controlling ownership under different exemptions; amendments can reveal either information or impending supply. The market plausibly processes these channels at different speeds because Schedule 13D can include the **purpose of transaction**, funding information, and exhibits, whereas Schedule 13G is deliberately lighter. That is exactly why a raw “any large-holder filing” variable is too crude for a serious paper. citeturn26search0turn16news0turn11news4

This also gives you a better novelty story than a standard “event alpha” paper. The project is not merely asking whether activism announcements move prices on impact. It is asking whether **the latent trajectory of beneficial ownership itself** contains a persistent, underreacted state variable that prices future returns. That is more in the spirit of modern empirical asset pricing: start from an economically meaningful and difficult-to-process public signal, then test whether the cross-section reflects incomplete and delayed incorporation. The attached ideas already exploit insider, option, network, bank, filing-text, and credit channels. Beneficial-ownership microstructure is the clean gap in that set. fileciteturn0file0 fileciteturn0file1 fileciteturn0file7 fileciteturn0file8 fileciteturn0file13

The hypotheses should be fixed in advance and should read like an asset-pricing paper rather than a notebook project.

| Hypothesis | Statement | Main empirical implication |
|---|---|---|
| Influence revelation | First 13D filings and 13G→13D switches with activist-like text predict positive future abnormal returns | Governance alpha should persist beyond announcement windows |
| Overhang pressure | Negative amendments, falling block size, and near-threshold ownership indicate future exit pressure and predict underperformance | Mechanical supply should matter more where liquidity is limited |
| Attention frictions | The signal is stronger in smaller, lower-coverage, less liquid, and more complex firms | Slower information incorporation should amplify predictability |
| State dependence | Overhang is more negative in weak-liquidity / high-volatility regimes; influence shocks are stronger when governance value is scarce | Signal strength should vary with market state |
| De-noising matters | Models that distinguish influence from overhang beat raw filing indicators | Two-stage ML should dominate simple event flags |

My recommendation is to name the two flagship characteristics **BII** and **BOI**:

\[
\text{BII}_{i,t} = \text{Blockholder Influence Index}_{i,t}
\]

\[
\text{BOI}_{i,t} = \text{Blockholder Overhang Index}_{i,t}
\]

Then test both their standalone pricing power and a combined managed signal. That creates a coherent paper and a memorable repository narrative.

## Research design and data architecture

The project should be built as a **monthly asset-pricing panel with daily event overlays**. The monthly panel is the main paper. The daily event panel is where you prove the mechanism. Use only **public availability dates**, never report dates or quarter-end proxies. EDGAR is the right audit trail because it is the SEC’s filing system and includes these third-party beneficial-ownership filings electronically. citeturn27search0

The sample should be explicitly staged. My preferred design is:

| Layer | Period | Purpose |
|---|---|---|
| Warm-up | 2001–2003 | Build lagged histories, ownership trajectories, and text vocabularies |
| Main estimation sample | 2004–2023 | Headline paper tables and model development |
| Forward test | 2024–2025 | Strict out-of-sample validation |
| Frozen interview/demo holdout | 2026 YTD | Final dashboard and portfolio demo only |

That split is conservative and hiring-friendly. It avoids a paper that is “optimised on the latest period” while still leaving a modern live-looking window.

### Data stack

The base stack should be conservative and point-in-time.

| Layer | Source | Role |
|---|---|---|
| Beneficial ownership | WRDS `block_all` | Primary filing microdata for blockholders |
| Filing metadata and raw text | SEC EDGAR | Acceptance time, accession number, raw filing text, Item 4 enrichment |
| Returns and implementation | CRSP daily and monthly | Excess returns, prices, delists, liquidity and turnover proxies |
| Linkage | CRSP/Compustat Merged | Historical PERMNO–GVKEY mapping |
| Fundamentals | Compustat North America | Characteristics and slow-moving controls |
| Benchmarks | Kenneth French factor library / WRDS `ff_all` | Risk adjustment and spanning tests |
| Attention controls | IBES optional | Coverage, dispersion, revision intensity |
| Trading-cost appendix | TAQ or TAQ-derived liquidity if available | Better cost calibration |

CRSP’s research data products are explicitly designed for rigorous longitudinal research, with daily and monthly stock data, survivor-bias-free histories, permanent identifiers such as **PERMNO/PERMCO**, and the CRSP/Compustat Merged database for time-varying linkage to fundamentals. citeturn31search0

### Exact fields to extract

Because WRDS physical schemas can vary across installations, the first script in the repo should create a frozen `configs/schema_map.yml` that maps live columns to project-standard aliases. The **field families** are not optional, however; they follow the information actually disclosed in 13D/13G filings.

| Filing family | Exact aliases to create in your project | Why it matters |
|---|---|---|
| Filing header | `accession_no`, `form_type`, `is_amendment`, `filed_date`, `accepted_datetime`, `issuer_cik`, `issuer_name`, `issuer_ticker`, `issuer_cusip` | Causal timing and issuer resolution |
| Holder identity | `holder_name`, `holder_cik`, `holder_type`, `is_group_filing`, `citizenship_or_entity_type` | Heterogeneity across passive, activist, strategic, and institutional holders |
| Ownership level | `shares_beneficially_owned`, `pct_of_class`, `shares_prev`, `pct_prev`, `delta_shares`, `delta_pct` | Core economic state variable |
| Voting / dispositive power | `sole_vote`, `shared_vote`, `sole_dispositive`, `shared_dispositive` | Distinguish genuine control potential from passive exposure |
| Intent / purpose | `item4_text`, `purpose_tag`, `board_seat_flag`, `strategic_intent_flag`, `financing_flag`, `exhibit_flag` | Detect activism and governance pressure |
| Filing-history state | `first_13d_flag`, `first_13g_flag`, `g_to_d_switch_flag`, `d_to_g_switch_flag`, `reduction_flag`, `near_threshold_exit_flag`, `days_since_last_filing`, `amendment_count_252d` | Trajectory information |
| Text embeddings | `item4_embedding_*`, `purpose_topic_*`, `sentiment_or_assertiveness_score` | High-dimensional alternative-data layer |

Schedules 13D and 13G are suitable for this because they are not just threshold notices. They carry information about beneficial ownership, form type, passive-versus-active status, and, in the case of 13D, the **purpose of transaction** and related exhibits. citeturn26search0turn16search7turn11news4

The equity and accounting controls should be standard enough that nobody can dismiss the strategy as a hidden size/value/liquidity bet.

| Source | Variables |
|---|---|
| CRSP monthly | `permno`, `date`, `ret`, `retx`, `prc`, `shrout`, `vol`, `dlret` |
| CRSP daily | `permno`, `date`, `ret`, `retx`, `prc`, `shrout`, `vol`, `dlret` |
| Compustat annual / quarterly | `at`, `sale`, `ceq`, `seq`, `txditc`, `pstkrv`, `pstkl`, `pstk`, `ib`, `ni`, `oancf`, `capx`, `ppent`, `dltt`, `dlc`, `che`, `xrd`, `act`, `lct`, `invt`, `rect`, `ap`, `csho`, `prcc_f`, `rdq` |
| Optional IBES | analyst count, forecast dispersion, revisions, earnings announcement dates |

### Preprocessing and feature engineering

The preprocessing pipeline should be deterministic and leakage-proof.

```mermaid
flowchart LR
    A[Schema audit and live table mapping] --> B[Extract blockholder filings from WRDS]
    A --> C[Pull CRSP / CCM / Compustat / FF factors]
    A --> D[Pull EDGAR filing text and acceptance metadata]

    B --> E[Resolve holder-target identities]
    D --> F[Parse Item 4 and filing exhibits]
    E --> G[Build holder trajectory table]
    F --> G

    C --> H[Build tradable stock-month backbone]
    G --> I[Construct BII and BOI feature store]
    H --> I

    I --> J[Econometric baseline tests]
    I --> K[ML and sequence models]
    J --> L[Portfolio construction and costs]
    K --> L
    L --> M[Figures, dashboard, paper, docs site, GitHub release]
```

Feature engineering should be organised into five blocks:

| Block | Representative features | Interpretation |
|---|---|---|
| Blockholder influence | `first_13d_flag`, `g_to_d_switch_flag`, Item 4 activism topic probabilities, board-seat / strategic-intent mentions, rapid accumulation velocity | Governance or information revelation |
| Overhang / supply | recent ownership reductions, cumulative negative amendments, distance to 5% threshold, stale large passive blocks, inferred exit hazard | Future mechanical selling pressure |
| Holder quality | historical success of filer, activist profile, concentration of filer portfolio, past target outcomes | Not all holders are equally informative |
| Market frictions | Amihud illiquidity, turnover, price level, bid-ask proxies, short-term reversal, idiosyncratic volatility | Underreaction should depend on execution frictions |
| Standard controls | size, book-to-market, momentum, profitability, investment, leverage, issuance, analyst coverage | Guard against “hidden anomaly” criticism |

A practical innovation I strongly recommend is a **filer history model**. For each holder, compute trailing success metrics such as average target CARs, typical holding horizon, activist share of filings, and amendment cadence. That turns the raw filing into a richer conditional signal.

## Models, validation, backtesting, and identification

The modelling stack should be layered. Start transparent, then become more flexible only when you have already shown the economics.

### Econometric and ML model ladder

| Model | Role | Why it belongs |
|---|---|---|
| Event-study CAR / BHAR panel | Mechanism validation | Shows that market reaction extends beyond day 0 |
| Local projections | Horizon-by-horizon IRFs after filing events | Best way to visualise timing of underreaction |
| Fama–MacBeth cross-sections | Main asset-pricing benchmark | Academic gold standard for expected-return slopes |
| Discrete-time logit / hazard | Predict activist activation or exit overhang | Natural fit for filing trajectories |
| Elastic Net | Sparse, stable linear challenger | Good baseline for high-dimensional engineered features |
| Random forest | Nonlinear benchmark | Checks interaction gains without ranking-specific assumptions |
| LightGBM ranker / regressor | Main production ML model | Handles tabular interactions efficiently and supports ranking problems; the framework is built for ranking, classification, and regression tasks. citeturn29search1 |
| Optional sequence model | GRU / Transformer over holder–issuer filing history | Uses your GPU where it actually adds value |
| Optional causal ML | Causal forest / DML on 13G→13D switch effects | Helps estimate heterogeneous treatment patterns, not pure causal proof |

There is already a modern precedent for using interpretable ML on activist-investing problems: recent work shows that activist-target prediction is viable with out-of-sample AUC performance and Shapley-style explanation tools. More broadly, deep asset-pricing research shows that flexible models can outperform benchmark approaches in Sharpe, explained variation, and pricing errors when the feature design is economically structured rather than purely black-box. citeturn11academia0turn17academia0

### Training and validation scheme

Do **not** use random train/test splits. Use a fully time-ordered design.

| Layer | Recommended scheme |
|---|---|
| Filing text classifier | Expanding window; year-by-year forward validation |
| Monthly return forecasts | Rolling or expanding window; monthly rebalancing, annual hyperparameter refresh |
| Hyperparameter tuning | Nested walk-forward validation |
| Event studies | Purged windows with embargo to avoid overlap contamination |
| Final model choice | Fixed using pre-2024 data only |
| Final reported OOS | 2024–2025 only |
| Final untouched demo | 2026 YTD |

My recommended concrete split is:

- **Train:** 2004–2014  
- **Validation:** 2015–2018  
- **Test:** 2019–2023  
- **Forward OOS:** 2024–2025  
- **Frozen demo:** 2026 YTD

This is stringent enough for a paper and legible enough for an employer.

### Evaluation metrics

Use both **statistical** and **economic** metrics; the point is not a single t-stat.

| Metric family | Exact metrics | Interpretation |
|---|---|---|
| Statistical prediction | OOS \(R^2\), rank IC, Spearman IC, AUC-ROC, PR-AUC, Brier score, calibration slope | Whether the model predicts and ranks well |
| Event-time inference | CAR, BHAR, local-projection coefficients, Newey–West t-stats, wild bootstrap CIs | Whether filing shocks have persistent effects |
| Asset-pricing | Monthly Fama–MacBeth slope, FF3/FF5/UMD alpha, GRS-style comparisons, test-asset \(R^2\) | Whether BII and BOI are priced |
| Portfolio economics | Annualised Sharpe, Sortino, max drawdown, Calmar, hit ratio, skew, tail ratio | Strategy attractiveness |
| Implementation | Turnover, average holding period, participation rate, bps cost drag, break-even cost, capacity | Whether the alpha survives trading friction |
| Stability | Feature-importance stability, signal half-life, regime sensitivity, performance-by-liquidity bucket | Whether the result is robust and scalable |

### Identification and robustness

This project is predictive first, but you should still build **credible mechanism tests**.

The sharpest identification design is the **13G→13D switch**. A switch from a passive-style filing regime into a 13D-style regime is a materially cleaner revelation of intent than an average ownership change. Treat that as the flagship quasi-treatment and estimate event-time responses with firm, industry, and time controls. Schedules 13G and 13D exist precisely because passive and active beneficial ownership are not the same disclosure object. citeturn16search7turn11news4

Your robustness pack should include:

| Robustness check | Why it matters |
|---|---|
| Filing date versus report date versus intentionally wrong alignment | Leak test |
| First 13D only versus all amendments | Signal concentration |
| Excluding major earnings, M&A, tender-offer, and SEO windows | Avoid repackaging other event premia |
| Universe cuts by price, cap, ADV, and shortability proxies | Implementation realism |
| Filer-type subsamples | Strategic versus activist versus institutional heterogeneity |
| Excluding microcaps | Prevent “only works in tiny names” criticism |
| Alternative factor adjustments | Check spanning versus FF3, FF5, UMD and liquidity-style controls |
| Text-free versus text-augmented models | Quantify the value of Item 4 enrichment |
| Placebo re-assignment within industry-month | Null distribution sanity check |
| Stability across market states | Regime dependence audit |

### Interpretability

Do not use ML without a serious interpretability layer. For tree-based models, use **SHAP**; the method was explicitly designed as a unified way to attribute feature importance to predictions. For interaction-heavy models, complement SHAP with **ICE** and **partial dependence** style plots, because average partial relationships can hide heterogeneous responses. citeturn30academia0turn30academia2

My recommendation is to interpret the final system on three levels:

| Level | Tool | What it answers |
|---|---|---|
| Global | SHAP summary, grouped SHAP by feature family | What generally drives prediction |
| Conditional | ICE / ALE / interaction heatmaps | When the signal works best |
| Asset-pricing | BII and BOI factor-mimicking portfolios | Whether the model collapses into interpretable risks |

## Visualisation and reporting package

This project can be made unusually beautiful. That matters because the topic is complicated and the right charts make the economics immediately graspable.

### Suggested static publication figures

| Figure | Purpose | Format |
|---|---|---|
| Filing-timing event study by form type | Show immediate and post-event drift | Static matplotlib PDF/SVG |
| CAR curves for 13G→13D switches | Clean mechanism chart | Static |
| Decile spread bar chart with FF-adjusted alphas | Main cross-sectional result | Static |
| BII and BOI coefficient paths over time | Stability and regime dependence | Static |
| SHAP beeswarm and grouped importance | Explain the production model | Static |
| ICE/ALE plots for core nonlinearities | Show interaction structure | Static |
| Turnover versus net alpha frontier | Implementation realism | Static |
| Cost-haircut sensitivity surface | Show robustness to costs | Static |
| Filer-cohort heatmap | Which holder types matter | Static |
| Precision-recall / calibration plot | Classifier evaluation | Static |

### Suggested interactive visuals

| Visual | User story | Tooling |
|---|---|---|
| Filing explorer | Click a firm and see every 13D/13G/Amendment over time, ownership path, price path, and model score | Plotly Dash or Panel |
| Holder–target network | Explore which holders cluster together and which targets repeatedly attract influence shocks | Plotly + NetworkX / PyVis |
| Event-study explorer | Filter by form type, filer type, liquidity bucket, or industry | Plotly |
| Factor dashboard | View monthly BII/BOI returns, alpha, drawdown, turnover, and exposures | Dash / Streamlit |
| Regime surface | Interactive heatmap of signal efficacy by VIX/liquidity/coverage state | Altair / Plotly |
| Text-topic browser | Inspect Item 4 topics and exemplar filings | Dash / Panel |

A clean figure philosophy is:

- **Static figures** for the paper and README.  
- **Interactive HTML** companions for the docs site and interviews.  
- Never force the reader to use the interactive layer to understand the result.

## Implementation, documentation, and GitHub release

Your hardware is more than sufficient for this project. The CPU/RAM side is ideal for **large Parquet joins, rolling panel features, and bootstraps**. The 40GB GPU is appropriate for **filing-text embeddings**, a medium-sized **sequence model**, and SHAP on sampled batches. You do **not** need frontier-scale LLMs.

### Recommended library stack

| Layer | Python-first recommendation | R-optional alternative |
|---|---|---|
| WRDS access and SQL | `wrds`, `sqlalchemy`, `duckdb` | `RPostgres`, `dbplyr` |
| Data engineering | `polars`, `pandas`, `pyarrow`, `numpy` | `data.table`, `arrow` |
| Econometrics | `statsmodels`, `linearmodels`, `lifelines` | `fixest`, `survival` |
| ML | `scikit-learn`, `lightgbm`, `xgboost` | `glmnet`, `ranger`, `xgboost` |
| Deep learning / text | `torch`, `pytorch-lightning`, `transformers`, `sentence-transformers` | `torch` for R if needed |
| Causal ML | `econml`, `doubleml` | `DoubleML` |
| Interpretability | `shap`, `pdpbox`, custom ICE/ALE | `iml`, `DALEX` |
| Visuals | `matplotlib`, `plotly`, `altair` | `ggplot2`, `plotly` |
| App / dashboard | `dash`, `panel`, or `streamlit` | `shiny` |
| Reproducibility | `pytest`, `ruff`, `mypy`, `pre-commit`, `nox`, `conda-lock` | `testthat`, `renv` |

### Suggested repository structure

| Path | Purpose |
|---|---|
| `README.md` | Paper-style landing page |
| `LICENSE` | Open-source licence for code |
| `configs/schema_map.yml` | Frozen live WRDS schema bindings |
| `configs/project.yml` | Sample dates, universes, cost assumptions |
| `sql/` | Raw extraction SQL templates |
| `src/data/` | Extraction, linkage, EDGAR enrichment |
| `src/text/` | Item 4 parsing, embeddings, topic tagging |
| `src/features/` | BII, BOI, controls, lagging logic |
| `src/models/econ/` | Event studies, Fama–MacBeth, local projections |
| `src/models/ml/` | Elastic Net, RF, LightGBM, sequence models |
| `src/portfolio/` | Signal formation, portfolio rules, costs |
| `src/eval/` | Metrics, alpha attribution, robustness |
| `src/plots/` | Static figure generators |
| `src/dashboard/` | Interactive app |
| `notebooks/` | Human-readable research notebooks only |
| `paper/` | Paper manuscript and appendix |
| `docs/` | GitHub Pages / MkDocs site |
| `tests/` | Unit, integration, and synthetic-data tests |
| `.github/workflows/` | CI for linting, tests, docs build |
| `docker/` | Dockerfile and compose config |
| `artifacts/` | Generated tables, figures, model cards |
| `data/manifest/` | Query manifests and hashes, never raw WRDS data |
| `data/synthetic/` | Synthetic sample for public tests |

### Build order and deliverables

The repository should ship real research artefacts, not just notebooks.

| Deliverable | Exact content |
|---|---|
| Extraction layer | `schema_audit.py`, `extract_blockholders.py`, `extract_crsp_comp.py`, `enrich_edgar.py` |
| Feature store | `build_filing_panel.py`, `build_bii_boi.py`, `build_controls.py` |
| Baseline analysis | event studies, local projections, FM regressions, double sorts |
| ML layer | text model, hazard model, cross-sectional ranker/regressor |
| Backtester | cost-aware monthly portfolio engine with daily execution assumptions |
| Figure pack | PDF, SVG, PNG, and HTML outputs |
| Interactive demo | one dashboard with five tabs |
| Documentation site | methods, schema, figures, dashboards, replication steps |
| Paper-style report | main text plus appendix |
| Release | tagged `v1.0.0` with changelog and reproducibility instructions |

### Reproducibility standard

The public repository should never contain raw WRDS data. Instead it should contain:

- exact SQL templates,
- a schema map,
- a machine-readable **data manifest** with hashes and row counts,
- synthetic toy data for tests,
- locked environments,
- a deterministic build order,
- and scripts that rerun everything for an authorised user.

I would use the following public-release rule:

> **Every headline figure must be buildable from `make all` or an equivalent task runner, except the raw private-data extraction step, which must be replaced by a documented user-run script.**

### Mermaid release flow

```mermaid
flowchart TD
    A[Schema audit] --> B[Private WRDS extraction]
    B --> C[Private feature store]
    C --> D[Public synthetic mirrors for tests]
    C --> E[Econometric models]
    C --> F[ML models]
    E --> G[Backtests]
    F --> G
    G --> H[Static figure pack]
    G --> I[Interactive dashboard]
    H --> J[Paper PDF]
    I --> K[Docs site]
    J --> L[GitHub release]
    K --> L
```

## Timeline, milestones, and limitations

A realistic total budget is **270 to 330 hours**. That is enough to produce a serious paper-grade repository without pretending you are writing a dissertation chapter from scratch.

### Milestones and estimated hours

| Milestone | Hours | Output |
|---|---:|---|
| Project scoping and schema audit | 15–20 | `schema_map.yml`, table inventory, final sample decision |
| Extraction and linkage | 30–40 | Raw filing panel, CRSP/Compustat backbone, EDGAR enrichment |
| Filing parser and text layer | 30–45 | Item 4 parser, topic labels, embeddings |
| Feature store | 35–45 | BII/BOI and controls, point-in-time monthly panel |
| Econometric baseline | 30–40 | Event studies, FM results, first tables |
| ML and hazard models | 35–45 | Elastic Net, RF, LightGBM, activation/exit hazards |
| Backtesting and costs | 20–30 | Long–short strategy, cost frontier, exposure audit |
| Visual package and dashboard | 20–30 | Static figures and interactive app |
| Paper, docs, tests, release | 35–45 | README, manuscript, CI, public release |

### Recommended delivery cadence

```mermaid
gantt
    title Latent Blockholder Influence and Overhang
    dateFormat  YYYY-MM-DD
    section Foundation
    Scope and schema audit            :a1, 2026-06-01, 10d
    Extraction and linkage            :a2, after a1, 18d
    section Core research
    Filing parser and text features   :b1, after a2, 15d
    Feature store and controls        :b2, after b1, 15d
    Econometric baselines             :b3, after b2, 15d
    section Modelling
    Hazard and ML models              :c1, after b3, 18d
    Backtesting and transaction costs :c2, after c1, 10d
    section Packaging
    Figures and dashboard             :d1, after c2, 10d
    Paper and appendix                :d2, after d1, 12d
    CI, docs, and GitHub release      :d3, after d2, 8d
```

### Open questions and limitations

Two items are genuinely unresolved until you run the schema audit. First, the exact physical table and column names inside **`block_all`** may differ from the project aliases above. Second, the degree to which **full Item 4 text or parsed intent metadata** is already present in your WRDS entitlement is unknown; if it is absent, the correct fallback is to enrich from **EDGAR accession-level text** rather than weaken the project. Those are implementation details, not thesis threats, but they should be stated explicitly in the README. The design is also observational rather than fully causal; the cleanest mechanism test is the **13G→13D switch**, but the headline contribution should still be presented as **point-in-time expected-return pricing**, not as definitive corporate-governance causality. citeturn27search0turn16search7turn11news4

The final public narrative should be:

> *I built a point-in-time WRDS asset-pricing pipeline that de-noises Schedule 13D/13G blockholder filings into governance influence and sale-overhang shocks, validates them with event studies and firm-month pricing tests, and ships the result as a tested, documented, cost-aware GitHub research repository.*

That is a much stronger signal than “another anomaly notebook,” and it is materially different from the research directions already in the attached files. fileciteturn0file0 fileciteturn0file7 fileciteturn0file8 fileciteturn0file13