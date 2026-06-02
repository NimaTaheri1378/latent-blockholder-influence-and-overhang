from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json, write_text


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _write_index(out_dir: Path, mode: str, outputs: list[str]) -> str:
    links = []
    for path in outputs:
        p = Path(path)
        links.append(f'<li><a href="{p.name}">{p.stem.replace("_", " ").title()}</a></li>')
    body = "\n".join(links)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Latent Blockholder Influence and Overhang Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; }}
    h1 {{ font-size: 28px; margin-bottom: 8px; }}
    p {{ max-width: 760px; line-height: 1.45; }}
    li {{ margin: 10px 0; font-size: 17px; }}
  </style>
</head>
<body>
  <h1>Latent Blockholder Influence and Overhang</h1>
  <p>Interactive companion views for the {mode} run. Raw WRDS data are not embedded here; these pages use generated private-run tables and model outputs.</p>
  <ul>
    {body}
  </ul>
</body>
</html>
"""
    path = out_dir / f"index_{mode}.html"
    write_text(path, html)
    return str(path)


def make_dashboard(cfg: ProjectConfig, mode: str = "smoke") -> dict:
    ensure_tree(cfg)
    out_dir = cfg.dashboard_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    port_path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    if port_path.exists():
        port = pd.read_parquet(port_path)
        if not port.empty:
            summary_path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
            chosen_variant = None
            if summary_path.exists() and "variant" in port.columns:
                summary = pd.read_csv(summary_path)
                candidates = summary[summary["cost_bps"].eq(25.0)]
                if not candidates.empty:
                    chosen_variant = candidates.sort_values("sharpe", ascending=False)["variant"].iloc[0]
                    port = port[port["variant"].eq(chosen_variant)].copy()
            port = port.sort_values("signal_month")
            port["cum_net"] = port.groupby("cost_bps")["long_short_net"].transform(lambda s: (1 + s.fillna(0)).cumprod() - 1)
            fig = px.line(
                port,
                x="signal_month",
                y="cum_net",
                color="cost_bps",
                title="Selected ML Blockholder Strategy: Cumulative Net Return",
                labels={"cum_net": "Cumulative return", "signal_month": "Month", "cost_bps": "Cost bps"},
                hover_data=["variant"] if "variant" in port.columns else None,
            )
            if chosen_variant:
                fig.add_annotation(
                    xref="paper",
                    yref="paper",
                    x=0.01,
                    y=0.98,
                    text=chosen_variant,
                    showarrow=False,
                    align="left",
                )
            path = out_dir / f"portfolio_{mode}.html"
            fig.write_html(path)
            outputs.append(str(path))
    summary = _read_csv(cfg.table_dir / f"portfolio_summary_{mode}.csv")
    if not summary.empty and {"cost_bps", "sharpe", "variant"}.issubset(summary.columns):
        top_variants = summary.sort_values("sharpe", ascending=False).groupby("cost_bps").head(1)["variant"].drop_duplicates()
        frontier = summary[summary["variant"].isin(top_variants)].copy()
        frontier["display_variant"] = (
            frontier["variant"]
            .str.replace("pred_", "", regex=False)
            .str.replace("elastic_net", "enet", regex=False)
            .str.replace("lightgbm", "lgbm", regex=False)
            .str.replace("ensemble", "ens", regex=False)
            .str.replace("_smooth3", " s3", regex=False)
            .str.replace("vt16_lag6_cap100", "VT16 cap1", regex=False)
            .str.replace("vt20_lag6_cap150", "VT20 cap1.5", regex=False)
            .str.replace("_", " ", regex=False)
        )
        fig = px.line(
            frontier.sort_values(["variant", "cost_bps"]),
            x="cost_bps",
            y="sharpe",
            color="display_variant",
            markers=True,
            title="Transaction-Cost Sharpe Frontier",
            labels={"cost_bps": "One-way cost (bps)", "sharpe": "Annualized Sharpe"},
            hover_data=[
                c
                for c in ["ann_return", "ann_vol", "nw_t", "alpha_ann", "alpha_t_nw", "avg_turnover", "avg_max_name_weight"]
                if c in frontier.columns
            ],
        )
        path = out_dir / f"cost_frontier_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    if not summary.empty and {"cost_bps", "alpha_ann", "alpha_t_nw", "variant"}.issubset(summary.columns):
        alpha_variants = (
            summary.sort_values("alpha_t_nw", ascending=False).groupby("cost_bps").head(1)["variant"].drop_duplicates()
        )
        alpha_frontier = summary[summary["variant"].isin(alpha_variants)].copy()
        alpha_frontier["display_variant"] = (
            alpha_frontier["variant"]
            .str.replace("pred_", "", regex=False)
            .str.replace("elastic_net", "enet", regex=False)
            .str.replace("lightgbm", "lgbm", regex=False)
            .str.replace("ensemble", "ens", regex=False)
            .str.replace("_smooth3", " s3", regex=False)
            .str.replace("vt16_lag6_cap100", "VT16 cap1", regex=False)
            .str.replace("vt20_lag6_cap150", "VT20 cap1.5", regex=False)
            .str.replace("_", " ", regex=False)
        )
        fig = px.line(
            alpha_frontier.sort_values(["variant", "cost_bps"]),
            x="cost_bps",
            y="alpha_ann",
            color="display_variant",
            markers=True,
            title="Factor-Adjusted Alpha Frontier",
            labels={"cost_bps": "One-way cost (bps)", "alpha_ann": "Annualized FF4 alpha"},
            hover_data=[
                c
                for c in ["alpha_t_nw", "sharpe", "ann_return", "avg_turnover", "avg_max_name_weight"]
                if c in alpha_frontier.columns
            ],
        )
        path = out_dir / f"alpha_frontier_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    events_path = cfg.processed_dir / f"events_linked_{mode}.parquet"
    if events_path.exists():
        events = pd.read_parquet(events_path)
        if not events.empty and {"signal_month", "form_type_norm"}.issubset(events.columns):
            counts = events.groupby(["signal_month", "form_type_norm"], as_index=False).size()
            fig = px.area(
                counts,
                x="signal_month",
                y="size",
                color="form_type_norm",
                title="Blockholder Filing Flow by Form Type",
                labels={"size": "Filings", "signal_month": "Month", "form_type_norm": "Form"},
            )
            path = out_dir / f"filing_flow_{mode}.html"
            fig.write_html(path)
            outputs.append(str(path))
    event_curve = _read_csv(cfg.table_dir / f"event_curve_{mode}.csv")
    if not event_curve.empty and {"rel_day", "car"}.issubset(event_curve.columns):
        label_map = {
            "all_tracked": "All tracked 13D events",
            "first_13d": "First 13D",
            "g_to_d_switch": "13G-to-13D switch",
            "tracked_event": "Tracked event",
        }
        if "event_type" in event_curve.columns:
            event_curve["event_label"] = event_curve["event_type"].astype(str).map(label_map).fillna(event_curve["event_type"])
        else:
            event_curve["event_label"] = "Tracked event"
        fig = px.line(
            event_curve.sort_values(["event_label", "rel_day"]),
            x="rel_day",
            y="car",
            color="event_label",
            title="Event-Time Cumulative Abnormal Returns Around 13D Filings",
            labels={"rel_day": "Trading days relative to accepted filing", "car": "Average CAR", "event_label": ""},
            hover_data=["ar", "n"] if {"ar", "n"}.issubset(event_curve.columns) else None,
        )
        path = out_dir / f"event_curve_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    ml = _read_csv(cfg.table_dir / f"ml_metrics_{mode}.csv")
    if not ml.empty and {"model", "mean_spearman_ic"}.issubset(ml.columns):
        fig = px.bar(
            ml.sort_values("mean_spearman_ic", ascending=False),
            x="model",
            y="mean_spearman_ic",
            title="Out-of-Sample Monthly Rank IC by Model",
            labels={"model": "Model", "mean_spearman_ic": "Mean Spearman IC"},
            hover_data=["mean_pearson_ic", "oos_r2", "months", "n"],
        )
        path = out_dir / f"ml_rank_ic_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    score_fmb = _read_csv(cfg.table_dir / f"ml_score_fama_macbeth_{mode}.csv")
    if not score_fmb.empty and {"model", "spec", "is_score_term", "t_nw"}.issubset(score_fmb.columns):
        score = score_fmb[score_fmb["is_score_term"].astype(str).str.lower().eq("true")].copy()
        if not score.empty:
            score["label"] = score["model"] + " / " + score["spec"].str.replace("_", " ", regex=False)
            fig = px.bar(
                score.sort_values("t_nw", ascending=True),
                x="t_nw",
                y="label",
                color="spec",
                orientation="h",
                title="OOS ML Score Fama-MacBeth t-Statistics",
                labels={"t_nw": "Newey-West t-stat on monthly score slope", "label": "", "spec": "Spec"},
                hover_data=["coef", "months", "avg_nobs", "avg_r2", "controls"],
            )
            path = out_dir / f"ml_score_fama_macbeth_{mode}.html"
            fig.write_html(path)
            outputs.append(str(path))
    fm = _read_csv(cfg.table_dir / f"fama_macbeth_{mode}.csv")
    if not fm.empty and {"term", "coef"}.issubset(fm.columns):
        fig = px.bar(
            fm[fm["term"].ne("const")].sort_values("coef"),
            x="coef",
            y="term",
            orientation="h",
            title="Fama-MacBeth Slopes",
            labels={"coef": "Average monthly slope", "term": "Regressor"},
            hover_data=["t_nw", "months"] if "t_nw" in fm.columns else None,
        )
        path = out_dir / f"fama_macbeth_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    lps = _read_csv(cfg.table_dir / f"local_projections_{mode}.csv")
    if not lps.empty and {"signal", "horizon_months", "coef"}.issubset(lps.columns):
        label_map = {
            "first_13d_flag": "First 13D",
            "g_to_d_switch_flag": "13G-to-13D switch",
            "managed_signal": "Managed BII-BOI",
        }
        lps = lps[lps["signal"].isin(label_map)].copy()
        if "months" in lps.columns:
            lps = lps[lps["months"].ge(24)].copy()
        if not lps.empty:
            lps["label"] = lps["signal"].map(label_map)
            fig = px.line(
                lps.sort_values(["label", "horizon_months"]),
                x="horizon_months",
                y="coef",
                color="label",
                markers=True,
                title="Monthly Local Projections of Future Returns",
                labels={"horizon_months": "Horizon in months", "coef": "Cross-sectional slope", "label": ""},
                hover_data=["t_nw", "months", "avg_nobs"] if {"t_nw", "months", "avg_nobs"}.issubset(lps.columns) else None,
            )
            path = out_dir / f"local_projections_{mode}.html"
            fig.write_html(path)
            outputs.append(str(path))
    double_sorts = _read_csv(cfg.table_dir / f"double_sorts_{mode}.csv")
    if not double_sorts.empty and {"conditioner", "state", "mean_long_short"}.issubset(double_sorts.columns):
        fig = px.bar(
            double_sorts.sort_values(["conditioner", "state"]),
            x="conditioner",
            y="mean_long_short",
            color="state",
            barmode="group",
            title="Managed-Signal Long-Short Spreads by Conditioning State",
            labels={"conditioner": "Conditioning variable", "mean_long_short": "Mean monthly spread", "state": "State"},
            hover_data=["t_nw", "months", "avg_n"] if {"t_nw", "months", "avg_n"}.issubset(double_sorts.columns) else None,
        )
        path = out_dir / f"double_sorts_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    family = _read_csv(cfg.table_dir / f"family_ablation_{mode}.csv")
    if not family.empty and {"family", "mean_spearman_ic"}.issubset(family.columns):
        fig = px.bar(
            family.sort_values("mean_spearman_ic", ascending=False),
            x="family",
            y="mean_spearman_ic",
            title="Feature-Family Rank IC",
            labels={"family": "Feature family", "mean_spearman_ic": "Mean Spearman IC"},
            hover_data=["t_nw", "months", "features"],
        )
        path = out_dir / f"family_ablation_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    hazard = _read_csv(cfg.table_dir / f"hazard_metrics_{mode}.csv")
    if not hazard.empty and {"target", "auc"}.issubset(hazard.columns):
        fig = px.bar(
            hazard[hazard["status"].eq("pass")],
            x="target",
            y="auc",
            title="Forward Filing-State Hazard Models",
            labels={"target": "Forward state", "auc": "AUC"},
            hover_data=["average_precision", "brier", "test_base_rate", "test_n"],
        )
        path = out_dir / f"hazard_models_{mode}.html"
        fig.write_html(path)
        outputs.append(str(path))
    if outputs:
        outputs.append(_write_index(out_dir, mode, outputs))
    man = manifest(
        name="dashboard",
        status="pass" if outputs else "blocked",
        rows=len(outputs),
        extra={"outputs": outputs, "mode": mode},
    )
    write_json(cfg.manifest_dir / f"dashboard_{mode}.json", man)
    return man
