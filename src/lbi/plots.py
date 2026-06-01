from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_event_curve(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.table_dir / f"event_curve_{mode}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(df["rel_day"], df["car"], color="#1f4e79", linewidth=2.0)
    ax.axvline(0, color="#8a1c1c", linewidth=1.2, linestyle="--")
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_title("Event-Time Cumulative Return After 13G-to-13D Switches")
    ax.set_xlabel("Trading-day window proxy around filing date")
    ax.set_ylabel("Average cumulative return")
    out = cfg.figure_dir / f"event_curve_{mode}.png"
    _save(fig, out)
    return out


def plot_portfolio(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if df.empty:
        return None
    summary_path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
    chosen_variant = None
    if summary_path.exists() and "variant" in df.columns:
        summary = pd.read_csv(summary_path)
        candidates = summary[summary["cost_bps"].eq(25.0)]
        if not candidates.empty:
            chosen_variant = candidates.sort_values("sharpe", ascending=False)["variant"].iloc[0]
            df = df[df["variant"].eq(chosen_variant)].copy()
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for cost, sub in df.groupby("cost_bps"):
        sub = sub.sort_values("signal_month")
        cumulative = (1.0 + sub["long_short_net"].fillna(0)).cumprod() - 1.0
        ax.plot(pd.to_datetime(sub["signal_month"]), cumulative, linewidth=1.8, label=f"{int(cost)} bps")
    ax.set_title("Selected ML Blockholder Strategy: Cumulative Net Return")
    if chosen_variant:
        ax.text(
            0.01,
            0.96,
            chosen_variant,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#444444",
        )
    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative return")
    ax.legend(title="One-way cost", ncol=2, frameon=False)
    out = cfg.figure_dir / f"portfolio_cumulative_{mode}.png"
    _save(fig, out)
    return out


def plot_ml_metrics(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.table_dir / f"ml_metrics_{mode}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    order = df.sort_values("mean_spearman_ic", ascending=False)
    sns.barplot(data=order, x="model", y="mean_spearman_ic", color="#4472c4", ax=ax)
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_title("Out-of-Sample Monthly Rank IC by Model")
    ax.set_xlabel("")
    ax.set_ylabel("Mean Spearman IC")
    ax.tick_params(axis="x", rotation=20)
    out = cfg.figure_dir / f"ml_rank_ic_{mode}.png"
    _save(fig, out)
    return out


def plot_cost_frontier(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty or not {"variant", "cost_bps", "sharpe"}.issubset(df.columns):
        return None
    top_variants = df.sort_values("sharpe", ascending=False).groupby("cost_bps").head(1)["variant"].drop_duplicates()
    frontier = df[df["variant"].isin(top_variants)].sort_values(["variant", "cost_bps"])
    if frontier.empty:
        return None
    frontier["display_variant"] = (
        frontier["variant"]
        .str.replace("pred_", "", regex=False)
        .str.replace("elastic_net", "enet", regex=False)
        .str.replace("lightgbm", "lgbm", regex=False)
        .str.replace("ensemble", "ens", regex=False)
        .str.replace("_smooth3", " s3", regex=False)
        .str.replace("_", " ", regex=False)
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.lineplot(data=frontier, x="cost_bps", y="sharpe", hue="display_variant", marker="o", ax=ax)
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_title("Transaction-Cost Sharpe Frontier")
    ax.set_xlabel("One-way cost (bps)")
    ax.set_ylabel("Annualized Sharpe")
    ax.legend(title="", frameon=False, fontsize=7, loc="upper right")
    out = cfg.figure_dir / f"cost_frontier_{mode}.png"
    _save(fig, out)
    return out


def plot_family_ablation(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.table_dir / f"family_ablation_{mode}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None
    if df.empty or not {"family", "mean_spearman_ic"}.issubset(df.columns):
        return None
    order = df.sort_values("mean_spearman_ic", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.barplot(data=order, x="family", y="mean_spearman_ic", color="#70ad47", ax=ax)
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_title("Feature-Family Rank IC")
    ax.set_xlabel("")
    ax.set_ylabel("Mean Spearman IC")
    ax.tick_params(axis="x", rotation=20)
    out = cfg.figure_dir / f"family_ablation_{mode}.png"
    _save(fig, out)
    return out


def plot_signal_bins(cfg: ProjectConfig, mode: str) -> Path | None:
    path = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    target = cfg.raw["models"]["target"]
    if df.empty or target not in df:
        return None
    work = df.dropna(subset=["managed_signal", target]).copy()
    if work.empty:
        return None
    work["decile"] = work.groupby("signal_month")["managed_signal"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False, duplicates="drop") + 1
    )
    bins = work.groupby("decile", as_index=False)[target].mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.barplot(data=bins, x="decile", y=target, color="#70ad47", ax=ax)
    ax.axhline(0, color="#222222", linewidth=0.8)
    ax.set_title("Next-Month Excess Returns by Managed Signal Decile")
    ax.set_xlabel("Managed BII-minus-BOI decile")
    ax.set_ylabel("Average next-month excess return")
    out = cfg.figure_dir / f"signal_deciles_{mode}.png"
    _save(fig, out)
    return out


def make_figures(cfg: ProjectConfig, mode: str = "smoke") -> dict:
    ensure_tree(cfg)
    _style()
    outputs = []
    for fn in [
        plot_event_curve,
        plot_portfolio,
        plot_ml_metrics,
        plot_cost_frontier,
        plot_family_ablation,
        plot_signal_bins,
    ]:
        result = fn(cfg, mode)
        if result is not None:
            outputs.append(str(result))
    man = manifest(
        name="figures",
        status="pass" if outputs else "blocked",
        rows=len(outputs),
        extra={"outputs": outputs, "mode": mode},
    )
    write_json(cfg.manifest_dir / f"figures_{mode}.json", man)
    return man
