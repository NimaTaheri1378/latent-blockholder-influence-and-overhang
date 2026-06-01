from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ProjectConfig, ensure_tree
from .econ import _nw_tstat
from .utils import manifest, write_json


DIAGNOSTIC_FEATURES = [
    "bii",
    "boi",
    "managed_signal",
    "filings_count",
    "first_13d_flag",
    "g_to_d_switch_flag",
    "reduction_flag",
    "negative_amendment_count",
    "near_threshold_exit_flag",
    "activism_text_score",
    "voting_power_score",
    "accumulation_velocity",
    "filer_success_score",
    "pct_of_class_mean",
    "pct_of_class_max",
    "me_musd",
    "turnover",
    "illiq_proxy",
    "analyst_count",
    "forecast_dispersion",
]


FEATURE_FAMILIES = {
    "influence": [
        "first_13d_flag",
        "g_to_d_switch_flag",
        "activism_text_score",
        "voting_power_score",
        "accumulation_velocity",
    ],
    "overhang": [
        "boi",
        "reduction_flag",
        "negative_amendment_count",
        "near_threshold_exit_flag",
    ],
    "holder_quality": ["filer_success_score", "pct_of_class_mean", "pct_of_class_max"],
    "market_frictions": ["me_musd", "turnover", "illiq_proxy"],
    "attention": ["analyst_count", "forecast_dispersion"],
    "combined": ["bii", "boi", "managed_signal"],
}


def _safe_auc(y: pd.Series, p: np.ndarray) -> float:
    if y.nunique(dropna=True) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def _safe_ap(y: pd.Series, p: np.ndarray) -> float:
    if y.nunique(dropna=True) < 2:
        return np.nan
    return float(average_precision_score(y, p))


def _hazard_targets(panel: pd.DataFrame) -> pd.DataFrame:
    work = panel.sort_values(["permno", "signal_month"]).copy()
    activation_now = (
        work.get("first_13d_flag", 0).fillna(0).gt(0)
        | work.get("g_to_d_switch_flag", 0).fillna(0).gt(0)
    )
    overhang_now = (
        work.get("reduction_flag", 0).fillna(0).gt(0)
        | work.get("near_threshold_exit_flag", 0).fillna(0).gt(0)
        | work.get("negative_amendment_count", 0).fillna(0).gt(0)
    )
    if "boi" in work.columns:
        boi_rank = work.groupby("signal_month")["boi"].rank(pct=True)
        overhang_now = overhang_now | boi_rank.ge(0.9).fillna(False)
    work["activation_fwd_1m"] = activation_now.groupby(work["permno"]).shift(-1).fillna(False).astype(int)
    work["overhang_pressure_fwd_1m"] = overhang_now.groupby(work["permno"]).shift(-1).fillna(False).astype(int)
    return work


def _run_hazard(panel: pd.DataFrame, cfg: ProjectConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [c for c in DIAGNOSTIC_FEATURES if c in panel.columns and panel[c].nunique(dropna=True) > 1]
    work = _hazard_targets(panel)
    work["year"] = pd.to_datetime(work["signal_month"]).dt.year
    test_start = int(cfg.raw["models"]["test_start_year"])
    rows = []
    coef_rows = []
    for target in ["activation_fwd_1m", "overhang_pressure_fwd_1m"]:
        cols = ["signal_month", "year", target, *features]
        data = work[cols].dropna(subset=["signal_month", target]).copy()
        train = data[data["year"] < test_start]
        test = data[data["year"] >= test_start]
        if len(train) < 1000 or len(test) < 100 or train[target].nunique() < 2 or test[target].nunique() < 2:
            rows.append(
                {
                    "target": target,
                    "status": "blocked",
                    "reason": "Insufficient positive and negative classes in train/test split.",
                    "train_n": len(train),
                    "test_n": len(test),
                }
            )
            continue
        model = Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=500,
                        solver="lbfgs",
                        random_state=int(cfg.raw["models"]["random_seed"]),
                    ),
                ),
            ]
        )
        model.fit(train[features], train[target].astype(int))
        prob = model.predict_proba(test[features])[:, 1]
        y = test[target].astype(int)
        base_rate = float(y.mean())
        rows.append(
            {
                "target": target,
                "status": "pass",
                "train_n": len(train),
                "test_n": len(test),
                "test_base_rate": base_rate,
                "auc": _safe_auc(y, prob),
                "average_precision": _safe_ap(y, prob),
                "brier": float(brier_score_loss(y, prob)),
                "mean_predicted_probability": float(np.mean(prob)),
            }
        )
        lr = model.named_steps["model"]
        for feature, coef in sorted(zip(features, lr.coef_[0]), key=lambda x: abs(x[1]), reverse=True):
            coef_rows.append({"target": target, "feature": feature, "coef_standardized": float(coef)})
    return pd.DataFrame(rows), pd.DataFrame(coef_rows)


def _feature_ic(panel: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    target = cfg.raw["models"]["target"]
    rows = []
    for feature in [c for c in DIAGNOSTIC_FEATURES if c in panel.columns]:
        vals = []
        for month, sub in panel[["signal_month", target, feature]].dropna().groupby("signal_month"):
            if len(sub) < 50 or sub[feature].nunique() < 3:
                continue
            vals.append({"signal_month": month, "ic": sub[[target, feature]].corr(method="spearman").iloc[0, 1]})
        ic = pd.DataFrame(vals)
        if ic.empty:
            continue
        mean, se, t = _nw_tstat(ic["ic"])
        rows.append(
            {
                "feature": feature,
                "mean_spearman_ic": mean,
                "se_nw": se,
                "t_nw": t,
                "months": len(ic),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_spearman_ic", ascending=False)


def _family_ablation(panel: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    target = cfg.raw["models"]["target"]
    rows = []
    for family, features in FEATURE_FAMILIES.items():
        cols = [c for c in features if c in panel.columns and panel[c].nunique(dropna=True) > 1]
        if not cols:
            continue
        work = panel[["signal_month", target, *cols]].copy()
        for col in cols:
            work[f"{col}_rank"] = work.groupby("signal_month")[col].rank(pct=True)
        rank_cols = [f"{col}_rank" for col in cols]
        work["family_score"] = work[rank_cols].mean(axis=1)
        vals = []
        for month, sub in work.dropna(subset=[target, "family_score"]).groupby("signal_month"):
            if len(sub) < 50 or sub["family_score"].nunique() < 3:
                continue
            vals.append({"signal_month": month, "ic": sub[[target, "family_score"]].corr(method="spearman").iloc[0, 1]})
        ic = pd.DataFrame(vals)
        if ic.empty:
            continue
        mean, se, t = _nw_tstat(ic["ic"])
        rows.append(
            {
                "family": family,
                "features": ",".join(cols),
                "mean_spearman_ic": mean,
                "se_nw": se,
                "t_nw": t,
                "months": len(ic),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_spearman_ic", ascending=False)


def _strategy_subperiods(cfg: ProjectConfig, mode: str) -> pd.DataFrame:
    returns_path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    summary_path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
    if not returns_path.exists() or not summary_path.exists():
        return pd.DataFrame()
    returns = pd.read_parquet(returns_path)
    summary = pd.read_csv(summary_path)
    candidates = summary[summary["cost_bps"].eq(25.0)]
    if candidates.empty:
        return pd.DataFrame()
    variant = candidates.sort_values("sharpe", ascending=False)["variant"].iloc[0]
    work = returns[(returns["variant"].eq(variant)) & (returns["cost_bps"].eq(25.0))].copy()
    if work.empty:
        return pd.DataFrame()
    work["year"] = pd.to_datetime(work["signal_month"]).dt.year
    periods = {
        "test_2019_2020": (2019, 2020),
        "test_2021_2022": (2021, 2022),
        "forward_2023_2024": (2023, 2024),
    }
    rows = []
    for label, (start, end) in periods.items():
        r = work[work["year"].between(start, end)]["long_short_net"].dropna().astype(float)
        if r.empty:
            continue
        ann_ret = float(r.mean() * 12)
        ann_vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else np.nan
        rows.append(
            {
                "variant": variant,
                "cost_bps": 25.0,
                "period": label,
                "start_year": start,
                "end_year": end,
                "months": len(r),
                "ann_return": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": ann_ret / ann_vol if ann_vol and ann_vol > 0 else np.nan,
                "hit_rate": float((r > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def run_diagnostics(cfg: ProjectConfig, mode: str = "smoke") -> dict[str, Any]:
    ensure_tree(cfg)
    panel_path = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    if not panel_path.exists():
        raise FileNotFoundError("Missing features; run build-features first.")
    panel = pd.read_parquet(panel_path)
    out_dir = cfg.table_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    hazard_metrics, hazard_coefficients = _run_hazard(panel, cfg)
    outputs = {
        "hazard_metrics": out_dir / f"hazard_metrics_{mode}.csv",
        "hazard_coefficients": out_dir / f"hazard_coefficients_{mode}.csv",
        "feature_ic": out_dir / f"feature_ic_{mode}.csv",
        "family_ablation": out_dir / f"family_ablation_{mode}.csv",
        "strategy_subperiods": out_dir / f"strategy_subperiods_{mode}.csv",
    }
    tables = {
        "hazard_metrics": hazard_metrics,
        "hazard_coefficients": hazard_coefficients,
        "feature_ic": _feature_ic(panel, cfg),
        "family_ablation": _family_ablation(panel, cfg),
        "strategy_subperiods": _strategy_subperiods(cfg, mode),
    }
    for name, df in tables.items():
        df.to_csv(outputs[name], index=False)
    man = manifest(
        name="diagnostics",
        status="pass",
        rows=len(panel),
        cols=panel.shape[1],
        extra={
            "outputs": {name: str(path) for name, path in outputs.items()},
            "hazard_metrics": hazard_metrics.to_dict(orient="records"),
            "top_feature_ic": tables["feature_ic"].head(10).to_dict(orient="records"),
            "family_ablation": tables["family_ablation"].to_dict(orient="records"),
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"diagnostics_{mode}.json", man)
    return man
