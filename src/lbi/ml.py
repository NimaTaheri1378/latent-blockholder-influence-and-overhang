from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json, write_parquet

LOGGER = logging.getLogger(__name__)


BASE_FEATURES = [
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


def _try_lightgbm(random_seed: int):
    try:
        from lightgbm import LGBMRegressor
    except Exception:
        return None
    return LGBMRegressor(
        objective="regression",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_seed,
        n_jobs=8,
        verbosity=-1,
    )


def _models(random_seed: int) -> dict[str, Any]:
    models: dict[str, Any] = {
        "elastic_net": Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=5, random_state=random_seed)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=250,
                        max_depth=8,
                        min_samples_leaf=25,
                        random_state=random_seed,
                        n_jobs=8,
                    ),
                ),
            ]
        ),
    }
    lgbm = _try_lightgbm(random_seed)
    if lgbm is not None:
        models["lightgbm"] = Pipeline(steps=[("impute", SimpleImputer(strategy="median")), ("model", lgbm)])
    return models


def _walk_forward_predictions(panel: pd.DataFrame, target: str, features: list[str], cfg: ProjectConfig) -> pd.DataFrame:
    seed = int(cfg.raw["models"]["random_seed"])
    models = _models(seed)
    work = panel.dropna(subset=["signal_month", target]).copy()
    work["year"] = pd.to_datetime(work["signal_month"]).dt.year
    first_oos = int(cfg.raw["models"]["test_start_year"])
    last_oos = int(cfg.raw["models"]["forward_oos_end_year"])
    pred_frames = []
    for year in range(first_oos, last_oos + 1):
        train = work[work["year"] < year].dropna(subset=[target])
        test = work[work["year"] == year].dropna(subset=[target])
        if len(train) < 1000 or len(test) == 0:
            continue
        x_train = train[features]
        y_train = train[target].astype(float)
        x_test = test[features]
        metadata_cols = [
            "permno",
            "signal_month",
            target,
            "ret_fwd_1m",
            "me_musd",
            "turnover",
            "illiq_proxy",
            "prc_abs",
            "vol",
        ]
        year_pred = test[[c for c in metadata_cols if c in test.columns]].copy()
        year_pred["model_vintage_year"] = year
        for name, model in models.items():
            LOGGER.info("Fitting %s for target year %s: train=%s test=%s", name, year, len(train), len(test))
            model.fit(x_train, y_train)
            year_pred[f"pred_{name}"] = model.predict(x_test)
        pred_frames.append(year_pred)
    if not pred_frames:
        return pd.DataFrame()
    preds = pd.concat(pred_frames, ignore_index=True)
    model_cols = [c for c in preds.columns if c.startswith("pred_")]
    preds["pred_ensemble"] = preds[model_cols].mean(axis=1)
    preds["pred_rank_month"] = preds.groupby("signal_month")["pred_ensemble"].rank(pct=True)
    return preds


def _metrics(preds: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    if preds.empty:
        return pd.DataFrame()
    for col in [c for c in preds.columns if c.startswith("pred_") and c != "pred_rank_month"]:
        sub = preds.dropna(subset=[target, col])
        if len(sub) < 20:
            continue
        by_month = []
        for month, m in sub.groupby("signal_month"):
            if m[col].nunique() < 3:
                continue
            by_month.append(
                {
                    "signal_month": month,
                    "spearman_ic": m[[target, col]].corr(method="spearman").iloc[0, 1],
                    "pearson_ic": m[[target, col]].corr().iloc[0, 1],
                }
            )
        ic = pd.DataFrame(by_month)
        rows.append(
            {
                "model": col.replace("pred_", ""),
                "n": len(sub),
                "oos_r2": r2_score(sub[target], sub[col]),
                "mean_spearman_ic": ic["spearman_ic"].mean() if not ic.empty else np.nan,
                "mean_pearson_ic": ic["pearson_ic"].mean() if not ic.empty else np.nan,
                "months": len(ic),
            }
        )
    return pd.DataFrame(rows)


def _sequence_placeholder(events: pd.DataFrame, cfg: ProjectConfig, mode: str) -> dict[str, Any]:
    """Run a tiny GPU availability check and record sequence-model readiness.

    The actual return-prediction ensemble is tabular for interpretability. This check verifies
    that the GPU path is alive for the optional holder-issuer sequence model and text embeddings.
    """
    payload: dict[str, Any] = {"enabled": bool(cfg.raw["models"].get("sequence_model_enabled", False))}
    if not payload["enabled"]:
        return payload
    try:
        import torch

        payload["torch_version"] = torch.__version__
        payload["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            device = torch.device("cuda")
            x = torch.randn(1024, 64, device=device)
            y = torch.relu(x @ x.T)
            payload["gpu_device"] = torch.cuda.get_device_name(0)
            payload["gpu_smoke_mean"] = float(y.mean().detach().cpu())
        payload["event_rows"] = int(len(events))
    except Exception as exc:
        payload["blocked"] = str(exc)
    return payload


def run_ml(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    out = cfg.processed_dir / f"predictions_monthly_{mode}.parquet"
    metrics_path = cfg.table_dir / f"ml_metrics_{mode}.csv"
    if out.exists() and metrics_path.exists() and not force:
        preds = pd.read_parquet(out)
        metrics = pd.read_csv(metrics_path)
        man = manifest(
            name="ml",
            status="pass_cached",
            output_path=out,
            rows=len(preds),
            cols=preds.shape[1],
            extra={"metrics": metrics.to_dict(orient="records"), "mode": mode},
        )
        write_json(cfg.manifest_dir / f"ml_{mode}.json", man)
        return man
    panel = pd.read_parquet(cfg.processed_dir / f"features_monthly_{mode}.parquet")
    target = cfg.raw["models"]["target"]
    features = [c for c in BASE_FEATURES if c in panel.columns]
    preds = _walk_forward_predictions(panel, target, features, cfg)
    metrics = _metrics(preds, target)
    events_path = cfg.processed_dir / f"events_linked_{mode}.parquet"
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    sequence_status = _sequence_placeholder(events, cfg, mode)
    write_parquet(preds, out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    man = manifest(
        name="ml",
        status="pass" if not preds.empty else "blocked",
        output_path=out,
        rows=len(preds),
        cols=preds.shape[1] if not preds.empty else 0,
        extra={
            "features": features,
            "metrics_path": str(metrics_path),
            "metrics": metrics.to_dict(orient="records") if not metrics.empty else [],
            "sequence_status": sequence_status,
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"ml_{mode}.json", man)
    return man
