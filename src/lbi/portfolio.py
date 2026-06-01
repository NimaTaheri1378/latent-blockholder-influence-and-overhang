from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json, write_parquet


def _nw(series: pd.Series, lags: int = 6) -> tuple[float, float, float]:
    import statsmodels.api as sm

    y = series.dropna().astype(float)
    if len(y) < 12:
        return float(y.mean()) if len(y) else np.nan, np.nan, np.nan
    model = sm.OLS(y, np.ones((len(y), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(model.params[0]), float(model.bse[0]), float(model.tvalues[0])


def _signal_column(preds: pd.DataFrame) -> str:
    if "pred_ensemble" in preds.columns:
        return "pred_ensemble"
    if "managed_signal" in preds.columns:
        return "managed_signal"
    raise RuntimeError("No usable portfolio signal found.")


def form_portfolios(
    df: pd.DataFrame,
    *,
    signal: str,
    ret_col: str,
    cost_bps: float,
    long_q: float,
    short_q: float,
) -> pd.DataFrame:
    work = df.dropna(subset=["signal_month", signal, ret_col]).copy()
    rows = []
    prev_long: set[int] = set()
    prev_short: set[int] = set()
    for month, sub in work.groupby("signal_month"):
        if len(sub) < 50 or sub[signal].nunique() < 10:
            continue
        low = sub[signal].quantile(short_q)
        high = sub[signal].quantile(long_q)
        long = sub[sub[signal] >= high]
        short = sub[sub[signal] <= low]
        if long.empty or short.empty:
            continue
        long_set = set(long["permno"].astype(int))
        short_set = set(short["permno"].astype(int))
        turnover = 0.5 * (
            len(long_set.symmetric_difference(prev_long)) / max(len(long_set), 1)
            + len(short_set.symmetric_difference(prev_short)) / max(len(short_set), 1)
        )
        gross = long[ret_col].mean() - short[ret_col].mean()
        cost = turnover * (cost_bps / 10000.0) * 2.0
        rows.append(
            {
                "signal_month": month,
                "long_ret": long[ret_col].mean(),
                "short_ret": short[ret_col].mean(),
                "long_short_gross": gross,
                "turnover": turnover,
                "cost_bps": cost_bps,
                "cost_ret": cost,
                "long_short_net": gross - cost,
                "n_long": len(long),
                "n_short": len(short),
            }
        )
        prev_long = long_set
        prev_short = short_set
    return pd.DataFrame(rows)


def performance_summary(returns: pd.DataFrame, ret_col: str = "long_short_net") -> pd.DataFrame:
    rows = []
    for cost, sub in returns.groupby("cost_bps"):
        r = sub[ret_col].dropna().astype(float)
        if r.empty:
            continue
        mean_m = r.mean()
        vol_m = r.std(ddof=1)
        ann_ret = mean_m * 12.0
        ann_vol = vol_m * np.sqrt(12.0)
        sharpe = ann_ret / ann_vol if ann_vol and ann_vol > 0 else np.nan
        cum = (1.0 + r).cumprod()
        drawdown = cum / cum.cummax() - 1.0
        alpha, se, t = _nw(r)
        rows.append(
            {
                "cost_bps": cost,
                "months": len(r),
                "ann_return": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "max_drawdown": drawdown.min(),
                "hit_rate": (r > 0).mean(),
                "mean_monthly": mean_m,
                "nw_t": t,
                "avg_turnover": sub["turnover"].mean(),
            }
        )
    return pd.DataFrame(rows)


def run_backtest(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict:
    ensure_tree(cfg)
    pred_path = cfg.processed_dir / f"predictions_monthly_{mode}.parquet"
    panel_path = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    if pred_path.exists():
        data = pd.read_parquet(pred_path)
    else:
        panel = pd.read_parquet(panel_path)
        data = panel[["permno", "signal_month", cfg.raw["models"]["target"], "managed_signal", "ret_fwd_1m"]].copy()
    signal = _signal_column(data)
    ret_col = cfg.raw["models"]["target"]
    if ret_col not in data and "ret_excess_fwd_1m" in data:
        ret_col = "ret_excess_fwd_1m"
    frames = []
    for cost in cfg.raw["portfolio"]["one_way_cost_bps"]:
        frames.append(
            form_portfolios(
                data,
                signal=signal,
                ret_col=ret_col,
                cost_bps=float(cost),
                long_q=float(cfg.raw["portfolio"]["long_quantile"]),
                short_q=float(cfg.raw["portfolio"]["short_quantile"]),
            )
        )
    returns = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    summary = performance_summary(returns) if not returns.empty else pd.DataFrame()
    returns_path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    summary_path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
    write_parquet(returns, returns_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    man = manifest(
        name="backtest",
        status="pass" if not returns.empty else "blocked",
        output_path=returns_path,
        rows=len(returns),
        cols=returns.shape[1] if not returns.empty else 0,
        extra={
            "signal": signal,
            "ret_col": ret_col,
            "summary_path": str(summary_path),
            "summary": summary.to_dict(orient="records") if not summary.empty else [],
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"backtest_{mode}.json", man)
    return man

