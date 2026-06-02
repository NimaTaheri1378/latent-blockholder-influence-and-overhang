from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json

LOGGER = logging.getLogger(__name__)


def _nw_tstat(series: pd.Series, lags: int = 6) -> tuple[float, float, float]:
    y = series.dropna().astype(float)
    if len(y) < 12:
        return float(y.mean()) if len(y) else np.nan, np.nan, np.nan
    x = np.ones((len(y), 1))
    model = sm.OLS(y.to_numpy(), x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(model.params[0]), float(model.bse[0]), float(model.tvalues[0])


def fama_macbeth(panel: pd.DataFrame, y_col: str, x_cols: list[str], min_obs: int = 30) -> pd.DataFrame:
    rows = []
    for month, sub in panel.dropna(subset=[y_col, *x_cols]).groupby("signal_month"):
        if len(sub) < max(min_obs, len(x_cols) + 5):
            continue
        y = sub[y_col].astype(float)
        x = sm.add_constant(sub[x_cols].astype(float), has_constant="add")
        try:
            res = sm.OLS(y, x).fit()
        except Exception:
            continue
        row = {"signal_month": month, "nobs": int(res.nobs)}
        for name, value in res.params.items():
            row[name] = value
        rows.append(row)
    slopes = pd.DataFrame(rows)
    if slopes.empty:
        return pd.DataFrame()
    out = []
    for col in ["const", *x_cols]:
        if col not in slopes:
            continue
        mean, se, t = _nw_tstat(slopes[col])
        out.append({"term": col, "coef": mean, "se_nw": se, "t_nw": t, "months": len(slopes)})
    return pd.DataFrame(out)


def decile_spreads(panel: pd.DataFrame, signal: str, ret_col: str) -> pd.DataFrame:
    work = panel.dropna(subset=[signal, ret_col, "signal_month"]).copy()
    rows = []
    for month, sub in work.groupby("signal_month"):
        if sub[signal].nunique() < 10 or len(sub) < 50:
            continue
        sub = sub.copy()
        sub["bucket"] = pd.qcut(sub[signal].rank(method="first"), 10, labels=False) + 1
        ret = sub.groupby("bucket")[ret_col].mean()
        rows.append(
            {
                "signal_month": month,
                "long": ret.get(10, np.nan),
                "short": ret.get(1, np.nan),
                "long_short": ret.get(10, np.nan) - ret.get(1, np.nan),
                "n": len(sub),
            }
        )
    spreads = pd.DataFrame(rows)
    if spreads.empty:
        return spreads
    mean, se, t = _nw_tstat(spreads["long_short"])
    spreads.attrs["summary"] = {"mean": mean, "se_nw": se, "t_nw": t, "months": len(spreads)}
    return spreads


def _forward_cumulative_return(panel: pd.DataFrame, horizon: int, ret_col: str = "ret") -> pd.Series:
    returns = pd.to_numeric(panel[ret_col], errors="coerce")
    future = pd.concat([returns.groupby(panel["permno"]).shift(-step) for step in range(1, horizon + 1)], axis=1)
    cumulative = (1.0 + future).prod(axis=1) - 1.0
    cumulative[future.notna().sum(axis=1) < horizon] = np.nan
    return cumulative


def local_projections(
    panel: pd.DataFrame,
    signals: list[str],
    controls: list[str],
    horizons: tuple[int, ...] = (1, 3, 6, 12),
) -> pd.DataFrame:
    if panel.empty or "ret" not in panel.columns:
        return pd.DataFrame()
    work = panel.sort_values(["permno", "signal_month"]).copy()
    if "me_musd" in work.columns:
        work["log_me_musd"] = np.log1p(pd.to_numeric(work["me_musd"], errors="coerce").clip(lower=0))
    rows = []
    for horizon in horizons:
        y_col = f"ret_cum_fwd_{horizon}m"
        work[y_col] = _forward_cumulative_return(work, horizon)
        for signal in [s for s in signals if s in work.columns and work[s].nunique(dropna=True) > 1]:
            available_controls = [
                c for c in controls if c in work.columns and c != signal and work[c].nunique(dropna=True) > 1
            ]
            slope_rows = []
            for month, sub in work.dropna(subset=[y_col, signal, *available_controls]).groupby("signal_month"):
                if len(sub) < max(100, len(available_controls) + 10) or sub[signal].nunique() < 2:
                    continue
                x = sm.add_constant(sub[[signal, *available_controls]].astype(float), has_constant="add")
                y = sub[y_col].astype(float)
                try:
                    res = sm.OLS(y, x).fit()
                except Exception:
                    continue
                slope_rows.append({"signal_month": month, "coef": res.params.get(signal, np.nan), "nobs": int(res.nobs)})
            slopes = pd.DataFrame(slope_rows)
            if slopes.empty:
                continue
            coef, se, t = _nw_tstat(slopes["coef"])
            rows.append(
                {
                    "signal": signal,
                    "horizon_months": horizon,
                    "coef": coef,
                    "se_nw": se,
                    "t_nw": t,
                    "months": len(slopes),
                    "avg_nobs": float(slopes["nobs"].mean()),
                    "controls": ",".join(available_controls),
                }
            )
    return pd.DataFrame(rows)


def double_sort_spreads(
    panel: pd.DataFrame,
    signal: str,
    ret_col: str,
    conditioners: tuple[str, ...] = ("me_musd", "turnover", "illiq_proxy"),
) -> pd.DataFrame:
    if panel.empty or signal not in panel.columns or ret_col not in panel.columns:
        return pd.DataFrame()
    work = panel.dropna(subset=["signal_month", signal, ret_col]).copy()
    rows = []
    for conditioner in [c for c in conditioners if c in work.columns]:
        for month, sub in work.dropna(subset=[conditioner]).groupby("signal_month"):
            if len(sub) < 100 or sub[conditioner].nunique() < 5:
                continue
            rank = sub[conditioner].rank(pct=True)
            for state, mask in [("low", rank.le(0.5)), ("high", rank.gt(0.5))]:
                part = sub[mask].copy()
                if len(part) < 50 or part[signal].nunique() < 10:
                    continue
                part["bucket"] = pd.qcut(part[signal].rank(method="first"), 10, labels=False, duplicates="drop") + 1
                ret = part.groupby("bucket")[ret_col].mean()
                rows.append(
                    {
                        "signal_month": month,
                        "conditioner": conditioner,
                        "state": state,
                        "long": ret.get(10, np.nan),
                        "short": ret.get(1, np.nan),
                        "long_short": ret.get(10, np.nan) - ret.get(1, np.nan),
                        "n": len(part),
                    }
                )
    spreads = pd.DataFrame(rows)
    if spreads.empty:
        return spreads
    out = []
    for (conditioner, state), sub in spreads.groupby(["conditioner", "state"]):
        mean, se, t = _nw_tstat(sub["long_short"])
        out.append(
            {
                "conditioner": conditioner,
                "state": state,
                "mean_long_short": mean,
                "se_nw": se,
                "t_nw": t,
                "months": len(sub),
                "avg_n": float(sub["n"].mean()),
            }
        )
    return pd.DataFrame(out).sort_values(["conditioner", "state"])


def event_study(events: pd.DataFrame, daily: pd.DataFrame, signal_col: str = "g_to_d_switch_flag") -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    if {"accession_no", "event_date", "rel_day"}.issubset(daily.columns):
        stacked = daily.copy()
        ret_col = "abret_mkt" if "abret_mkt" in stacked.columns and stacked["abret_mkt"].notna().any() else "ret"
        stacked["ar"] = pd.to_numeric(stacked[ret_col], errors="coerce")
        if "event_type" not in stacked.columns:
            stacked["event_type"] = "tracked_event"
        by_type = stacked.groupby(["event_type", "rel_day"], as_index=False).agg(ar=("ar", "mean"), n=("ar", "count"))
        pooled = stacked.groupby("rel_day", as_index=False).agg(ar=("ar", "mean"), n=("ar", "count"))
        pooled["event_type"] = "all_tracked"
        curve = pd.concat([pooled, by_type], ignore_index=True, sort=False)
        curve = curve.sort_values(["event_type", "rel_day"])
        curve["car"] = curve.groupby("event_type")["ar"].transform(lambda s: s.fillna(0).cumsum())
        curve["return_measure"] = ret_col
        return curve
    if events.empty or signal_col not in events:
        return pd.DataFrame()
    ev = events[(events[signal_col] > 0) & events["permno"].notna()].copy()
    if ev.empty:
        return pd.DataFrame()
    ev["event_date"] = pd.to_datetime(ev["signal_date"]).dt.normalize()
    d = daily[["permno", "date", "ret"]].copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["ret"] = pd.to_numeric(d["ret"], errors="coerce")
    rows = []
    for _, row in ev.head(5000).iterrows():
        sub = d[d["permno"].eq(row["permno"])].copy()
        if sub.empty:
            continue
        sub["rel_day"] = (sub["date"] - row["event_date"]).dt.days
        win = sub[sub["rel_day"].between(-20, 60)]
        if win.empty:
            continue
        win = win.assign(accession_no=row.get("accession_no"), event_date=row["event_date"])
        rows.append(win[["accession_no", "event_date", "permno", "rel_day", "ret"]])
    if not rows:
        return pd.DataFrame()
    stacked = pd.concat(rows, ignore_index=True)
    stacked["ar"] = stacked["ret"]
    curve = stacked.groupby("rel_day", as_index=False).agg(ar=("ar", "mean"), n=("ar", "count"))
    curve["event_type"] = "g_to_d_switch"
    curve["car"] = curve["ar"].fillna(0).cumsum()
    return curve


def factor_alpha(returns: pd.DataFrame, ff: pd.DataFrame, ret_col: str = "long_short") -> pd.DataFrame:
    if returns.empty or ff.empty:
        return pd.DataFrame()
    r = returns.copy()
    r["signal_month"] = pd.to_datetime(r["signal_month"]).dt.to_period("M").dt.to_timestamp("M")
    f = ff.copy()
    f["signal_month"] = pd.to_datetime(f["date"]).dt.to_period("M").dt.to_timestamp("M")
    merged = r.merge(f, on="signal_month", how="inner")
    for col in ["mktrf", "smb", "hml", "umd", "rf"]:
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
            if merged[col].abs().median(skipna=True) > 1:
                merged[col] = merged[col] / 100.0
    factor_cols = [c for c in ["mktrf", "smb", "hml", "umd"] if c in merged]
    if len(merged.dropna(subset=[ret_col, *factor_cols])) < 24:
        return pd.DataFrame()
    y = merged[ret_col].astype(float)
    x = sm.add_constant(merged[factor_cols].astype(float), has_constant="add")
    model = sm.OLS(y, x, missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": 6})
    rows = []
    for term in model.params.index:
        rows.append({"term": term, "coef": model.params[term], "se_nw": model.bse[term], "t_nw": model.tvalues[term]})
    return pd.DataFrame(rows)


def run_econ(cfg: ProjectConfig, mode: str = "smoke") -> dict[str, Any]:
    ensure_tree(cfg)
    panel_path = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    if not panel_path.exists():
        raise FileNotFoundError("Missing features; run build-features first.")
    panel = pd.read_parquet(panel_path)
    target = cfg.raw["models"]["target"]
    raw_controls = ["bii", "boi", "managed_signal", "me_musd", "turnover", "illiq_proxy"]
    raw_controls.extend([c for c in ["analyst_count", "forecast_dispersion"] if c in panel.columns])
    controls = [
        c
        for c in raw_controls
        if c in panel.columns and panel[c].notna().sum() > 0 and panel[c].nunique(dropna=True) > 1
    ]
    fm = fama_macbeth(panel, target, controls, min_obs=20 if mode == "smoke" else 100)
    spreads = decile_spreads(panel, "managed_signal", target)
    lp_controls = [c for c in ["log_me_musd", "turnover", "illiq_proxy", "bii", "boi"] if c in panel.columns or c == "log_me_musd"]
    lps = local_projections(panel, ["first_13d_flag", "g_to_d_switch_flag", "managed_signal"], lp_controls)
    double_sorts = double_sort_spreads(panel, "managed_signal", target)
    ff_path = cfg.raw_dir / f"ff_monthly_{mode}.parquet"
    ff = pd.read_parquet(ff_path) if ff_path.exists() else pd.DataFrame()
    alpha = factor_alpha(spreads, ff) if not spreads.empty else pd.DataFrame()
    events_path = cfg.processed_dir / f"events_linked_{mode}.parquet"
    daily_path = cfg.raw_dir / f"crsp_daily_event_windows_{mode}.parquet"
    if not daily_path.exists():
        daily_path = cfg.raw_dir / f"crsp_daily_{mode}.parquet"
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    daily = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    curve = event_study(events, daily)
    out_dir = cfg.table_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, df in {
        "fama_macbeth": fm,
        "decile_spreads": spreads,
        "factor_alpha": alpha,
        "event_curve": curve,
        "local_projections": lps,
        "double_sorts": double_sorts,
    }.items():
        path = out_dir / f"{name}_{mode}.csv"
        df.to_csv(path, index=False)
        outputs[name] = str(path)
    man = manifest(
        name="econ",
        status="pass",
        rows=len(panel),
        cols=panel.shape[1],
        extra={
            "outputs": outputs,
            "fm_terms": fm.to_dict(orient="records") if not fm.empty else [],
            "decile_summary": spreads.attrs.get("summary", {}) if not spreads.empty else {},
            "local_projection_terms": lps.to_dict(orient="records") if not lps.empty else [],
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"econ_{mode}.json", man)
    return man
