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
    return float(model.params.iloc[0]), float(model.bse.iloc[0]), float(model.tvalues.iloc[0])


def _signal_column(preds: pd.DataFrame) -> str:
    if "pred_ensemble" in preds.columns:
        return "pred_ensemble"
    if "managed_signal" in preds.columns:
        return "managed_signal"
    raise RuntimeError("No usable portfolio signal found.")


def _month_filter(sub: pd.DataFrame, universe_filter: str) -> pd.DataFrame:
    if universe_filter == "all":
        return sub
    mask = pd.Series(True, index=sub.index)
    if "me_musd" in sub.columns and sub["me_musd"].notna().sum() >= 25:
        me = pd.to_numeric(sub["me_musd"], errors="coerce")
        mask &= me.ge(me.quantile(0.2))
    if "turnover" in sub.columns and sub["turnover"].notna().sum() >= 25:
        turnover = pd.to_numeric(sub["turnover"], errors="coerce")
        mask &= turnover.ge(turnover.quantile(0.2))
    if "illiq_proxy" in sub.columns and sub["illiq_proxy"].notna().sum() >= 25:
        illiq = pd.to_numeric(sub["illiq_proxy"], errors="coerce")
        mask &= illiq.le(illiq.quantile(0.8))
    return sub[mask].copy()


def _cap_weights(raw: pd.Series, max_weight: float | None) -> pd.Series:
    raw = pd.to_numeric(raw, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0)
    if raw.sum() <= 0:
        raw = pd.Series(1.0, index=raw.index)
    weights = raw / raw.sum()
    if not max_weight or max_weight <= 0 or weights.empty:
        return weights
    cap = max(float(max_weight), 1.0 / len(weights))
    fixed = pd.Series(False, index=weights.index)
    base = raw.copy()
    for _ in range(len(weights) + 1):
        over = weights.gt(cap) & ~fixed
        if not over.any():
            break
        fixed |= over
        remaining = ~fixed
        weights.loc[fixed] = cap
        remainder = 1.0 - float(weights.loc[fixed].sum())
        if not remaining.any() or remainder <= 0:
            break
        rem_base = base.loc[remaining]
        if rem_base.sum() <= 0:
            weights.loc[remaining] = remainder / int(remaining.sum())
        else:
            weights.loc[remaining] = remainder * rem_base / rem_base.sum()
    return weights / weights.sum()


def _leg_weights(
    leg: pd.DataFrame,
    signal: str,
    weighting: str,
    side: str,
    max_weight: float | None = None,
) -> pd.Series:
    if leg.empty:
        return pd.Series(dtype=float)
    if weighting == "value" and "me_musd" in leg.columns and leg["me_musd"].notna().any():
        raw = pd.to_numeric(leg["me_musd"], errors="coerce").clip(lower=0)
        cap = raw.quantile(0.95)
        raw = raw.clip(upper=cap).fillna(0)
    elif weighting == "signal":
        ranks = leg[signal].rank(pct=True, method="first")
        raw = ranks if side == "long" else 1.0 - ranks
        raw = raw - raw.min() + 0.05
    else:
        raw = pd.Series(1.0, index=leg.index)
    return _cap_weights(raw, max_weight)


def _held_weights(leg: pd.DataFrame, previous: dict[int, float]) -> pd.Series:
    if leg.empty:
        return pd.Series(dtype=float)
    raw = leg["permno"].astype(int).map(previous).fillna(0.0).astype(float)
    if raw.sum() <= 0:
        raw = pd.Series(1.0, index=leg.index)
    return raw / raw.sum()


def _weighted_return(leg: pd.DataFrame, ret_col: str, weights: pd.Series) -> float:
    aligned = pd.to_numeric(leg[ret_col], errors="coerce")
    valid = aligned.notna() & weights.notna()
    if not valid.any():
        return np.nan
    w = weights[valid]
    w = w / w.sum()
    return float((aligned[valid] * w).sum())


def _weighted_col(leg: pd.DataFrame, col: str, weights: pd.Series) -> float:
    if col not in leg.columns or leg.empty:
        return np.nan
    values = pd.to_numeric(leg[col], errors="coerce")
    valid = values.notna() & weights.notna()
    if not valid.any():
        return np.nan
    w = weights[valid]
    w = w / w.sum()
    return float((values[valid] * w).sum())


def _effective_names(weights: pd.Series) -> float:
    w = pd.to_numeric(weights, errors="coerce").dropna()
    denom = float((w**2).sum())
    return float(1.0 / denom) if denom > 0 else np.nan


def _weight_map(leg: pd.DataFrame, weights: pd.Series) -> dict[int, float]:
    return dict(zip(leg["permno"].astype(int), weights.astype(float)))


def _weight_turnover(current: dict[int, float], previous: dict[int, float]) -> float:
    names = set(current) | set(previous)
    return float(sum(abs(current.get(name, 0.0) - previous.get(name, 0.0)) for name in names))


def form_portfolios(
    df: pd.DataFrame,
    *,
    signal: str,
    ret_col: str,
    cost_bps: float,
    long_q: float,
    short_q: float,
    rebalance_every: int = 1,
    universe_filter: str = "all",
    weighting: str = "equal",
    max_weight_single_name: float | None = None,
) -> pd.DataFrame:
    work = df.dropna(subset=["signal_month", signal, ret_col]).copy()
    if {"prc_abs", "vol"}.issubset(work.columns):
        work["monthly_dollar_volume_musd"] = (
            pd.to_numeric(work["prc_abs"], errors="coerce").abs()
            * pd.to_numeric(work["vol"], errors="coerce")
            / 1_000_000.0
        )
    rows = []
    prev_long_weights: dict[int, float] = {}
    prev_short_weights: dict[int, float] = {}
    for idx, (month, sub) in enumerate(work.groupby("signal_month")):
        sub = _month_filter(sub, universe_filter)
        if len(sub) < 50 or sub[signal].nunique() < 10:
            continue
        should_rebalance = idx % rebalance_every == 0 or not prev_long_weights or not prev_short_weights
        if should_rebalance:
            low = sub[signal].quantile(short_q)
            high = sub[signal].quantile(long_q)
            long = sub[sub[signal] >= high]
            short = sub[sub[signal] <= low]
            long_weights = _leg_weights(long, signal, weighting, "long", max_weight_single_name)
            short_weights = _leg_weights(short, signal, weighting, "short", max_weight_single_name)
        else:
            long = sub[sub["permno"].astype(int).isin(prev_long_weights)]
            short = sub[sub["permno"].astype(int).isin(prev_short_weights)]
            long_weights = _held_weights(long, prev_long_weights)
            short_weights = _held_weights(short, prev_short_weights)
        if long.empty or short.empty:
            continue
        long_weight_map = _weight_map(long, long_weights)
        short_weight_map = _weight_map(short, short_weights)
        if should_rebalance:
            turnover = 0.5 * (
                _weight_turnover(long_weight_map, prev_long_weights)
                + _weight_turnover(short_weight_map, prev_short_weights)
            )
        else:
            turnover = 0.0
        long_ret = _weighted_return(long, ret_col, long_weights)
        short_ret = _weighted_return(short, ret_col, short_weights)
        gross = long_ret - short_ret
        cost = turnover * (cost_bps / 10000.0) * 2.0
        rows.append(
            {
                "signal_month": month,
                "long_ret": long_ret,
                "short_ret": short_ret,
                "long_short_gross": gross,
                "turnover": turnover,
                "cost_bps": cost_bps,
                "cost_ret": cost,
                "long_short_net": gross - cost,
                "exposure_multiplier": 1.0,
                "notional_turnover": turnover,
                "n_long": len(long),
                "n_short": len(short),
                "rebalance_every": rebalance_every,
                "signal": signal,
                "long_quantile": long_q,
                "universe_filter": universe_filter,
                "weighting": weighting,
                "max_weight_single_name": max_weight_single_name,
                "max_name_weight": max(
                    float(long_weights.max()) if len(long_weights) else np.nan,
                    float(short_weights.max()) if len(short_weights) else np.nan,
                ),
                "long_effective_names": _effective_names(long_weights),
                "short_effective_names": _effective_names(short_weights),
                "long_signal_weighted": _weighted_col(long, signal, long_weights),
                "short_signal_weighted": _weighted_col(short, signal, short_weights),
                "long_me_musd_weighted": _weighted_col(long, "me_musd", long_weights),
                "short_me_musd_weighted": _weighted_col(short, "me_musd", short_weights),
                "long_monthly_dollar_volume_musd": _weighted_col(long, "monthly_dollar_volume_musd", long_weights),
                "short_monthly_dollar_volume_musd": _weighted_col(short, "monthly_dollar_volume_musd", short_weights),
            }
        )
        if should_rebalance:
            prev_long_weights = long_weight_map
            prev_short_weights = short_weight_map
    return pd.DataFrame(rows)


def _vol_target_one_group(
    sub: pd.DataFrame,
    *,
    name: str,
    target_ann_vol: float,
    lookback_months: int,
    max_exposure: float,
) -> pd.DataFrame:
    out = sub.sort_values("signal_month").copy()
    min_obs = min(lookback_months, 6)
    realized = (
        pd.to_numeric(out["long_short_gross"], errors="coerce")
        .rolling(int(lookback_months), min_periods=min_obs)
        .std(ddof=1)
        .shift(1)
        * np.sqrt(12.0)
    )
    exposure = (float(target_ann_vol) / realized).replace([np.inf, -np.inf], np.nan)
    exposure = exposure.clip(lower=0.0, upper=float(max_exposure)).fillna(1.0)
    previous_exposure = exposure.shift(1).fillna(1.0)
    base_turnover = pd.to_numeric(out.get("turnover", 0.0), errors="coerce").fillna(0.0)
    notional_turnover = exposure * base_turnover + (exposure - previous_exposure).abs()
    cost_bps = pd.to_numeric(out["cost_bps"], errors="coerce").fillna(0.0)

    out["long_ret"] = exposure * pd.to_numeric(out["long_ret"], errors="coerce")
    out["short_ret"] = exposure * pd.to_numeric(out["short_ret"], errors="coerce")
    out["long_short_gross"] = exposure * pd.to_numeric(out["long_short_gross"], errors="coerce")
    out["cost_ret"] = notional_turnover * (cost_bps / 10000.0) * 2.0
    out["long_short_net"] = out["long_short_gross"] - out["cost_ret"]
    out["exposure_multiplier"] = exposure
    out["notional_turnover"] = notional_turnover
    out["vol_target_ann"] = float(target_ann_vol)
    out["vol_lookback_months"] = int(lookback_months)
    out["max_exposure_multiplier"] = float(max_exposure)
    out["variant"] = out["variant"].astype(str) + f"_{name}"
    return out


def add_vol_target_variants(returns: pd.DataFrame, variants: list[dict] | None) -> pd.DataFrame:
    if returns.empty or not variants:
        return returns
    group_cols = [
        c
        for c in ["variant", "signal", "long_quantile", "rebalance_every", "universe_filter", "weighting", "cost_bps"]
        if c in returns.columns
    ]
    frames = [returns]
    for spec in variants:
        name = str(spec.get("name") or "vt")
        target_ann_vol = float(spec.get("target_ann_vol", 0.16))
        lookback_months = int(spec.get("lookback_months", 6))
        max_exposure = float(spec.get("max_exposure", 1.0))
        for _, sub in returns.groupby(group_cols):
            if len(sub) < max(lookback_months + 1, 12):
                continue
            frames.append(
                _vol_target_one_group(
                    sub,
                    name=name,
                    target_ann_vol=target_ann_vol,
                    lookback_months=lookback_months,
                    max_exposure=max_exposure,
                )
            )
    return pd.concat(frames, ignore_index=True, sort=False)


def _prepare_ff_factors(ff: pd.DataFrame) -> pd.DataFrame:
    if ff.empty:
        return pd.DataFrame()
    out = ff.copy()
    date_col = "date" if "date" in out.columns else "signal_month"
    out["signal_month"] = pd.to_datetime(out[date_col], errors="coerce").dt.to_period("M").dt.to_timestamp("M")
    for col in ["mktrf", "smb", "hml", "umd", "rf"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            if out[col].abs().median() > 1:
                out[col] = out[col] / 100.0
    return out.dropna(subset=["signal_month"])


def factor_alpha_summary(returns: pd.DataFrame, ff: pd.DataFrame, ret_col: str = "long_short_net") -> pd.DataFrame:
    ff = _prepare_ff_factors(ff)
    factors = [c for c in ["mktrf", "smb", "hml", "umd"] if c in ff.columns]
    if returns.empty or ff.empty or not factors:
        return pd.DataFrame()
    import statsmodels.api as sm

    work = returns.copy()
    work["signal_month"] = pd.to_datetime(work["signal_month"], errors="coerce").dt.to_period("M").dt.to_timestamp("M")
    group_cols = [
        c
        for c in ["variant", "signal", "long_quantile", "rebalance_every", "universe_filter", "weighting", "cost_bps"]
        if c in work.columns
    ]
    merged = work.merge(ff[["signal_month", *factors]], on="signal_month", how="left")
    rows = []
    for keys, sub in merged.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_payload = dict(zip(group_cols, keys))
        data = sub[[ret_col, *factors]].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
        if len(data) < max(24, len(factors) + 12):
            continue
        x = sm.add_constant(data[factors], has_constant="add")
        try:
            fit = sm.OLS(data[ret_col], x).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
        except Exception:
            continue
        rows.append(
            {
                **key_payload,
                "alpha_monthly": float(fit.params.get("const", np.nan)),
                "alpha_ann": float(fit.params.get("const", np.nan) * 12.0),
                "alpha_t_nw": float(fit.tvalues.get("const", np.nan)),
                "factor_r2": float(fit.rsquared),
                "alpha_months": int(len(data)),
                **{f"{factor}_beta": float(fit.params.get(factor, np.nan)) for factor in factors},
            }
        )
    return pd.DataFrame(rows)


def performance_summary(returns: pd.DataFrame, ret_col: str = "long_short_net") -> pd.DataFrame:
    rows = []
    group_cols = [
        c
        for c in ["variant", "signal", "long_quantile", "rebalance_every", "universe_filter", "weighting", "cost_bps"]
        if c in returns.columns
    ]
    for keys, sub in returns.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_payload = dict(zip(group_cols, keys))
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
        max_drawdown = drawdown.min()
        downside = r[r < 0].std(ddof=1) * np.sqrt(12.0)
        tail_loss = abs(r.quantile(0.05))
        alpha, se, t = _nw(r)
        rows.append(
            {
                **key_payload,
                "months": len(r),
                "ann_return": ann_ret,
                "ann_vol": ann_vol,
                "sharpe": sharpe,
                "sortino": ann_ret / downside if downside and downside > 0 else np.nan,
                "calmar": ann_ret / abs(max_drawdown) if max_drawdown and max_drawdown < 0 else np.nan,
                "skew": r.skew(),
                "tail_ratio": r.quantile(0.95) / tail_loss if tail_loss and tail_loss > 0 else np.nan,
                "max_drawdown": max_drawdown,
                "hit_rate": (r > 0).mean(),
                "mean_monthly": mean_m,
                "nw_t": t,
                "avg_turnover": sub["turnover"].mean(),
                "avg_notional_turnover": sub["notional_turnover"].mean() if "notional_turnover" in sub else np.nan,
                "avg_exposure_multiplier": sub["exposure_multiplier"].mean()
                if "exposure_multiplier" in sub
                else np.nan,
                "vol_target_ann": sub["vol_target_ann"].dropna().iloc[0]
                if "vol_target_ann" in sub and sub["vol_target_ann"].notna().any()
                else np.nan,
                "vol_lookback_months": sub["vol_lookback_months"].dropna().iloc[0]
                if "vol_lookback_months" in sub and sub["vol_lookback_months"].notna().any()
                else np.nan,
                "max_exposure_multiplier": sub["max_exposure_multiplier"].dropna().iloc[0]
                if "max_exposure_multiplier" in sub and sub["max_exposure_multiplier"].notna().any()
                else np.nan,
                "avg_n_long": sub["n_long"].mean(),
                "avg_n_short": sub["n_short"].mean(),
                "avg_max_name_weight": sub["max_name_weight"].mean() if "max_name_weight" in sub else np.nan,
                "avg_long_effective_names": sub["long_effective_names"].mean()
                if "long_effective_names" in sub
                else np.nan,
                "avg_short_effective_names": sub["short_effective_names"].mean()
                if "short_effective_names" in sub
                else np.nan,
                "avg_long_monthly_dollar_volume_musd": sub["long_monthly_dollar_volume_musd"].mean()
                if "long_monthly_dollar_volume_musd" in sub
                else np.nan,
                "avg_short_monthly_dollar_volume_musd": sub["short_monthly_dollar_volume_musd"].mean()
                if "short_monthly_dollar_volume_musd" in sub
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_backtest(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict:
    ensure_tree(cfg)
    pred_path = cfg.processed_dir / f"predictions_monthly_{mode}.parquet"
    panel_path = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    if pred_path.exists():
        data = pd.read_parquet(pred_path)
        if data.empty:
            panel = pd.read_parquet(panel_path)
            data = panel[
                ["permno", "signal_month", cfg.raw["models"]["target"], "managed_signal", "ret_fwd_1m"]
            ].copy()
    else:
        panel = pd.read_parquet(panel_path)
        data = panel[["permno", "signal_month", cfg.raw["models"]["target"], "managed_signal", "ret_fwd_1m"]].copy()
    ret_col = cfg.raw["models"]["target"]
    if ret_col not in data and "ret_excess_fwd_1m" in data:
        ret_col = "ret_excess_fwd_1m"
    for col in [c for c in data.columns if c.startswith("pred_")] + ["managed_signal"]:
        if col in data.columns:
            data[f"{col}_smooth3"] = data.sort_values("signal_month").groupby("permno")[col].transform(
                lambda s: s.rolling(3, min_periods=1).mean()
            )
    frames = []
    signal_candidates = [
        c
        for c in [
            "pred_ensemble",
            "pred_ensemble_smooth3",
            "pred_lightgbm",
            "pred_lightgbm_smooth3",
            "pred_elastic_net",
            "pred_elastic_net_smooth3",
            "managed_signal",
            "managed_signal_smooth3",
        ]
        if c in data.columns
    ]
    if not signal_candidates:
        signal_candidates = [_signal_column(data)]
    max_weight_single_name = float(cfg.raw["portfolio"].get("max_weight_single_name", 0.02))
    for cost in cfg.raw["portfolio"]["one_way_cost_bps"]:
        for signal in signal_candidates:
            for long_q in [0.8, 0.9]:
                for rebalance_every in [1, 3]:
                    for universe_filter in ["all", "tradable"]:
                        for weighting in ["equal", "value", "signal"]:
                            result = form_portfolios(
                                data,
                                signal=signal,
                                ret_col=ret_col,
                                cost_bps=float(cost),
                                long_q=float(long_q),
                                short_q=float(1.0 - long_q),
                                rebalance_every=rebalance_every,
                                universe_filter=universe_filter,
                                weighting=weighting,
                                max_weight_single_name=max_weight_single_name,
                            )
                            if not result.empty:
                                suffix = f"q{int(long_q * 100)}_r{rebalance_every}"
                                if universe_filter != "all":
                                    suffix += f"_{universe_filter}"
                                if weighting != "equal":
                                    suffix += f"_{weighting}"
                                result["variant"] = f"{signal}_{suffix}"
                                frames.append(result)
    returns = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    returns = add_vol_target_variants(returns, cfg.raw["portfolio"].get("vol_target_variants"))
    summary = performance_summary(returns) if not returns.empty else pd.DataFrame()
    alpha = pd.DataFrame()
    ff_path = cfg.raw_dir / f"ff_monthly_{mode}.parquet"
    if ff_path.exists() and not returns.empty:
        alpha = factor_alpha_summary(returns, pd.read_parquet(ff_path))
        if not alpha.empty and not summary.empty:
            merge_cols = [
                c
                for c in ["variant", "signal", "long_quantile", "rebalance_every", "universe_filter", "weighting", "cost_bps"]
                if c in summary.columns and c in alpha.columns
            ]
            summary = summary.merge(alpha, on=merge_cols, how="left")
    returns_path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    summary_path = cfg.table_dir / f"portfolio_summary_{mode}.csv"
    alpha_path = cfg.table_dir / f"portfolio_factor_alpha_{mode}.csv"
    write_parquet(returns, returns_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    alpha.to_csv(alpha_path, index=False)
    best_by_cost = []
    if not summary.empty:
        for _, sub in summary.groupby("cost_bps"):
            best_by_cost.append(sub.sort_values("sharpe", ascending=False).head(3).to_dict(orient="records"))
    man = manifest(
        name="backtest",
        status="pass" if not returns.empty else "blocked",
        output_path=returns_path,
        rows=len(returns),
        cols=returns.shape[1] if not returns.empty else 0,
        extra={
            "signal_candidates": signal_candidates,
            "ret_col": ret_col,
            "summary_path": str(summary_path),
            "alpha_path": str(alpha_path),
            "best_by_cost": best_by_cost,
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"backtest_{mode}.json", man)
    return man
