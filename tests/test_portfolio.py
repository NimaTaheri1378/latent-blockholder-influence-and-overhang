from __future__ import annotations

import pandas as pd

from lbi.portfolio import add_vol_target_variants, factor_alpha_summary, form_portfolios


def test_portfolio_weight_cap_and_alpha_summary():
    months = pd.date_range("2020-01-31", periods=36, freq="ME")
    rows = []
    for month_idx, month in enumerate(months):
        for permno in range(1, 121):
            signal = permno / 120.0
            rows.append(
                {
                    "permno": permno,
                    "signal_month": month,
                    "signal": signal,
                    "ret": 0.002 + 0.03 * signal - 0.01 * (month_idx % 3 == 0),
                    "me_musd": 100 + permno,
                    "prc_abs": 10.0,
                    "vol": 100000 + permno,
                }
            )
    df = pd.DataFrame(rows)
    returns = form_portfolios(
        df,
        signal="signal",
        ret_col="ret",
        cost_bps=25,
        long_q=0.9,
        short_q=0.1,
        weighting="signal",
        max_weight_single_name=0.1,
    )
    assert not returns.empty
    assert returns["max_name_weight"].max() <= 0.1 + 1e-12

    ff = pd.DataFrame(
        {
            "date": months,
            "mktrf": 0.01,
            "smb": 0.0,
            "hml": 0.0,
            "umd": 0.0,
            "rf": 0.0,
        }
    )
    alpha = factor_alpha_summary(returns.assign(variant="demo"), ff, ret_col="long_short_net")
    assert not alpha.empty
    assert {"alpha_ann", "alpha_t_nw", "mktrf_beta"}.issubset(alpha.columns)


def test_vol_target_variants_are_lagged_and_costed():
    months = pd.date_range("2020-01-31", periods=18, freq="ME")
    returns = pd.DataFrame(
        {
            "signal_month": months,
            "variant": "demo",
            "signal": "signal",
            "long_quantile": 0.9,
            "rebalance_every": 1,
            "universe_filter": "all",
            "weighting": "signal",
            "cost_bps": 50.0,
            "long_ret": 0.02,
            "short_ret": -0.01,
            "long_short_gross": [0.03, 0.02, -0.01, 0.04, 0.01, 0.03] * 3,
            "turnover": 0.5,
            "cost_ret": 0.005,
            "long_short_net": 0.025,
            "n_long": 20,
            "n_short": 20,
            "max_name_weight": 0.05,
            "long_effective_names": 20,
            "short_effective_names": 20,
            "exposure_multiplier": 1.0,
            "notional_turnover": 0.5,
        }
    )
    out = add_vol_target_variants(
        returns,
        [{"name": "vt16_lag6_cap100", "target_ann_vol": 0.16, "lookback_months": 6, "max_exposure": 1.0}],
    )
    managed = out[out["variant"].eq("demo_vt16_lag6_cap100")].sort_values("signal_month")
    assert len(managed) == len(returns)
    assert managed["exposure_multiplier"].iloc[:6].eq(1.0).all()
    assert managed["exposure_multiplier"].max() <= 1.0 + 1e-12
    assert (managed["cost_ret"] >= 0).all()
    assert managed["notional_turnover"].notna().all()
