from __future__ import annotations

import pandas as pd

from lbi.portfolio import factor_alpha_summary, form_portfolios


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
