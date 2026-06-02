from __future__ import annotations

import pandas as pd


def main() -> None:
    df = pd.read_csv("artifacts/tables/portfolio_summary_full.csv")
    cols = [
        "variant",
        "ann_return",
        "ann_vol",
        "sharpe",
        "sortino",
        "calmar",
        "alpha_ann",
        "alpha_t_nw",
        "nw_t",
        "max_drawdown",
        "hit_rate",
        "tail_ratio",
        "avg_turnover",
        "avg_max_name_weight",
        "avg_long_effective_names",
        "avg_short_effective_names",
    ]
    cols = [c for c in cols if c in df.columns]
    for cost in [0.0, 25.0, 50.0, 100.0]:
        print(f"\nCOST {cost:g} bps")
        top = df[df["cost_bps"].eq(cost)].sort_values("sharpe", ascending=False)[cols].head(8)
        print(top.to_string(index=False))


if __name__ == "__main__":
    main()
