from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json


def make_dashboard(cfg: ProjectConfig, mode: str = "smoke") -> dict:
    ensure_tree(cfg)
    out_dir = cfg.dashboard_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    port_path = cfg.processed_dir / f"portfolio_returns_{mode}.parquet"
    if port_path.exists():
        port = pd.read_parquet(port_path)
        if not port.empty:
            port = port.sort_values("signal_month")
            port["cum_net"] = port.groupby("cost_bps")["long_short_net"].transform(lambda s: (1 + s.fillna(0)).cumprod() - 1)
            fig = px.line(
                port,
                x="signal_month",
                y="cum_net",
                color="cost_bps",
                title="Managed Signal Cumulative Net Returns",
                labels={"cum_net": "Cumulative return", "signal_month": "Month", "cost_bps": "Cost bps"},
            )
            path = out_dir / f"portfolio_{mode}.html"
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
    man = manifest(
        name="dashboard",
        status="pass" if outputs else "blocked",
        rows=len(outputs),
        extra={"outputs": outputs, "mode": mode},
    )
    write_json(cfg.manifest_dir / f"dashboard_{mode}.json", man)
    return man

