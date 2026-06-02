from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from typing import Any

from lbi.config import ensure_tree, load_config
from lbi.dashboard import make_dashboard
from lbi.diagnostics import run_diagnostics
from lbi.econ import run_econ
from lbi.extract import extract_event_daily_windows
from lbi.features import build_features
from lbi.ml import run_ml
from lbi.plots import make_figures
from lbi.portfolio import run_backtest
from lbi.utils import setup_logging


StageFn = Callable[[Any, str], dict[str, Any]]


def _stage_payload(name: str, payload: dict[str, Any]) -> str:
    return json.dumps({"stage": name, "payload": payload}, default=str)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yml")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_tree(cfg)
    setup_logging(cfg.root / "logs" / f"final_rebuild_{args.mode}.log")

    stages: list[tuple[str, StageFn]] = [
        ("build-features", lambda c, m: build_features(c, mode=m, force=True)),
        ("extract-event-daily", lambda c, m: extract_event_daily_windows(c, mode=m, force=True)),
        ("run-econ", lambda c, m: run_econ(c, mode=m)),
        ("run-ml", lambda c, m: run_ml(c, mode=m, force=True)),
        ("backtest", lambda c, m: run_backtest(c, mode=m, force=True)),
        ("run-diagnostics", lambda c, m: run_diagnostics(c, mode=m)),
        ("make-figures", lambda c, m: make_figures(c, mode=m)),
        ("make-dashboard", lambda c, m: make_dashboard(c, mode=m)),
    ]

    for name, fn in stages:
        logging.info("Starting final rebuild stage: %s", name)
        print(f"START {name}", flush=True)
        payload = fn(cfg, args.mode)
        logging.info("Completed final rebuild stage: %s", name)
        print(_stage_payload(name, payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
