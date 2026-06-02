from __future__ import annotations

import logging

from .config import ProjectConfig
from .dashboard import make_dashboard
from .diagnostics import run_diagnostics
from .econ import run_econ
from .external import enrich_edgar, fetch_fred
from .extract import extract_event_daily_windows, extract_wrds_core
from .features import build_features
from .ml import run_ml
from .plots import make_figures
from .portfolio import run_backtest
from .schema import run_schema_audit

LOGGER = logging.getLogger(__name__)


def run_pipeline(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> list[dict]:
    results = []
    stages = [
        ("audit-schema", lambda: run_schema_audit(cfg)),
        ("extract", lambda: extract_wrds_core(cfg, mode=mode, force=force)),
        ("enrich-edgar", lambda: enrich_edgar(cfg, mode=mode, force=force)),
        ("fetch-fred", lambda: fetch_fred(cfg, mode=mode, force=force)),
        ("build-features", lambda: build_features(cfg, mode=mode, force=force)),
        ("extract-event-daily", lambda: extract_event_daily_windows(cfg, mode=mode, force=force)),
        ("run-econ", lambda: run_econ(cfg, mode=mode)),
        ("run-ml", lambda: run_ml(cfg, mode=mode, force=force)),
        ("backtest", lambda: run_backtest(cfg, mode=mode, force=force)),
        ("run-diagnostics", lambda: run_diagnostics(cfg, mode=mode)),
        ("make-figures", lambda: make_figures(cfg, mode=mode)),
        ("make-dashboard", lambda: make_dashboard(cfg, mode=mode)),
    ]
    for name, stage in stages:
        LOGGER.info("Starting stage: %s", name)
        result = stage()
        if isinstance(result, list):
            results.extend(result)
        else:
            results.append(result)
        LOGGER.info("Finished stage: %s", name)
    return results
