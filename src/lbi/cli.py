from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import ensure_tree, load_config
from .dashboard import make_dashboard
from .diagnostics import run_diagnostics
from .econ import run_econ
from .external import enrich_edgar, fetch_fred
from .extract import extract_event_daily_windows, extract_wrds_core
from .features import build_features
from .ml import run_ml
from .pipeline import run_pipeline
from .plots import make_figures
from .portfolio import run_backtest
from .schema import run_schema_audit
from .secret_guard import scan
from .utils import setup_logging


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lbi")
    p.add_argument("stage")
    p.add_argument("--config", default="configs/project.yml")
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--force", action="store_true")
    return p


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    cfg = load_config(args.config)
    ensure_tree(cfg)
    setup_logging(cfg.root / "logs" / f"{args.stage}_{args.mode}.log")
    try:
        if args.stage == "audit-schema":
            _print(run_schema_audit(cfg))
        elif args.stage == "extract":
            _print(extract_wrds_core(cfg, mode=args.mode, force=args.force))
        elif args.stage == "enrich-edgar":
            _print(enrich_edgar(cfg, mode=args.mode, force=args.force))
        elif args.stage == "fetch-fred":
            _print(fetch_fred(cfg, mode=args.mode, force=args.force))
        elif args.stage == "build-features":
            _print(build_features(cfg, mode=args.mode, force=args.force))
        elif args.stage == "extract-event-daily":
            _print(extract_event_daily_windows(cfg, mode=args.mode, force=args.force))
        elif args.stage == "run-econ":
            _print(run_econ(cfg, mode=args.mode))
        elif args.stage == "run-ml":
            _print(run_ml(cfg, mode=args.mode, force=args.force))
        elif args.stage == "backtest":
            _print(run_backtest(cfg, mode=args.mode, force=args.force))
        elif args.stage == "run-diagnostics":
            _print(run_diagnostics(cfg, mode=args.mode))
        elif args.stage == "make-figures":
            _print(make_figures(cfg, mode=args.mode))
        elif args.stage == "make-dashboard":
            _print(make_dashboard(cfg, mode=args.mode))
        elif args.stage == "pipeline":
            _print(run_pipeline(cfg, mode=args.mode, force=args.force))
        elif args.stage == "scan-secrets":
            findings = scan(cfg.root)
            if findings:
                for path, line, text in findings:
                    logging.error("Potential secret: %s:%s %s", path, line, text)
                return 2
            _print({"status": "pass", "findings": 0})
        else:
            raise SystemExit(f"Unknown stage: {args.stage}")
    except Exception:
        logging.exception("Stage failed: %s", args.stage)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
