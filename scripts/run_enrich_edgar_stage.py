from __future__ import annotations

import argparse
import json
import logging

from lbi.config import ensure_tree, load_config
from lbi.external import enrich_edgar
from lbi.utils import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yml")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_tree(cfg)
    setup_logging(cfg.root / "logs" / f"enrich-edgar_{args.mode}.log")
    try:
        payload = enrich_edgar(cfg, mode=args.mode, force=args.force)
    except Exception:
        logging.exception("EDGAR enrichment failed")
        return 1
    print(json.dumps(payload, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
