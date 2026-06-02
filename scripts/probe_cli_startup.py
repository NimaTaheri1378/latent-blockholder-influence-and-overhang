from __future__ import annotations

import time


def stamp(label: str, start: float) -> None:
    print(label, round(time.time() - start, 2), flush=True)


def main() -> None:
    start = time.time()
    import lbi.cli  # noqa: F401

    stamp("import_cli", start)
    start = time.time()
    from lbi.config import ensure_tree, load_config

    cfg = load_config("configs/project.yml")
    ensure_tree(cfg)
    stamp("config", start)
    start = time.time()
    from lbi.external import enrich_edgar  # noqa: F401

    stamp("import_external", start)


if __name__ == "__main__":
    main()
