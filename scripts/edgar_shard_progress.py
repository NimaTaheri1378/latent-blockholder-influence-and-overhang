from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    base = Path("data/interim/edgar_enrichment_shards/full")
    files = sorted(base.glob("*.parquet"))
    total = 0
    print("files", len(files), flush=True)
    for path in files:
        try:
            df = pd.read_parquet(path, columns=["accession_no", "edgar_status"])
            rows = len(df)
        except Exception as exc:
            print(path.name, type(exc).__name__, exc, flush=True)
            continue
        total += rows
        status = df["edgar_status"].astype(str).value_counts().head(5).to_dict()
        print(path.name, rows, status, flush=True)
    print("rows_total", total, flush=True)


if __name__ == "__main__":
    main()
