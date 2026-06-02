from __future__ import annotations

import sys

import pandas as pd


def main() -> None:
    path = sys.argv[1]
    df = pd.read_parquet(path)
    print("rows", len(df), flush=True)
    print("columns", ",".join(map(str, df.columns)), flush=True)
    print(df.head(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
