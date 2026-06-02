from __future__ import annotations

import time

import pandas as pd


def main() -> None:
    path = "data/raw/blockholders_full.parquet"
    cols = ["accession_no", "form_type", "filed_date", "issuer_cik", "edgar_index_filename"]
    start = time.time()
    df = pd.read_parquet(path, columns=cols)
    print("read", len(df), round(time.time() - start, 2), flush=True)
    start = time.time()
    df["edgar_index_cik"] = df["issuer_cik"]
    work = df[df["form_type"].astype(str).str.contains("13D", case=False, na=False)].copy()
    print("filter", len(work), round(time.time() - start, 2), flush=True)
    print("unique_accession", work["accession_no"].nunique(), flush=True)
    print("unique_filename", work["edgar_index_filename"].nunique(), flush=True)
    print("duplicate_accession_rows", int(work.duplicated("accession_no").sum()), flush=True)
    start = time.time()
    work["_fetch_key"] = work["accession_no"].astype(str)
    work = work.drop_duplicates("_fetch_key")
    print("dedup", len(work), round(time.time() - start, 2), flush=True)
    print(work.head(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
