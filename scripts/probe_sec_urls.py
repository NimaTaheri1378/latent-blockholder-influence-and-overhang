from __future__ import annotations

import time

import pandas as pd
import requests

from lbi.config import load_config
from lbi.external import _edgar_headers, filing_url


def main() -> None:
    cfg = load_config("configs/project.yml")
    filings = pd.read_parquet(cfg.raw_dir / "blockholders_full.parquet")
    filings["edgar_index_cik"] = filings.get("edgar_index_cik", filings.get("issuer_cik"))
    work = filings[filings["form_type"].astype(str).str.contains("13D", case=False, na=False)].copy()
    work = work.drop_duplicates(["accession_no", "edgar_index_cik"]).head(10)
    session = requests.Session()
    headers = _edgar_headers()
    for _, row in work.iterrows():
        url = filing_url(row)
        start = time.time()
        try:
            response = session.get(url, headers=headers, timeout=(5, 15))
            print(row["filed_date"], row["accession_no"], response.status_code, round(time.time() - start, 2), url)
        except Exception as exc:
            print(row["filed_date"], row["accession_no"], type(exc).__name__, round(time.time() - start, 2), url)


if __name__ == "__main__":
    main()
