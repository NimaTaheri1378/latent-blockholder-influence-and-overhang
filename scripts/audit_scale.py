from __future__ import annotations

import pandas as pd


def main() -> None:
    filings = pd.read_parquet("data/raw/blockholders_full.parquet")
    form = filings["form_type"].astype(str)
    print(form.value_counts().to_string())
    print("rows", len(filings), "unique_accessions", filings["accession_no"].nunique())
    mask_13d = form.str.contains("13D", case=False, na=False)
    print("13d_rows", int(mask_13d.sum()), "13d_unique", filings.loc[mask_13d, "accession_no"].nunique())


if __name__ == "__main__":
    main()

