from __future__ import annotations

import pandas as pd


def main() -> None:
    path = "data/interim/edgar_enriched_full.parquet"
    cols = [
        "accession_no",
        "form_type",
        "edgar_status",
        "item4_text_edgar",
        "subject_cik_parsed",
        "filed_by_cik_parsed",
        "issuer_cik",
        "holder_cik",
    ]
    df = pd.read_parquet(path, columns=cols)
    text_len = df["item4_text_edgar"].fillna("").astype(str).str.len()
    print("rows", len(df), "unique_accessions", df["accession_no"].nunique())
    print("status", df["edgar_status"].astype(str).value_counts(dropna=False).head(10).to_dict())
    print("13d_rows", df["form_type"].astype(str).str.contains("13D", case=False, na=False).sum())
    print("item4_nonempty_rows", text_len.gt(0).sum())
    print("subject_parsed_rows", df["subject_cik_parsed"].notna().sum())
    print("filed_by_parsed_rows", df["filed_by_cik_parsed"].notna().sum())
    sample = df.loc[text_len.gt(0), ["accession_no", "form_type", "issuer_cik", "holder_cik"]].head(5)
    print(sample.to_string(index=False))


if __name__ == "__main__":
    main()
