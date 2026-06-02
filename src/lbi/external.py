from __future__ import annotations

import logging
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import ProjectConfig, ensure_tree
from .utils import manifest, safe_int_cik, summarize_frame, write_json, write_parquet

LOGGER = logging.getLogger(__name__)

ITEM4_RE = re.compile(
    r"item\s+4\.?\s+purpose\s+of\s+transaction(?P<body>.*?)(item\s+5\.?|item\s+6\.?|signature)",
    re.IGNORECASE | re.DOTALL,
)
CUSIP_RE = re.compile(r"CUSIP(?:\s+No\.?)?\s*[:#]?\s*([A-Z0-9]{6,9})", re.IGNORECASE)
ACCEPT_RE = re.compile(r"<ACCEPTANCE-DATETIME>(\d{14})", re.IGNORECASE)
PCT_RE = re.compile(
    r"(?:percent|percentage)\s+of\s+class.*?([0-9]+(?:\.[0-9]+)?)\s*%",
    re.IGNORECASE | re.DOTALL,
)
SHARES_RE = re.compile(
    r"aggregate\s+amount\s+beneficially\s+owned.*?([0-9][0-9,]{2,})",
    re.IGNORECASE | re.DOTALL,
)
REPORTING_RE = re.compile(
    r"name\s+of\s+reporting\s+person(?:s)?\s*:?\s*(.*?)\s+(?:2\.|check\s+the\s+appropriate|i\.r\.s\.)",
    re.IGNORECASE | re.DOTALL,
)
SUBJECT_SECTION_RE = re.compile(r"SUBJECT COMPANY:(?P<body>.*?)(?:FILED BY:|BUSINESS ADDRESS:|MAIL ADDRESS:|$)", re.DOTALL)
FILED_BY_SECTION_RE = re.compile(r"FILED BY:(?P<body>.*?)(?:SUBJECT COMPANY:|BUSINESS ADDRESS:|MAIL ADDRESS:|$)", re.DOTALL)
HEADER_CIK_RE = re.compile(r"CENTRAL INDEX KEY:\s*([0-9]+)", re.IGNORECASE)
HEADER_NAME_RE = re.compile(r"COMPANY CONFORMED NAME:\s*(.+)", re.IGNORECASE)

ACTIVISM_TERMS = [
    "board",
    "director",
    "nomination",
    "strategic",
    "review",
    "sale",
    "merger",
    "proxy",
    "governance",
    "capital allocation",
    "undervalued",
    "maximize value",
    "business combination",
]

FILING_FORMS = {"SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A"}


def _edgar_headers() -> dict[str, str]:
    ua = os.environ.get("SEC_EDGAR_USER_AGENT")
    if not ua:
        raise RuntimeError("SEC_EDGAR_USER_AGENT must be set in the environment.")
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}


def _quarters_between(start: str, end: str) -> list[tuple[int, int]]:
    start_dt = pd.to_datetime(start).date()
    end_dt = pd.to_datetime(end).date()
    out = []
    for year in range(start_dt.year, end_dt.year + 1):
        for quarter in range(1, 5):
            q_start = date(year, (quarter - 1) * 3 + 1, 1)
            q_end = (pd.Timestamp(q_start) + pd.offsets.QuarterEnd()).date()
            if q_end >= start_dt and q_start <= end_dt:
                out.append((year, quarter))
    return out


def _parse_master_idx(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.startswith("-----"):
            start = i + 1
            break
    rows = []
    for line in lines[start:]:
        parts = line.split("|")
        if len(parts) != 5:
            continue
        cik, company, form, filed_date, filename = parts
        form = form.strip()
        if form not in FILING_FORMS:
            continue
        accession_no = Path(filename).name.replace(".txt", "")
        rows.append(
            {
                "accession_no": accession_no,
                "form_type": form,
                "filed_date": filed_date,
                "accepted_datetime": pd.NaT,
                "issuer_cik": cik.strip(),
                "issuer_name": company.strip(),
                "issuer_ticker": None,
                "issuer_cusip": None,
                "holder_name": None,
                "holder_cik": None,
                "shares_beneficially_owned": None,
                "pct_of_class": None,
                "sole_vote": None,
                "shared_vote": None,
                "sole_dispositive": None,
                "shared_dispositive": None,
                "item4_text": None,
                "edgar_index_filename": filename.strip(),
            }
        )
    return pd.DataFrame(rows)


def fetch_edgar_index(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    out = cfg.raw_dir / f"blockholders_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="edgar_13dg_index",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["filed_date"], ["accession_no"]),
        )
        write_json(cfg.manifest_dir / f"blockholders_{mode}.json", man)
        return man
    headers = _edgar_headers()
    if mode == "smoke":
        start, end = "2021-01-01", "2021-03-31"
    else:
        start, end = cfg.raw["wrds"]["full_start"], cfg.raw["wrds"]["full_end"]
    session = requests.Session()
    frames = []
    fetched = []
    shard_dir = cfg.raw_dir / "edgar_index_shards" / mode
    shard_dir.mkdir(parents=True, exist_ok=True)
    for year, quarter in _quarters_between(start, end):
        shard_path = shard_dir / f"edgar_13dg_{year}_q{quarter}.parquet"
        if shard_path.exists() and not force:
            frame = pd.read_parquet(shard_path)
            frames.append(frame)
            fetched.append({"year": year, "quarter": quarter, "status": "cached", "rows": int(len(frame))})
            continue
        url = f"https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{quarter}/master.idx"
        last_status: int | str = "not_attempted"
        frame = pd.DataFrame()
        for attempt in range(1, 4):
            try:
                response = session.get(url, headers=headers, timeout=90)
                last_status = response.status_code
                if response.status_code == 200:
                    frame = _parse_master_idx(response.text)
                    break
                if response.status_code in {403, 429}:
                    time.sleep(max(2.0, attempt * 2.0))
                else:
                    break
            except requests.RequestException as exc:
                last_status = f"{type(exc).__name__}:attempt{attempt}"
                time.sleep(attempt * 2.0)
        fetched.append(
            {
                "year": year,
                "quarter": quarter,
                "status": last_status,
                "rows": int(len(frame)) if not frame.empty else 0,
            }
        )
        if not frame.empty:
            write_parquet(frame, shard_path)
            frames.append(frame)
        time.sleep(float(cfg.raw["edgar"]["rate_limit_seconds"]))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df["filed_date"] = pd.to_datetime(df["filed_date"], errors="coerce")
        start_ts, end_ts = pd.to_datetime(start), pd.to_datetime(end)
        df = df[df["filed_date"].between(start_ts, end_ts)]
    write_parquet(df, out)
    summary_extra = summarize_frame(df, ["filed_date"], ["accession_no"]) if not df.empty else {}
    man = manifest(
        name="edgar_13dg_index",
        status="pass" if not df.empty else "blocked",
        output_path=out,
        rows=len(df),
        cols=df.shape[1] if not df.empty else 0,
        extra={
            **summary_extra,
            "quarters_fetched": fetched,
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"blockholders_{mode}.json", man)
    return man


def accession_url(cik: Any, accession_no: Any) -> str | None:
    cik_text = safe_int_cik(cik)
    if cik_text is None or pd.isna(accession_no):
        return None
    accession = str(accession_no).strip()
    if not accession:
        return None
    accession_clean = accession.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik_text}/{accession_clean}/{accession}.txt"


def filing_url(row: pd.Series | dict[str, Any]) -> str | None:
    filename = row.get("edgar_index_filename") if hasattr(row, "get") else None
    if filename and pd.notna(filename):
        filename = str(filename).strip()
        if filename:
            return f"https://www.sec.gov/Archives/{filename}"
    return accession_url(row.get("issuer_cik"), row.get("accession_no"))


def extract_item4(text: str) -> str:
    match = ITEM4_RE.search(text)
    if not match:
        return ""
    body = re.sub(r"<[^>]+>", " ", match.group("body"))
    body = re.sub(r"\s+", " ", body)
    return body.strip()[:10000]


def _header_section_value(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    body = match.group("body")
    value = HEADER_CIK_RE.search(body)
    return value.group(1).lstrip("0") if value else None


def _header_section_name(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    body = match.group("body")
    value = HEADER_NAME_RE.search(body)
    return value.group(1).strip()[:250] if value else None


def parse_cover_page_fields(text: str) -> dict[str, Any]:
    compact = re.sub(r"<[^>]+>", " ", text)
    compact = re.sub(r"\s+", " ", compact)
    accepted = None
    accept_match = ACCEPT_RE.search(text)
    if accept_match:
        accepted = pd.to_datetime(accept_match.group(1), format="%Y%m%d%H%M%S", errors="coerce")
    cusip_match = CUSIP_RE.search(compact)
    pct_match = PCT_RE.search(compact)
    shares_match = SHARES_RE.search(compact)
    reporting_match = REPORTING_RE.search(compact)
    return {
        "accepted_datetime_parsed": accepted,
        "subject_cik_parsed": _header_section_value(SUBJECT_SECTION_RE, text),
        "subject_name_parsed": _header_section_name(SUBJECT_SECTION_RE, text),
        "filed_by_cik_parsed": _header_section_value(FILED_BY_SECTION_RE, text),
        "filed_by_name_parsed": _header_section_name(FILED_BY_SECTION_RE, text),
        "issuer_cusip_parsed": cusip_match.group(1).upper() if cusip_match else None,
        "pct_of_class_parsed": pct_match.group(1) if pct_match else None,
        "shares_beneficially_owned_parsed": shares_match.group(1).replace(",", "") if shares_match else None,
        "holder_name_parsed": reporting_match.group(1).strip()[:250] if reporting_match else None,
    }


def activism_score(text: str) -> float:
    if not text:
        return 0.0
    lower = text.lower()
    hits = sum(1 for term in ACTIVISM_TERMS if term in lower)
    return min(1.0, hits / 5.0)


def enrich_edgar(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    in_path = cfg.raw_dir / f"blockholders_{mode}.parquet"
    if not in_path.exists():
        raise FileNotFoundError(f"Missing {in_path}; run extract first.")
    out = cfg.interim_dir / f"edgar_enriched_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="edgar_enriched",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["filed_date"], ["accession_no"]),
        )
        write_json(cfg.manifest_dir / f"edgar_enriched_{mode}.json", man)
        return man

    target_cols = [
        "accession_no",
        "form_type",
        "filed_date",
        "issuer_cik",
        "edgar_index_filename",
    ]
    work = pd.read_parquet(in_path, columns=target_cols)
    work["edgar_index_cik"] = work.get("edgar_index_cik", work.get("issuer_cik"))
    max_filings = (
        cfg.raw["edgar"]["max_filings_smoke"]
        if mode == "smoke"
        else cfg.raw["edgar"].get("max_filings_full")
    )
    if mode == "full":
        work = work[work["form_type"].astype(str).str.contains("13D", case=False, na=False)].copy()
    work["_fetch_key"] = work["accession_no"].astype(str)
    work = work.drop_duplicates("_fetch_key").copy()
    if max_filings:
        work = work.head(int(max_filings))
    print(f"EDGAR text enrichment mode={mode} target_fetches={len(work)}", flush=True)
    headers = _edgar_headers()
    delay = float(cfg.raw["edgar"]["rate_limit_seconds"])
    session = requests.Session()
    shard_dir = cfg.interim_dir / "edgar_enrichment_shards" / mode
    shard_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    fetched = []
    work["filed_date"] = pd.to_datetime(work["filed_date"], errors="coerce")
    work["_year"] = work["filed_date"].dt.year.fillna(0).astype(int)
    work["_quarter"] = work["filed_date"].dt.quarter.fillna(0).astype(int)
    for (year, quarter), shard in work.groupby(["_year", "_quarter"], dropna=False):
        shard_path = shard_dir / f"edgar_text_{year}_q{quarter}.parquet"
        partial_path = shard_dir / f"edgar_text_{year}_q{quarter}.partial.parquet"
        if shard_path.exists() and not force:
            frame = pd.read_parquet(shard_path)
            frames.append(frame)
            fetched.append({"year": int(year), "quarter": int(quarter), "status": "cached", "rows": int(len(frame))})
            continue
        print(f"EDGAR text shard {year} Q{quarter}: preparing total={len(shard)}", flush=True)
        existing = pd.DataFrame()
        if partial_path.exists() and not force:
            existing = pd.read_parquet(partial_path)
        rows: list[dict[str, Any]] = existing.to_dict(orient="records") if not existing.empty else []
        done = pd.Series(dtype=object)
        if not existing.empty and "fetch_key" in existing.columns:
            done = existing["fetch_key"].astype(str)
        shard_keys = shard["_fetch_key"].astype(str)
        remaining = shard[~shard_keys.isin(set(done))].copy()
        LOGGER.info(
            "EDGAR text shard %s Q%s: total=%s existing=%s remaining=%s",
            year,
            quarter,
            len(shard),
            len(existing),
            len(remaining),
        )
        print(
            f"EDGAR text shard {year} Q{quarter}: existing={len(existing)} remaining={len(remaining)}",
            flush=True,
        )
        for i, (_, row) in enumerate(remaining.iterrows(), start=len(existing) + 1):
            url = filing_url(row)
            result = {
                "accession_no": row.get("accession_no"),
                "edgar_index_cik": row.get("edgar_index_cik"),
                "fetch_key": row.get("_fetch_key"),
                "edgar_url": url,
                "edgar_status": "missing_url" if url is None else "pending",
                "item4_text_edgar": "",
                "activism_text_score_edgar": 0.0,
            }
            if url is not None:
                for attempt in range(1, 4):
                    try:
                        response = session.get(url, headers=headers, timeout=(5, 15))
                        result["edgar_status"] = str(response.status_code)
                        if response.status_code == 200:
                            item4 = extract_item4(response.text)
                            result.update(parse_cover_page_fields(response.text))
                            result["item4_text_edgar"] = item4
                            result["activism_text_score_edgar"] = activism_score(item4)
                            break
                        if response.status_code in {403, 429, 503}:
                            time.sleep(max(2.0, attempt * 2.0))
                        else:
                            break
                    except Exception as exc:  # pragma: no cover - network runtime
                        result["edgar_status"] = f"error:{type(exc).__name__}"
                        time.sleep(attempt * 2.0)
                time.sleep(delay)
            rows.append(result)
            if i % 25 == 0:
                LOGGER.info("EDGAR text shard %s Q%s: %s/%s", year, quarter, i, len(shard))
                print(f"EDGAR text shard {year} Q{quarter}: {i}/{len(shard)}", flush=True)
            if i % 250 == 0:
                write_parquet(pd.DataFrame(rows), partial_path)
        frame = pd.DataFrame(rows)
        write_parquet(frame, partial_path)
        write_parquet(frame, shard_path)
        try:
            partial_path.unlink()
        except FileNotFoundError:
            pass
        frames.append(frame)
        fetched.append({"year": int(year), "quarter": int(quarter), "status": "fetched", "rows": int(len(frame))})
    enriched = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not enriched.empty:
        enriched = enriched.drop_duplicates("fetch_key", keep="last")
    filings = pd.read_parquet(in_path)
    filings["edgar_index_cik"] = filings.get("edgar_index_cik", filings.get("issuer_cik"))
    filings["_fetch_key"] = filings["accession_no"].astype(str)
    enriched_for_merge = enriched.rename(columns={"fetch_key": "_fetch_key"}).drop(
        columns=["accession_no", "edgar_index_cik"], errors="ignore"
    )
    merged = filings.merge(enriched_for_merge, on="_fetch_key", how="left")
    fill_mappings = [
        ("accepted_datetime", "accepted_datetime_parsed"),
        ("issuer_cusip", "issuer_cusip_parsed"),
        ("pct_of_class", "pct_of_class_parsed"),
        ("shares_beneficially_owned", "shares_beneficially_owned_parsed"),
        ("holder_name", "holder_name_parsed"),
    ]
    override_mappings = [
        ("issuer_cik", "subject_cik_parsed"),
        ("issuer_name", "subject_name_parsed"),
        ("holder_cik", "filed_by_cik_parsed"),
        ("holder_name", "filed_by_name_parsed"),
    ]
    for dest, parsed in fill_mappings:
        if parsed in merged.columns:
            merged[dest] = merged[dest].where(merged[dest].notna(), merged[parsed])
    for dest, parsed in override_mappings:
        if parsed in merged.columns:
            merged[dest] = merged[dest].where(merged[parsed].isna(), merged[parsed])
    write_parquet(merged, out)
    man = manifest(
        name="edgar_enriched",
        status="pass",
        output_path=out,
        rows=len(merged),
        cols=merged.shape[1],
        extra={
            **summarize_frame(merged, ["filed_date"], ["accession_no"]),
            "mode": mode,
            "attempted_edgar_fetches": int(len(work)),
            "successful_edgar_fetches": int((enriched["edgar_status"] == "200").sum()) if len(enriched) else 0,
            "shards": fetched,
        },
    )
    write_json(cfg.manifest_dir / f"edgar_enriched_{mode}.json", man)
    return man


def fetch_fred(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    out = cfg.raw_dir / f"fred_regimes_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="fred_regimes",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["date"], ["date"]),
        )
        write_json(cfg.manifest_dir / f"fred_regimes_{mode}.json", man)
        return man
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        man = manifest(name="fred_regimes", status="blocked", extra={"reason": "FRED_API_KEY not set"})
        write_json(cfg.manifest_dir / f"fred_regimes_{mode}.json", man)
        return man
    start = cfg.raw["sample"]["warmup_start"] if "sample" in cfg.raw else cfg.raw["wrds"]["full_start"]
    end = cfg.raw["wrds"]["full_end"]
    frames = []
    for label, series_id in cfg.raw["fred"]["series"].items():
        url = "https://api.stlouisfed.org/fred/series/observations"
        params = {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": start,
            "observation_end": end,
        }
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        obs = response.json().get("observations", [])
        frame = pd.DataFrame(obs)[["date", "value"]].rename(columns={"value": label})
        frame[label] = pd.to_numeric(frame[label].replace(".", pd.NA), errors="coerce")
        frames.append(frame)
    df = frames[0]
    for frame in frames[1:]:
        df = df.merge(frame, on="date", how="outer")
    df["date"] = pd.to_datetime(df["date"])
    write_parquet(df, out)
    man = manifest(
        name="fred_regimes",
        status="pass",
        output_path=out,
        rows=len(df),
        cols=df.shape[1],
        extra=summarize_frame(df, ["date"], ["date"]),
    )
    write_json(cfg.manifest_dir / f"fred_regimes_{mode}.json", man)
    return man
