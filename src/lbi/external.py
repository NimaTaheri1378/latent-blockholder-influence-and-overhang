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


def extract_item4(text: str) -> str:
    match = ITEM4_RE.search(text)
    if not match:
        return ""
    body = re.sub(r"<[^>]+>", " ", match.group("body"))
    body = re.sub(r"\s+", " ", body)
    return body.strip()[:10000]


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

    filings = pd.read_parquet(in_path)
    max_filings = (
        cfg.raw["edgar"]["max_filings_smoke"]
        if mode == "smoke"
        else cfg.raw["edgar"].get("max_filings_full")
    )
    work = filings.copy()
    if max_filings:
        work = work.head(int(max_filings))
    headers = _edgar_headers()
    delay = float(cfg.raw["edgar"]["rate_limit_seconds"])
    rows: list[dict[str, Any]] = []
    session = requests.Session()
    for _, row in work.iterrows():
        url = accession_url(row.get("issuer_cik"), row.get("accession_no"))
        result = {
            "accession_no": row.get("accession_no"),
            "issuer_cik": row.get("issuer_cik"),
            "edgar_url": url,
            "edgar_status": "missing_url" if url is None else "pending",
            "item4_text_edgar": "",
            "activism_text_score_edgar": 0.0,
        }
        if url is not None:
            try:
                response = session.get(url, headers=headers, timeout=30)
                result["edgar_status"] = str(response.status_code)
                if response.status_code == 200:
                    item4 = extract_item4(response.text)
                    result.update(parse_cover_page_fields(response.text))
                    result["item4_text_edgar"] = item4
                    result["activism_text_score_edgar"] = activism_score(item4)
            except Exception as exc:  # pragma: no cover - network runtime
                result["edgar_status"] = f"error:{type(exc).__name__}"
            time.sleep(delay)
        rows.append(result)
    enriched = pd.DataFrame(rows)
    merged = filings.merge(enriched, on=["accession_no", "issuer_cik"], how="left")
    for dest, parsed in [
        ("accepted_datetime", "accepted_datetime_parsed"),
        ("issuer_cusip", "issuer_cusip_parsed"),
        ("pct_of_class", "pct_of_class_parsed"),
        ("shares_beneficially_owned", "shares_beneficially_owned_parsed"),
        ("holder_name", "holder_name_parsed"),
    ]:
        if parsed in merged.columns:
            merged[dest] = merged[dest].where(merged[dest].notna(), merged[parsed])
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
