from __future__ import annotations

import logging
import os
import re
import time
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


def _edgar_headers() -> dict[str, str]:
    ua = os.environ.get("SEC_EDGAR_USER_AGENT")
    if not ua:
        raise RuntimeError("SEC_EDGAR_USER_AGENT must be set in the environment.")
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate", "Host": "www.sec.gov"}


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
                    result["item4_text_edgar"] = item4
                    result["activism_text_score_edgar"] = activism_score(item4)
            except Exception as exc:  # pragma: no cover - network runtime
                result["edgar_status"] = f"error:{type(exc).__name__}"
            time.sleep(delay)
        rows.append(result)
    enriched = pd.DataFrame(rows)
    merged = filings.merge(enriched, on=["accession_no", "issuer_cik"], how="left")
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

