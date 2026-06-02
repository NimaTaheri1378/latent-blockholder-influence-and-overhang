from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from .config import ProjectConfig, ensure_tree
from .external import fetch_edgar_index
from .utils import manifest, stable_hash, summarize_frame, write_json, write_parquet
from .wrds_io import information_schema_columns, raw_sql, wrds_connection

LOGGER = logging.getLogger(__name__)


def _schema_map(cfg: ProjectConfig) -> dict[str, Any]:
    path = cfg.root / "configs" / "schema_map.yml"
    if not path.exists():
        raise FileNotFoundError("Run audit-schema before extract.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _date_range(cfg: ProjectConfig, mode: str) -> tuple[str, str]:
    if mode == "smoke":
        return "2021-01-01", "2021-03-31"
    return cfg.raw["wrds"]["full_start"], cfg.raw["wrds"]["full_end"]


def _alias_expr(alias: dict[str, str | None], name: str, fallback_sql: str = "null") -> str:
    col = alias.get(name)
    return f"{col} as {name}" if col else f"{fallback_sql} as {name}"


def extract_blockholders(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    return fetch_edgar_index(cfg, mode=mode, force=force)


def extract_blockholder_ownership(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    schema = _schema_map(cfg)
    table = schema["tables"]["block_all"]
    if not table.get("schema") or not table.get("table"):
        man = manifest(
            name="blockholder_ownership",
            status="blocked",
            extra={"reason": "No block_all table discovered in schema audit."},
        )
        write_json(cfg.manifest_dir / f"blockholder_ownership_{mode}.json", man)
        return man
    out = cfg.raw_dir / f"blockholder_ownership_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="blockholder_ownership",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["mtgdate"], ["firm_id", "id", "mtgdate"]),
        )
        write_json(cfg.manifest_dir / f"blockholder_ownership_{mode}.json", man)
        return man

    alias = table["aliases"]
    cols = table.get("columns", [])
    selected = [c for c in [
        "compname", "ticker", "mtgdate", "firm_id", "id", "sh_name", "shpct",
        "shrsrc", "partial", "full", "prefflag", "sumblks", "numblks", "sumout",
        "sumaflin", "sumesop", "sumdir", "sumoff", "bh_ind", "bh_flag", "aflin",
        "esopblk", "dir", "officer", "out"
    ] if c in cols]
    if not selected:
        selected = cols[:25]
    selected_sql = [f'"{c}" as "{c}"' for c in selected]
    order_col = f'"{selected[0]}"'
    limit = f"limit {cfg.raw['wrds']['max_probe_rows']}" if mode == "smoke" else ""
    sql = f"""
        select {", ".join(selected_sql)}
        from {table["schema"]}.{table["table"]}
        order by {order_col}
        {limit}
    """
    conn = wrds_connection()
    try:
        df = raw_sql(conn, sql)
    finally:
        try:
            conn.close()
        except Exception:
            pass
    write_parquet(df, out)
    man = manifest(
        name="blockholder_ownership",
        status="pass",
        output_path=out,
        rows=len(df),
        cols=df.shape[1],
        extra={
            **summarize_frame(df, ["mtgdate"], ["firm_id", "id", "mtgdate"]),
            "sql_hash": stable_hash(sql),
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"blockholder_ownership_{mode}.json", man)
    return man


def _alias_sql(alias: dict[str, str | None], name: str) -> str:
    return alias.get(name) or "null"


def _crsp_monthly_sql(start: str, end: str, limit: str) -> str:
    return f"""
        select
            m.permno, m.permco, m.date, m.ret, m.retx, m.prc, m.shrout, m.vol,
            m.cfacpr, m.cfacshr,
            n.shrcd, n.exchcd, n.siccd, n.ticker, n.ncusip, n.comnam
        from crsp.msf as m
        left join crsp.msenames as n
          on m.permno = n.permno
         and m.date between n.namedt and n.nameendt
        where m.date between '{start}' and '{end}'
          and n.shrcd in (10, 11)
          and n.exchcd in (1, 2, 3)
        order by m.permno, m.date
        {limit}
    """


def _crsp_daily_sql(start: str, end: str, limit: str) -> str:
    return f"""
        select
            d.permno, d.permco, d.date, d.ret, d.retx, d.prc, d.shrout, d.vol,
            n.shrcd, n.exchcd, n.siccd, n.ticker, n.ncusip, n.comnam
        from crsp.dsf as d
        left join crsp.dsenames as n
          on d.permno = n.permno
         and d.date between n.namedt and n.nameendt
        where d.date between '{start}' and '{end}'
          and n.shrcd in (10, 11)
          and n.exchcd in (1, 2, 3)
        order by d.permno, d.date
        {limit}
    """


def _crsp_daily_event_sql(start: str, end: str, permnos: list[int]) -> str:
    permno_sql = ",".join(str(int(p)) for p in permnos)
    return f"""
        select
            d.permno, d.date, d.ret, d.retx, d.prc, d.shrout, d.vol,
            i.vwretd as mkt_ret
        from crsp.dsf as d
        left join crsp.dsi as i
          on d.date = i.date
        where d.date between '{start}' and '{end}'
          and d.permno in ({permno_sql})
        order by d.permno, d.date
    """


def _ccm_sql(start: str, end: str, limit: str) -> str:
    return f"""
        select gvkey, lpermno as permno, linkdt, linkenddt, linktype, linkprim
        from crsp.ccmxpf_lnkhist
        where lpermno is not null
          and linktype in ('LU', 'LC', 'LS')
          and linkprim in ('P', 'C')
          and coalesce(linkenddt, '2099-12-31') >= '{start}'
          and linkdt <= '{end}'
        order by gvkey, lpermno, linkdt
        {limit}
    """


def _comp_funda_sql(start: str, end: str, limit: str) -> str:
    return f"""
        select
            gvkey, cik, datadate, fyear, fyr, indfmt, consol, popsrc, datafmt, curcd,
            at, sale, ceq, seq, txditc, pstkrv, pstkl, pstk, ib, ni, oancf,
            capx, ppent, dltt, dlc, che, xrd, act, lct, invt, rect, ap,
            csho, prcc_f
        from comp.funda
        where datadate between '{start}' and '{end}'
          and indfmt = 'INDL'
          and consol = 'C'
          and popsrc = 'D'
          and datafmt = 'STD'
        order by gvkey, datadate
        {limit}
    """


def _ff_sql(start: str, end: str, limit: str) -> str:
    return f"""
        select date, mktrf, smb, hml, rf, umd
        from ff.factors_monthly
        where date between '{start}' and '{end}'
        order by date
        {limit}
    """


def _extract_sql_dataset(
    cfg: ProjectConfig,
    *,
    name: str,
    sql: str,
    mode: str,
    force: bool = False,
    date_cols: list[str] | None = None,
    key_cols: list[str] | None = None,
) -> dict[str, Any]:
    out = cfg.raw_dir / f"{name}_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        status = "pass_cached"
    else:
        conn = wrds_connection()
        try:
            df = raw_sql(conn, sql)
        finally:
            try:
                conn.close()
            except Exception:
                pass
        write_parquet(df, out)
        status = "pass"
    man = manifest(
        name=name,
        status=status,
        output_path=out,
        rows=len(df),
        cols=df.shape[1],
        extra={**summarize_frame(df, date_cols, key_cols), "sql_hash": stable_hash(sql), "mode": mode},
    )
    write_json(cfg.manifest_dir / f"{name}_{mode}.json", man)
    return man


def extract_wrds_core(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> list[dict[str, Any]]:
    ensure_tree(cfg)
    start, end = _date_range(cfg, mode)
    limit = f"limit {cfg.raw['wrds']['max_probe_rows']}" if mode == "smoke" else ""
    manifests = [
        extract_blockholders(cfg, mode=mode, force=force),
        extract_blockholder_ownership(cfg, mode=mode, force=force),
    ]
    specs = [
        ("crsp_monthly", _crsp_monthly_sql(start, end, limit), ["date"], ["permno", "date"]),
        ("ccm_link", _ccm_sql(start, end, limit), ["linkdt"], ["gvkey", "permno", "linkdt"]),
        ("comp_funda", _comp_funda_sql(start, end, limit), ["datadate"], ["gvkey", "datadate"]),
        ("ff_monthly", _ff_sql(start, end, limit), ["date"], ["date"]),
    ]
    if mode == "smoke":
        specs.insert(1, ("crsp_daily", _crsp_daily_sql(start, end, limit), ["date"], ["permno", "date"]))
    else:
        man = manifest(
            name="crsp_daily",
            status="deferred",
            extra={
                "reason": "Full CRSP daily universe is intentionally not pulled in core extraction.",
                "next_step": "Pull matched event-window daily returns after full event linkage.",
                "mode": mode,
            },
        )
        write_json(cfg.manifest_dir / f"crsp_daily_{mode}.json", man)
        manifests.append(man)
    for name, sql, date_cols, key_cols in specs:
        try:
            manifests.append(
                _extract_sql_dataset(
                    cfg,
                    name=name,
                    sql=sql,
                    mode=mode,
                    force=force,
                    date_cols=date_cols,
                    key_cols=key_cols,
                )
            )
        except Exception as exc:
            LOGGER.exception("Extraction failed for %s", name)
            man = manifest(name=name, status="blocked", extra={"reason": str(exc), "mode": mode})
            write_json(cfg.manifest_dir / f"{name}_{mode}.json", man)
            manifests.append(man)
    manifests.append(extract_ibes_coverage(cfg, mode=mode, force=force))
    manifests.append(audit_taq_availability(cfg, mode=mode))
    return manifests


def _event_date_for_daily(events: pd.DataFrame) -> pd.Series:
    def date_series(col: str) -> pd.Series:
        if col not in events.columns:
            return pd.Series(pd.NaT, index=events.index)
        return pd.to_datetime(events[col], errors="coerce")

    accepted = date_series("accepted_datetime")
    signal = date_series("signal_date")
    filed = date_series("filed_date")
    event_dt = accepted.fillna(signal).fillna(filed)
    after_close = accepted.notna() & accepted.dt.hour.ge(16)
    event_dt = event_dt.mask(after_close, event_dt + pd.Timedelta(days=1))
    return event_dt.dt.normalize()


def _stack_event_windows(events: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    if events.empty or daily.empty:
        return pd.DataFrame()
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce").dt.normalize()
    daily["ret"] = pd.to_numeric(daily["ret"], errors="coerce")
    daily["mkt_ret"] = pd.to_numeric(daily.get("mkt_ret"), errors="coerce")
    rows: list[pd.DataFrame] = []
    grouped_daily = {int(k): v.sort_values("date").reset_index(drop=True) for k, v in daily.groupby("permno")}
    for _, event in events.iterrows():
        permno = int(event["permno"])
        sub = grouped_daily.get(permno)
        if sub is None or sub.empty:
            continue
        event_date = pd.Timestamp(event["event_date"]).normalize()
        dates = sub["date"].to_numpy(dtype="datetime64[ns]")
        event_pos = int(np.searchsorted(dates, np.datetime64(event_date), side="left"))
        if event_pos >= len(sub):
            continue
        lo = max(0, event_pos - 20)
        hi = min(len(sub), event_pos + 61)
        win = sub.iloc[lo:hi].copy()
        win["rel_day"] = np.arange(lo, hi) - event_pos
        win["accession_no"] = event.get("accession_no")
        win["event_date"] = event_date
        win["event_type"] = event.get("event_type")
        win["form_type_norm"] = event.get("form_type_norm")
        win["abret_mkt"] = win["ret"] - win["mkt_ret"]
        rows.append(win)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _numeric_flag(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(0, index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0)


def extract_event_daily_windows(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    events_path = cfg.processed_dir / f"events_linked_{mode}.parquet"
    if not events_path.exists():
        raise FileNotFoundError("Missing linked events; run build-features first.")
    out = cfg.raw_dir / f"crsp_daily_event_windows_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="crsp_daily_event_windows",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["date"], ["accession_no", "rel_day"]),
        )
        write_json(cfg.manifest_dir / f"crsp_daily_event_windows_{mode}.json", man)
        return man
    cols = [
        "accession_no",
        "permno",
        "signal_date",
        "accepted_datetime",
        "filed_date",
        "form_type_norm",
        "first_13d_flag",
        "g_to_d_switch_flag",
    ]
    available_cols = set(pq.ParquetFile(events_path).schema.names)
    events = pd.read_parquet(events_path, columns=[c for c in cols if c in available_cols])
    events = events[events["permno"].notna()].copy()
    events["event_date"] = _event_date_for_daily(events)
    events["event_type"] = np.where(
        _numeric_flag(events, "g_to_d_switch_flag").gt(0),
        "g_to_d_switch",
        np.where(_numeric_flag(events, "first_13d_flag").gt(0), "first_13d", "other"),
    )
    events = events[events["event_type"].isin(["first_13d", "g_to_d_switch"])]
    events = events.dropna(subset=["event_date"]).drop_duplicates(["accession_no", "permno", "event_type"])
    if mode == "smoke":
        events = events.head(100)
    if events.empty:
        man = manifest(
            name="crsp_daily_event_windows",
            status="blocked",
            extra={"reason": "No matched first-13D or 13G-to-13D events.", "mode": mode},
        )
        write_json(cfg.manifest_dir / f"crsp_daily_event_windows_{mode}.json", man)
        return man
    events["year"] = events["event_date"].dt.year
    raw_shard_dir = cfg.raw_dir / "crsp_daily_event_shards" / mode
    raw_shard_dir.mkdir(parents=True, exist_ok=True)
    daily_frames = []
    query_log = []
    conn = wrds_connection()
    try:
        for year, year_events in events.groupby("year"):
            permnos = sorted(int(p) for p in year_events["permno"].dropna().unique())
            start = (pd.Timestamp(f"{int(year)}-01-01") - pd.Timedelta(days=45)).date().isoformat()
            end = (pd.Timestamp(f"{int(year)}-12-31") + pd.Timedelta(days=120)).date().isoformat()
            for chunk_id, start_idx in enumerate(range(0, len(permnos), 750)):
                chunk = permnos[start_idx : start_idx + 750]
                shard_path = raw_shard_dir / f"daily_{int(year)}_{chunk_id:03d}.parquet"
                if shard_path.exists() and not force:
                    frame = pd.read_parquet(shard_path)
                    query_log.append({"year": int(year), "chunk": chunk_id, "status": "cached", "rows": int(len(frame))})
                else:
                    sql = _crsp_daily_event_sql(start, end, chunk)
                    frame = raw_sql(conn, sql)
                    write_parquet(frame, shard_path)
                    query_log.append({"year": int(year), "chunk": chunk_id, "status": "queried", "rows": int(len(frame))})
                daily_frames.append(frame)
    finally:
        try:
            conn.close()
        except Exception:
            pass
    daily = pd.concat(daily_frames, ignore_index=True).drop_duplicates(["permno", "date"]) if daily_frames else pd.DataFrame()
    windows = _stack_event_windows(events, daily)
    write_parquet(windows, out)
    summary = summarize_frame(windows, ["date"], ["accession_no", "rel_day"]) if not windows.empty else {}
    man = manifest(
        name="crsp_daily_event_windows",
        status="pass" if not windows.empty else "blocked",
        output_path=out,
        rows=len(windows),
        cols=windows.shape[1] if not windows.empty else 0,
        extra={
            **summary,
            "mode": mode,
            "events": int(len(events)),
            "unique_permnos": int(events["permno"].nunique()),
            "query_log": query_log,
        },
    )
    write_json(cfg.manifest_dir / f"crsp_daily_event_windows_{mode}.json", man)
    return man


def extract_ibes_coverage(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    start, end = _date_range(cfg, mode)
    limit = f"limit {cfg.raw['wrds']['max_probe_rows']}" if mode == "smoke" else ""
    out = cfg.raw_dir / f"ibes_coverage_{mode}.parquet"
    if out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="ibes_coverage",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["statpers"], ["permno", "statpers"]),
        )
        write_json(cfg.manifest_dir / f"ibes_coverage_{mode}.json", man)
        return man
    sql = f"""
        select
            l.permno,
            s.ticker as ibes_ticker,
            s.statpers,
            max(s.numest) as analyst_count,
            avg(s.stdev) as forecast_dispersion,
            avg(s.meanest) as mean_forecast
        from ibes.statsum_epsus as s
        left join ibes.iclink as l
          on s.ticker = l.ticker
         and l.score in (0, 1, 2)
        where s.statpers between '{start}' and '{end}'
          and s.fpi = '1'
        group by l.permno, s.ticker, s.statpers
        order by l.permno, s.statpers
        {limit}
    """
    try:
        return _extract_sql_dataset(
            cfg,
            name="ibes_coverage",
            sql=sql,
            mode=mode,
            force=force,
            date_cols=["statpers"],
            key_cols=["permno", "statpers"],
        )
    except Exception as exc:
        LOGGER.warning("IBES coverage extraction blocked: %s", exc)
        man = manifest(
            name="ibes_coverage",
            status="blocked",
            extra={"reason": str(exc), "mode": mode, "fallback": "Use non-IBES attention controls."},
        )
        write_json(cfg.manifest_dir / f"ibes_coverage_{mode}.json", man)
        return man


def audit_taq_availability(cfg: ProjectConfig, mode: str = "smoke") -> dict[str, Any]:
    """Record TAQ availability without launching a heavy TAQ pull."""
    conn = wrds_connection()
    try:
        cols = information_schema_columns(conn, "taq")
        libs = sorted(cols["table_schema"].dropna().unique().tolist()) if not cols.empty else []
        tables = (
            cols.groupby("table_schema")["table_name"].nunique().sort_values(ascending=False).head(20).to_dict()
            if not cols.empty
            else {}
        )
    except Exception as exc:
        man = manifest(
            name="taq_availability",
            status="blocked",
            extra={"reason": str(exc), "fallback": "Use CRSP turnover and Amihud-style cost proxies.", "mode": mode},
        )
        write_json(cfg.manifest_dir / f"taq_availability_{mode}.json", man)
        return man
    finally:
        try:
            conn.close()
        except Exception:
            pass
    man = manifest(
        name="taq_availability",
        status="pass" if libs else "blocked",
        extra={
            "taq_schemas_detected": libs[:50],
            "table_counts_top20": tables,
            "decision": "Do not pull raw TAQ until a bounded symbol/date cost-calibration shard is specified.",
            "fallback": "Use CRSP turnover and Amihud-style cost proxies for full-sample strategy.",
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"taq_availability_{mode}.json", man)
    return man
