from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import stable_hash

LOGGER = logging.getLogger(__name__)


def wrds_connection():
    try:
        import wrds
    except ImportError as exc:
        raise RuntimeError("Install the wrds extra before running WRDS stages.") from exc
    username = os.environ.get("WRDS_USERNAME")
    return wrds.Connection(wrds_username=username) if username else wrds.Connection()


def raw_sql(conn: Any, sql: str) -> pd.DataFrame:
    LOGGER.info("Running SQL hash=%s", stable_hash(sql)[:12])
    return conn.raw_sql(sql)


def list_library_tables(conn: Any, library: str) -> list[str]:
    try:
        return list(conn.list_tables(library=library))
    except Exception as exc:  # pragma: no cover - WRDS runtime
        LOGGER.warning("Could not list tables for %s: %s", library, exc)
        return []


def information_schema_columns(conn: Any, pattern: str | None = None) -> pd.DataFrame:
    where = ""
    if pattern:
        safe = pattern.replace("'", "''")
        where = (
            f"where position('{safe.lower()}' in lower(table_name)) > 0 "
            f"or position('{safe.lower()}' in lower(table_schema)) > 0"
        )
    sql = f"""
        select table_schema, table_name, column_name, data_type
        from information_schema.columns
        {where}
        order by table_schema, table_name, ordinal_position
    """
    return raw_sql(conn, sql)


def first_existing_table(columns: pd.DataFrame, candidates: list[tuple[str, str]]) -> tuple[str, str] | None:
    if columns.empty:
        return None
    pairs = set(zip(columns["table_schema"], columns["table_name"]))
    for candidate in candidates:
        if candidate in pairs:
            return candidate
    return None


def cols_for(columns: pd.DataFrame, schema: str, table: str) -> list[str]:
    if columns.empty:
        return []
    subset = columns[(columns["table_schema"] == schema) & (columns["table_name"] == table)]
    return subset["column_name"].astype(str).tolist()


def select_existing(cols: list[str], desired: list[str]) -> list[str]:
    lower_map = {c.lower(): c for c in cols}
    out = []
    for col in desired:
        found = lower_map.get(col.lower())
        if found:
            out.append(found)
    return out


def read_cached_or_query(conn: Any, sql: str, output_path: Path, force: bool = False) -> pd.DataFrame:
    if output_path.exists() and not force:
        LOGGER.info("Using cached %s", output_path)
        return pd.read_parquet(output_path)
    df = raw_sql(conn, sql)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df
