from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from .config import ProjectConfig, ensure_tree
from .utils import manifest, write_json, write_text
from .wrds_io import cols_for, information_schema_columns, wrds_connection

LOGGER = logging.getLogger(__name__)


ALIAS_CANDIDATES: dict[str, list[str]] = {
    "accession_no": ["accession_no", "accession", "accession_number", "adsh", "filename"],
    "form_type": ["form_type", "form", "doctype", "type"],
    "filed_date": ["filed_date", "filing_date", "date_filed", "rdate", "fdate"],
    "accepted_datetime": ["accepted_datetime", "acceptance_datetime", "accept_time", "accepted"],
    "issuer_cik": ["issuer_cik", "cik", "cik_issuer", "subject_cik"],
    "issuer_name": ["issuer_name", "company_name", "coname", "name"],
    "issuer_ticker": ["ticker", "issuer_ticker", "tic"],
    "issuer_cusip": ["cusip", "issuer_cusip", "cusip6", "cusip8", "cusip9"],
    "holder_name": ["holder_name", "owner_name", "reporting_owner_name", "reporting_person"],
    "holder_cik": ["holder_cik", "owner_cik", "reporting_owner_cik"],
    "shares_beneficially_owned": ["shares_beneficially_owned", "shares", "shares_owned", "amount"],
    "pct_of_class": ["pct_of_class", "percent_of_class", "pct", "percent", "ownership_pct"],
    "sole_vote": ["sole_vote", "sole_voting_power"],
    "shared_vote": ["shared_vote", "shared_voting_power"],
    "sole_dispositive": ["sole_dispositive", "sole_dispositive_power"],
    "shared_dispositive": ["shared_dispositive", "shared_dispositive_power"],
    "item4_text": ["item4_text", "purpose_text", "purpose_of_transaction", "item_4"],
}


def infer_aliases(columns: list[str]) -> dict[str, str | None]:
    lower = {c.lower(): c for c in columns}
    aliases: dict[str, str | None] = {}
    for alias, candidates in ALIAS_CANDIDATES.items():
        aliases[alias] = None
        for candidate in candidates:
            if candidate.lower() in lower:
                aliases[alias] = lower[candidate.lower()]
                break
    return aliases


def run_schema_audit(cfg: ProjectConfig) -> dict[str, Any]:
    ensure_tree(cfg)
    conn = wrds_connection()
    try:
        libs = set(conn.list_libraries())
        columns = information_schema_columns(conn, "block")
        block_pairs = sorted(set(zip(columns["table_schema"], columns["table_name"])))
        preferred = None
        hint = cfg.raw["wrds"].get("block_table_hint", "block_all").lower()
        preferred_pairs = [
            ("block_all", "block"),
            ("block_all", "block2"),
            ("block_all", "blockw"),
            ("block", "block"),
            ("block", "block2"),
            ("block", "blockw"),
        ]
        pair_set = set(block_pairs)
        for pair in preferred_pairs:
            if pair in pair_set:
                preferred = pair
                break
        for schema, table in block_pairs:
            if preferred is None and (table.lower() == hint or schema.lower() == hint):
                preferred = (schema, table)
                break
        if preferred is None:
            for schema, table in block_pairs:
                if "block" in table.lower() and not schema.lower().startswith("audit"):
                    preferred = (schema, table)
                    break
        schema_payload: dict[str, Any] = {
            "created_by": "lbi.schema.run_schema_audit",
            "wrds_libraries_visible": len(libs),
            "required_libraries": {
                lib: lib in libs for lib in cfg.raw["wrds"].get("required_libraries", [])
            },
            "optional_libraries": {
                lib: lib in libs for lib in cfg.raw["wrds"].get("optional_libraries", [])
            },
            "block_candidates": [{"schema": s, "table": t} for s, t in block_pairs[:100]],
            "tables": {},
        }
        if preferred:
            block_cols = cols_for(columns, preferred[0], preferred[1])
            schema_payload["tables"]["block_all"] = {
                "schema": preferred[0],
                "table": preferred[1],
                "columns": block_cols,
                "aliases": infer_aliases(block_cols),
            }
        else:
            schema_payload["tables"]["block_all"] = {
                "schema": None,
                "table": None,
                "columns": [],
                "aliases": infer_aliases([]),
                "blocker": "Could not discover a table matching block_all.",
            }

        # Common WRDS tables, audited lazily by extraction too.
        for key, pair in {
            "crsp_msf": ("crsp", "msf"),
            "crsp_dsf": ("crsp", "dsf"),
            "crsp_msenames": ("crsp", "msenames"),
            "comp_funda": ("comp", "funda"),
            "comp_fundq": ("comp", "fundq"),
            "ccm_link": ("crsp", "ccmxpf_lnkhist"),
        }.items():
            cols = information_schema_columns(conn, pair[1])
            table_cols = cols_for(cols, pair[0], pair[1])
            schema_payload["tables"][key] = {
                "schema": pair[0],
                "table": pair[1],
                "columns": table_cols,
                "available": bool(table_cols),
            }

        out = cfg.root / "configs" / "schema_map.yml"
        write_text(out, yaml.safe_dump(schema_payload, sort_keys=False))
        man = manifest(
            name="schema_audit",
            status="pass" if preferred else "blocked",
            output_path=out,
            extra={
                "wrds_libraries_visible": len(libs),
                "block_table": schema_payload["tables"]["block_all"],
            },
        )
        write_json(cfg.manifest_dir / "schema_audit.json", man)
        LOGGER.info("Schema audit complete: %s", out)
        return man
    finally:
        try:
            conn.close()
        except Exception:
            pass
