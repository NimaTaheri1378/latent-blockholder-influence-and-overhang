from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ProjectConfig, ensure_tree
from .external import activism_score
from .utils import manifest, month_end, summarize_frame, write_json, write_parquet

LOGGER = logging.getLogger(__name__)


def _load_best_filings(cfg: ProjectConfig, mode: str) -> pd.DataFrame:
    enriched = cfg.interim_dir / f"edgar_enriched_{mode}.parquet"
    raw = cfg.raw_dir / f"blockholders_{mode}.parquet"
    if enriched.exists():
        return pd.read_parquet(enriched)
    if raw.exists():
        return pd.read_parquet(raw)
    raise FileNotFoundError("Missing blockholder filings; run extract first.")


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace("%", "", regex=False), errors="coerce")


def _standardize_ids(filings: pd.DataFrame) -> pd.DataFrame:
    df = filings.copy()
    for col in ["filed_date", "accepted_datetime"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "accepted_datetime" in df.columns and df["accepted_datetime"].notna().any():
        df["signal_date"] = df["accepted_datetime"].fillna(df.get("filed_date"))
    else:
        df["signal_date"] = df.get("filed_date")
    df["signal_month"] = month_end(df["signal_date"])
    df["form_type_norm"] = df.get("form_type", "").astype(str).str.upper()
    df["is_13d"] = df["form_type_norm"].str.contains("13D", na=False)
    df["is_13g"] = df["form_type_norm"].str.contains("13G", na=False)
    df["is_amendment"] = df["form_type_norm"].str.contains("/A", na=False)
    df["issuer_cusip8"] = df.get("issuer_cusip", "").astype(str).str.upper().str.replace(r"\W", "", regex=True).str[:8]
    df.loc[df["issuer_cusip8"].str.len() < 6, "issuer_cusip8"] = pd.NA
    df["holder_key"] = (
        df.get("holder_cik", "").astype(str).fillna("")
        + "|"
        + df.get("holder_name", "").astype(str).str.lower().str.strip()
    )
    df["pct_of_class_num"] = _to_numeric(df.get("pct_of_class", pd.Series(index=df.index, dtype=float)))
    df["shares_owned_num"] = _to_numeric(
        df.get("shares_beneficially_owned", pd.Series(index=df.index, dtype=float))
    )
    for col in ["sole_vote", "shared_vote", "sole_dispositive", "shared_dispositive"]:
        df[col + "_num"] = _to_numeric(df.get(col, pd.Series(index=df.index, dtype=float)))
    text_wrds = df.get("item4_text", pd.Series("", index=df.index)).fillna("").astype(str)
    text_edgar = df.get("item4_text_edgar", pd.Series("", index=df.index)).fillna("").astype(str)
    df["item4_text_final"] = np.where(text_edgar.str.len() > text_wrds.str.len(), text_edgar, text_wrds)
    base_score = text_wrds.map(activism_score)
    edgar_score = df.get("activism_text_score_edgar", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["activism_text_score"] = np.maximum(base_score.astype(float), edgar_score.astype(float))
    return df


def _norm_cik(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.extract(r"(\d+)", expand=False)
        .dropna()
        .astype(float)
        .astype("Int64")
        .astype(str)
        .reindex(series.index)
    )


def _link_by_cik_ccm(filings: pd.DataFrame, comp: pd.DataFrame, ccm: pd.DataFrame) -> pd.DataFrame:
    if comp.empty or ccm.empty or "cik" not in comp.columns:
        out = filings.copy()
        out["permno_cik"] = pd.NA
        return out
    work = filings.copy()
    work["_row_id"] = np.arange(len(work))
    work["issuer_cik_norm"] = _norm_cik(work.get("issuer_cik", pd.Series(index=work.index, dtype=object)))
    comp_map = comp[["gvkey", "cik", "datadate"]].dropna(subset=["gvkey", "cik", "datadate"]).copy()
    comp_map["issuer_cik_norm"] = _norm_cik(comp_map["cik"])
    comp_map["datadate"] = pd.to_datetime(comp_map["datadate"], errors="coerce")
    comp_map = comp_map.dropna(subset=["issuer_cik_norm", "datadate"]).sort_values(
        ["datadate", "issuer_cik_norm"]
    )
    left = work.dropna(subset=["issuer_cik_norm", "signal_month"]).sort_values(
        ["signal_month", "issuer_cik_norm"]
    )
    if left.empty or comp_map.empty:
        out = filings.copy()
        out["permno_cik"] = pd.NA
        return out
    asof = pd.merge_asof(
        left,
        comp_map,
        left_on="signal_month",
        right_on="datadate",
        by="issuer_cik_norm",
        direction="backward",
        tolerance=pd.Timedelta(days=900),
    )
    links = ccm[["gvkey", "permno", "linkdt", "linkenddt"]].dropna(subset=["gvkey", "permno"]).copy()
    links["linkdt"] = pd.to_datetime(links["linkdt"], errors="coerce")
    links["linkenddt"] = pd.to_datetime(links["linkenddt"], errors="coerce").fillna(pd.Timestamp("2099-12-31"))
    asof = asof.merge(links, on="gvkey", how="left", suffixes=("", "_ccm"))
    permno_col = "permno_ccm" if "permno_ccm" in asof.columns else "permno"
    active = asof[
        (asof[permno_col].notna())
        & (asof["linkdt"].le(asof["signal_month"]))
        & (asof["linkenddt"].ge(asof["signal_month"]))
    ].copy()
    active["link_gap_days"] = (active["signal_month"] - active["datadate"]).dt.days.abs()
    active = active.sort_values(["_row_id", "link_gap_days"]).drop_duplicates("_row_id")
    out = filings.copy()
    out["_row_id"] = np.arange(len(out))
    out = out.merge(
        active[["_row_id", permno_col]].rename(columns={permno_col: "permno_cik"}),
        on="_row_id",
        how="left",
    )
    return out.drop(columns=["_row_id"])


def _link_filings_to_crsp(
    filings: pd.DataFrame,
    crsp: pd.DataFrame,
    comp: pd.DataFrame | None = None,
    ccm: pd.DataFrame | None = None,
) -> pd.DataFrame:
    crsp_names = crsp[["permno", "date", "ncusip", "ticker", "comnam"]].copy()
    crsp_names["date"] = pd.to_datetime(crsp_names["date"])
    crsp_names["signal_month"] = month_end(crsp_names["date"])
    crsp_names["ncusip8"] = crsp_names["ncusip"].astype(str).str.upper().str.replace(r"\W", "", regex=True).str[:8]
    crsp_names.loc[crsp_names["ncusip8"].str.len() < 6, "ncusip8"] = pd.NA
    crsp_names = crsp_names.dropna(subset=["permno", "signal_month", "ncusip8"]).drop_duplicates(
        ["ncusip8", "signal_month", "permno"]
    )
    valid = filings[filings["issuer_cusip8"].notna()].copy()
    invalid = filings[filings["issuer_cusip8"].isna()].copy()
    linked_valid = valid.merge(
        crsp_names[["ncusip8", "signal_month", "permno"]],
        left_on=["issuer_cusip8", "signal_month"],
        right_on=["ncusip8", "signal_month"],
        how="left",
    )
    invalid["ncusip8"] = pd.NA
    invalid["permno"] = pd.NA
    linked = pd.concat([linked_valid, invalid], ignore_index=True, sort=False)
    linked["link_quality"] = np.where(linked["permno"].notna(), "cusip8_month", "unmatched")
    if comp is not None and ccm is not None:
        cik_linked = _link_by_cik_ccm(linked, comp, ccm)
        needs = cik_linked["permno"].isna() & cik_linked["permno_cik"].notna()
        cik_linked.loc[needs, "permno"] = cik_linked.loc[needs, "permno_cik"]
        cik_linked.loc[needs, "link_quality"] = "cik_ccm"
        linked = cik_linked.drop(columns=["permno_cik"], errors="ignore")
    return linked


def _trajectory_features(filings: pd.DataFrame) -> pd.DataFrame:
    df = filings.sort_values(["permno", "holder_key", "signal_date", "accession_no"]).copy()
    group = df.groupby(["permno", "holder_key"], dropna=False)
    df["prev_pct_of_class"] = group["pct_of_class_num"].shift(1)
    df["prev_form_type_norm"] = group["form_type_norm"].shift(1)
    df["delta_pct"] = df["pct_of_class_num"] - df["prev_pct_of_class"]
    df["first_filing_for_pair"] = group.cumcount() == 0
    df["first_13d_flag"] = (df["first_filing_for_pair"] & df["is_13d"]).astype(int)
    df["first_13g_flag"] = (df["first_filing_for_pair"] & df["is_13g"]).astype(int)
    df["g_to_d_switch_flag"] = (df["prev_form_type_norm"].str.contains("13G", na=False) & df["is_13d"]).astype(int)
    df["d_to_g_switch_flag"] = (df["prev_form_type_norm"].str.contains("13D", na=False) & df["is_13g"]).astype(int)
    df["reduction_flag"] = (df["delta_pct"] < -0.25).astype(int)
    df["near_threshold_exit_flag"] = (
        (df["pct_of_class_num"].between(4.5, 6.0, inclusive="both")) & (df["delta_pct"] < 0)
    ).astype(int)
    df["negative_amendment"] = (df["is_amendment"] & (df["delta_pct"] < 0)).astype(int)
    df["vote_power_sum"] = (
        df[["sole_vote_num", "shared_vote_num", "sole_dispositive_num", "shared_dispositive_num"]]
        .fillna(0.0)
        .sum(axis=1)
    )
    df["voting_power_score"] = np.log1p(df["vote_power_sum"].clip(lower=0))
    df["accumulation_velocity"] = df["delta_pct"].clip(lower=0).fillna(0.0)
    return df


def _filer_success(filings: pd.DataFrame, crsp: pd.DataFrame) -> pd.DataFrame:
    valid_filings = filings[filings["permno"].notna()].copy()
    if valid_filings.empty:
        out = filings.copy()
        out["filer_success_score"] = 0.0
        return out
    returns = crsp[["permno", "date", "ret"]].copy()
    returns["date"] = pd.to_datetime(returns["date"])
    returns["signal_month"] = month_end(returns["date"])
    returns["ret"] = pd.to_numeric(returns["ret"], errors="coerce")
    event_keys = valid_filings[["permno", "holder_key", "signal_month"]].drop_duplicates()
    month_rets = returns.groupby(["permno", "signal_month"], as_index=False)["ret"].mean()
    event_rets = event_keys.merge(
        month_rets[["permno", "signal_month", "ret"]],
        on=["permno", "signal_month"],
        how="left",
    )
    event_rets = event_rets.sort_values(["holder_key", "signal_month"])
    event_rets["filer_success_score"] = (
        event_rets.groupby("holder_key")["ret"].transform(lambda s: s.shift(1).rolling(12, min_periods=3).mean())
    )
    event_rets = event_rets.drop_duplicates(["permno", "holder_key", "signal_month"])
    return filings.merge(
        event_rets[["permno", "holder_key", "signal_month", "filer_success_score"]],
        on=["permno", "holder_key", "signal_month"],
        how="left",
    ).assign(filer_success_score=lambda x: x["filer_success_score"].fillna(0.0))


def _rank_monthly(s: pd.Series) -> pd.Series:
    if s.notna().sum() == 0:
        return pd.Series(np.nan, index=s.index)
    return s.rank(pct=True) - 0.5


def _build_monthly_features(filings: pd.DataFrame, crsp: pd.DataFrame, ff: pd.DataFrame | None) -> pd.DataFrame:
    agg = filings.groupby(["permno", "signal_month"], as_index=False).agg(
        filings_count=("accession_no", "count"),
        first_13d_flag=("first_13d_flag", "max"),
        first_13g_flag=("first_13g_flag", "max"),
        g_to_d_switch_flag=("g_to_d_switch_flag", "max"),
        d_to_g_switch_flag=("d_to_g_switch_flag", "max"),
        reduction_flag=("reduction_flag", "max"),
        negative_amendment_count=("negative_amendment", "sum"),
        near_threshold_exit_flag=("near_threshold_exit_flag", "max"),
        activism_text_score=("activism_text_score", "max"),
        voting_power_score=("voting_power_score", "max"),
        accumulation_velocity=("accumulation_velocity", "sum"),
        filer_success_score=("filer_success_score", "mean"),
        pct_of_class_mean=("pct_of_class_num", "mean"),
        pct_of_class_max=("pct_of_class_num", "max"),
    )
    panel = crsp.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["signal_month"] = month_end(panel["date"])
    panel["ret"] = pd.to_numeric(panel["ret"], errors="coerce")
    panel["retx"] = pd.to_numeric(panel.get("retx"), errors="coerce")
    panel["prc_abs"] = pd.to_numeric(panel["prc"], errors="coerce").abs()
    panel["shrout"] = pd.to_numeric(panel["shrout"], errors="coerce")
    panel["vol"] = pd.to_numeric(panel["vol"], errors="coerce")
    panel["me_musd"] = panel["prc_abs"] * panel["shrout"] / 1000.0
    panel["turnover"] = panel["vol"] / panel["shrout"].replace(0, np.nan)
    panel["illiq_proxy"] = panel["ret"].abs() / (panel["vol"] * panel["prc_abs"]).replace(0, np.nan)
    panel = panel.merge(agg, on=["permno", "signal_month"], how="left")
    feature_cols = [
        "filings_count",
        "first_13d_flag",
        "first_13g_flag",
        "g_to_d_switch_flag",
        "d_to_g_switch_flag",
        "reduction_flag",
        "negative_amendment_count",
        "near_threshold_exit_flag",
        "activism_text_score",
        "voting_power_score",
        "accumulation_velocity",
        "filer_success_score",
        "pct_of_class_mean",
        "pct_of_class_max",
    ]
    for col in feature_cols:
        panel[col] = panel[col].fillna(0.0)
    panel["stale_passive_block_score"] = (
        (panel["first_13g_flag"] > 0).astype(float)
        * (1.0 - panel["turnover"].rank(pct=True).fillna(0.5))
    )
    panel["exit_hazard_score"] = (
        panel["negative_amendment_count"]
        + panel["reduction_flag"]
        + panel["near_threshold_exit_flag"]
        + panel["d_to_g_switch_flag"]
    )
    panel["illiquid_supply_score"] = panel["exit_hazard_score"] * panel["illiq_proxy"].rank(pct=True).fillna(0.5)
    influence = [
        "first_13d_flag",
        "g_to_d_switch_flag",
        "activism_text_score",
        "voting_power_score",
        "accumulation_velocity",
        "filer_success_score",
    ]
    overhang = [
        "reduction_flag",
        "negative_amendment_count",
        "near_threshold_exit_flag",
        "stale_passive_block_score",
        "exit_hazard_score",
        "illiquid_supply_score",
    ]
    for col in influence + overhang:
        panel[f"{col}_rank"] = panel.groupby("signal_month")[col].transform(_rank_monthly).fillna(0.0)
    panel["bii"] = panel[[f"{c}_rank" for c in influence]].mean(axis=1)
    panel["boi"] = panel[[f"{c}_rank" for c in overhang]].mean(axis=1)
    panel["managed_signal"] = panel["bii"] - panel["boi"]
    panel["ret_fwd_1m"] = panel.groupby("permno")["ret"].shift(-1)
    if ff is not None and not ff.empty:
        factors = ff.copy()
        factors["date"] = pd.to_datetime(factors["date"])
        factors["signal_month"] = month_end(factors["date"])
        factors["rf"] = pd.to_numeric(factors["rf"], errors="coerce")
        panel = panel.merge(factors[["signal_month", "rf"]], on="signal_month", how="left")
        # WRDS factor files are usually percent returns.
        rf = np.where(panel["rf"].abs() > 1, panel["rf"] / 100.0, panel["rf"])
        panel["ret_excess_fwd_1m"] = panel["ret_fwd_1m"] - pd.Series(rf, index=panel.index)
    else:
        panel["ret_excess_fwd_1m"] = panel["ret_fwd_1m"]
    panel = panel.sort_values(["permno", "signal_month"])
    return panel


def _merge_ibes_if_available(cfg: ProjectConfig, panel: pd.DataFrame, mode: str) -> pd.DataFrame:
    path = cfg.raw_dir / f"ibes_coverage_{mode}.parquet"
    if not path.exists():
        panel["analyst_count"] = 0.0
        panel["forecast_dispersion"] = np.nan
        return panel
    ibes = pd.read_parquet(path)
    if ibes.empty or "permno" not in ibes or "statpers" not in ibes:
        panel["analyst_count"] = 0.0
        panel["forecast_dispersion"] = np.nan
        return panel
    ibes = ibes.copy()
    ibes["signal_month"] = month_end(ibes["statpers"])
    ibes = ibes.groupby(["permno", "signal_month"], as_index=False).agg(
        analyst_count=("analyst_count", "max"),
        forecast_dispersion=("forecast_dispersion", "mean"),
    )
    out = panel.merge(ibes, on=["permno", "signal_month"], how="left")
    out["analyst_count"] = out["analyst_count"].fillna(0.0)
    return out


def build_features(cfg: ProjectConfig, mode: str = "smoke", force: bool = False) -> dict[str, Any]:
    ensure_tree(cfg)
    out = cfg.processed_dir / f"features_monthly_{mode}.parquet"
    events_out = cfg.processed_dir / f"events_linked_{mode}.parquet"
    if out.exists() and events_out.exists() and not force:
        df = pd.read_parquet(out)
        man = manifest(
            name="features_monthly",
            status="pass_cached",
            output_path=out,
            rows=len(df),
            cols=df.shape[1],
            extra=summarize_frame(df, ["signal_month"], ["permno", "signal_month"]),
        )
        write_json(cfg.manifest_dir / f"features_monthly_{mode}.json", man)
        return man
    filings = _standardize_ids(_load_best_filings(cfg, mode))
    crsp = pd.read_parquet(cfg.raw_dir / f"crsp_monthly_{mode}.parquet")
    comp_path = cfg.raw_dir / f"comp_funda_{mode}.parquet"
    ccm_path = cfg.raw_dir / f"ccm_link_{mode}.parquet"
    comp = pd.read_parquet(comp_path) if comp_path.exists() else None
    ccm = pd.read_parquet(ccm_path) if ccm_path.exists() else None
    ff_path = cfg.raw_dir / f"ff_monthly_{mode}.parquet"
    ff = pd.read_parquet(ff_path) if ff_path.exists() else None
    linked = _link_filings_to_crsp(filings, crsp, comp, ccm)
    linked = _trajectory_features(linked)
    linked = _filer_success(linked, crsp)
    panel = _build_monthly_features(linked, crsp, ff)
    panel = _merge_ibes_if_available(cfg, panel, mode)
    write_parquet(linked, events_out)
    write_parquet(panel, out)
    man = manifest(
        name="features_monthly",
        status="pass",
        output_path=out,
        rows=len(panel),
        cols=panel.shape[1],
        extra={
            **summarize_frame(panel, ["signal_month"], ["permno", "signal_month"]),
            "linked_events_path": str(events_out),
            "matched_event_rate": float(linked["permno"].notna().mean()) if len(linked) else None,
            "mode": mode,
        },
    )
    write_json(cfg.manifest_dir / f"features_monthly_{mode}.json", man)
    return man
