from __future__ import annotations

import resource

import pandas as pd

from lbi.config import load_config
from lbi.features import _filer_success, _link_filings_to_crsp, _load_best_filings, _standardize_ids, _trajectory_features


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def log(name: str, df: pd.DataFrame) -> None:
    print(
        name,
        "rows",
        len(df),
        "cols",
        df.shape[1],
        "rss_mb",
        round(rss_mb(), 1),
        flush=True,
    )


def main() -> None:
    cfg = load_config("configs/project.yml")
    mode = "smoke"
    filings = _load_best_filings(cfg, mode)
    log("filings_raw", filings)
    std = _standardize_ids(filings)
    log("standardized", std)
    print("valid_cusip", int(std["issuer_cusip8"].notna().sum()), flush=True)
    crsp = pd.read_parquet(cfg.raw_dir / f"crsp_monthly_{mode}.parquet")
    log("crsp", crsp)
    linked = _link_filings_to_crsp(std, crsp)
    log("linked", linked)
    print(linked["link_quality"].value_counts(dropna=False).to_string(), flush=True)
    traj = _trajectory_features(linked)
    log("trajectory", traj)
    success = _filer_success(traj, crsp)
    log("filer_success", success)


if __name__ == "__main__":
    main()

