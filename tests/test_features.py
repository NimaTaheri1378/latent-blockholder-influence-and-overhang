from __future__ import annotations

import pandas as pd

from lbi.features import _standardize_ids, _trajectory_features


def test_trajectory_flags_g_to_d_and_reduction():
    raw = pd.DataFrame(
        {
            "accession_no": ["a", "b"],
            "form_type": ["SC 13G", "SC 13D/A"],
            "filed_date": ["2021-01-05", "2021-02-05"],
            "issuer_cusip": ["12345678", "12345678"],
            "holder_cik": ["100", "100"],
            "holder_name": ["Holder", "Holder"],
            "pct_of_class": ["6.0", "5.0"],
        }
    )
    std = _standardize_ids(raw)
    std["permno"] = 1
    out = _trajectory_features(std)
    assert int(out.loc[out["accession_no"].eq("b"), "g_to_d_switch_flag"].iloc[0]) == 1
    assert int(out.loc[out["accession_no"].eq("b"), "reduction_flag"].iloc[0]) == 1

