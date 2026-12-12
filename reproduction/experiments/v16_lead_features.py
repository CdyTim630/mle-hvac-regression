"""v16: future-setpoint ("lead") features.

Observation of 2026-11-27.  The thermostats pre-heat: the heating starts one to four half-hours BEFORE the recorded
heat setpoint rises (the setpoint column keeps the old value until the scheduled change), e.g. household 25,
2017-02-05: setpoint 64 F until 07:30, heating 30 min per slot from 05:30, indoor temperature 63.8 -> 69.5 F.
In the truncated-history simulation (hidden January-March) the slot right before a rise of >= 2 F has a true
heating rate of 0.49 against a predicted probability of 0.33 and a heating MAE of 4.45 (all rows: 2.26).

The setpoints of the whole test period are inputs (label-free), so the future setpoint of the same household is
a legitimate feature.  The earlier lead-feature trial (v10) was judged on April and September folds only, where
pre-heating hardly occurs.

lead_features(raw) returns, for every row of `raw` (train or test frame), differences between the setpoint k
half-hours ahead and the current one, within the household and only across consecutive 30-minute rows:
    hsp_up{1,2,3,4,6,8}, csp_up{1,2,3,4,6,8}, hsp_rise4, hsp_rise8, csp_drop4, csp_drop8
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KS = (1, 2, 3, 4, 6, 8)
HSP_LEADS = [f"hsp_up{k}" for k in KS] + ["hsp_rise4", "hsp_rise8"]
CSP_LEADS = [f"csp_up{k}" for k in KS] + ["csp_drop4", "csp_drop8"]
ALL_LEADS = HSP_LEADS + CSP_LEADS


def lead_features(raw: pd.DataFrame) -> pd.DataFrame:
    t = raw[["household_id", "timestamp", "Indoor_HeatSetpoint", "Indoor_CoolSetpoint"]].sort_values(["household_id", "timestamp"])
    g = t.groupby("household_id")
    out = pd.DataFrame(index=t.index)
    for k in KS:
        ok = (g.timestamp.shift(-k) - t.timestamp).dt.total_seconds() == 1800 * k
        out[f"hsp_up{k}"] = np.where(ok, g.Indoor_HeatSetpoint.shift(-k) - t.Indoor_HeatSetpoint, np.nan)
        out[f"csp_up{k}"] = np.where(ok, g.Indoor_CoolSetpoint.shift(-k) - t.Indoor_CoolSetpoint, np.nan)
    out["hsp_rise4"] = out[[f"hsp_up{k}" for k in (1, 2, 3, 4)]].max(axis=1)
    out["hsp_rise8"] = out[[f"hsp_up{k}" for k in KS]].max(axis=1)
    out["csp_drop4"] = out[[f"csp_up{k}" for k in (1, 2, 3, 4)]].min(axis=1)
    out["csp_drop8"] = out[[f"csp_up{k}" for k in KS]].min(axis=1)
    return out.reindex(raw.index)[ALL_LEADS].astype("float32")
