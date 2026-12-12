"""v19: winter-fold scan of extra inputs for the heating occurrence classifier.

The feature list of the heating hurdle was selected on April / September folds, like its round counts and like the
lead features that turned out to matter in winter (v16).  This script re-tests feature groups on the partial-winter
simulations gap / s2 / s3 (households WITH winter labels, three household folds each, same rows as
v16_heat_stage1_lead.py --what partial): classifier 1000 rounds (the r2 configuration), positive quantiles taken
from results/optimization_v16/heat/partial_lead_r2.npz so that only the occurrence probability changes.

Feature groups (label-free, computed from the setpoint / weather columns of the same household):
  activity : is the heat setpoint being "used"?  rolling std of the heat / cool setpoint over 1 and 7 days, half-hours
             since the last and until the next heat-setpoint change, daily (centred) maximum of the heat setpoint
             minus the current value (depth of a set-back) and the centred daily range
  outdoor  : longer outdoor memory - mean over 14 days, minimum / maximum over 7 days
  daylead  : mean heat setpoint and outdoor temperature over the NEXT 24 hours minus the current value

Output: results/optimization_v19/heat_feature_scan.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import load_features, mixture_median  # noqa: E402
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

RES = ROOT / "experiments/results/optimization_v19"
GROUPS = {
    "activity": ["hsp_std_48", "hsp_std_336", "csp_std_336", "hsp_since_change", "hsp_until_change", "hsp_daymax_gap", "hsp_day_range"],
    "outdoor": ["out_mean_672", "out_min_336", "out_max_336"],
    "daylead": ["hsp_next48_gap", "out_next48_gap"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mode_features(raw: pd.DataFrame) -> pd.DataFrame:
    t = raw[["household_id", "timestamp", "Indoor_HeatSetpoint", "Indoor_CoolSetpoint", "Outdoor_Temperature"]].sort_values(["household_id", "timestamp"])
    out = pd.DataFrame(index=t.index)
    g = t.groupby("household_id", sort=False)
    hsp, csp, tout = t.Indoor_HeatSetpoint, t.Indoor_CoolSetpoint, t.Outdoor_Temperature
    roll = lambda s, n, f, **k: getattr(s.groupby(t.household_id, sort=False).rolling(n, min_periods=max(2, n // 8), **k), f)().reset_index(level=0, drop=True)  # noqa: E731
    out["hsp_std_48"] = roll(hsp, 48, "std")
    out["hsp_std_336"] = roll(hsp, 336, "std")
    out["csp_std_336"] = roll(csp, 336, "std")
    chg = (g.Indoor_HeatSetpoint.diff().abs() > 0.25)
    grp = chg.groupby(t.household_id, sort=False).cumsum()
    out["hsp_since_change"] = t.groupby([t.household_id, grp], sort=False).cumcount().clip(upper=672).astype("float32")
    rev = chg[::-1].groupby(t.household_id[::-1], sort=False).cumsum()[::-1]            # number of changes at or after the row
    nxt = t.assign(r=rev).groupby(["household_id", "r"], sort=False).cumcount(ascending=False)
    out["hsp_until_change"] = nxt.clip(upper=96).astype("float32")
    cmax = roll(hsp, 48, "max", center=True)
    cmin = roll(hsp, 48, "min", center=True)
    out["hsp_daymax_gap"] = cmax - hsp
    out["hsp_day_range"] = cmax - cmin
    out["out_mean_672"] = roll(tout, 672, "mean")
    out["out_min_336"] = roll(tout, 336, "min")
    out["out_max_336"] = roll(tout, 336, "max")
    fwd = lambda s: s[::-1].groupby(t.household_id[::-1], sort=False).rolling(48, min_periods=6).mean().reset_index(level=0, drop=True)[::-1]  # noqa: E731
    out["hsp_next48_gap"] = fwd(hsp) - hsp
    out["out_next48_gap"] = fwd(tout) - tout
    return out.reindex(raw.index).astype("float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap", "s2", "s3"])
    ap.add_argument("--sets", nargs="+", default=["activity", "outdoor", "daylead", "activity+outdoor+daylead"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=1000)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads, objective="binary")
    base = pd.concat([xtr.loc[:, spec["features"]], lead_features(train)[HSP_LEADS]], axis=1)
    t0 = time.time()
    extra = mode_features(train)
    log(f"extra features {time.time()-t0:.0f}s", extra.describe().T[["mean", "min", "max"]].round(2).to_dict("index"))
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    ref = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
    path = RES / "heat_feature_scan.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    for name in a.sims:
        joins, hidden = PARTIAL[name]
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target_rows = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target_rows)
        assert (ref[f"{name}_pos"] == pos).all()
        yt = y[pos]
        okt = np.isfinite(yt)
        q = ref[f"{name}_q"]

        def score(prob):
            pred = np.round(np.clip(mixture_median(prob, q, levels), 0, 60) * 4) / 4
            p = np.clip(prob[okt], 1e-6, 1 - 1e-6)
            t = (yt[okt] > 0)
            return float(np.abs(yt - pred)[okt].mean()), float(-(t * np.log(p) + (~t) * np.log(1 - p)).mean())

        if not any(r["sim"] == name and r["set"] == "base" for r in rows):
            mae, ll = score(ref[f"{name}_prob"])
            rows.append({"sim": name, "set": "base", "MAE": mae, "logloss": ll})
            log(name, "base (saved r2 probabilities)", f"MAE {mae:.4f} logloss {ll:.4f}")
        for s in a.sets:
            if any(r["sim"] == name and r["set"] == s for r in rows):
                continue
            cols = [c for gname in s.split("+") for c in GROUPS[gname]]
            X = pd.concat([base, extra[cols]], axis=1)
            prob = np.zeros(len(pos))
            t0 = time.time()
            for k in range(3):
                hide = target_rows & (hfold == k)
                idx = np.flatnonzero(hide)
                fit = ok & ~hide
                clf = lgb.train(params, lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=a.rounds)
                prob[np.searchsorted(pos, idx)] = clf.predict(X.iloc[idx], num_threads=a.threads)
            mae, ll = score(prob)
            rows.append({"sim": name, "set": s, "MAE": mae, "logloss": ll})
            np.save(RES / f"heat_scan_{name}_{s.replace('+', '_')}.npy", prob)
            log(name, s, f"MAE {mae:.4f} logloss {ll:.4f}  {time.time()-t0:.0f}s")
            path.write_text(json.dumps(rows, indent=1))
    tab = pd.DataFrame(rows)
    print(tab.pivot_table(index="set", columns="sim", values="MAE").round(4).to_string())
    print(tab.pivot_table(index="set", columns="sim", values="logloss").round(4).to_string())


if __name__ == "__main__":
    main()
