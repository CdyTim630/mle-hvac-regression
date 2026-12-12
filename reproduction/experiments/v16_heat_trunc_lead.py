"""v16: truncated-history simulation of the heating hurdle WITH future-setpoint features in stage 1.

Identical to v15_heat_trunc_all.py (same folds, truncation months, frozen parameters and rounds) except that the
lead features of v16_lead_features.py are appended to the frozen feature list.
--clf-rounds / --q-scale change the round counts (the frozen ones were selected on April, see v16_heat_rounds_scan.py).
Output: results/optimization_v16/heat/trunc_all_lead_{set}{tag}.npz  (pos, start, prob, q)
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
from experiments.hurdle import load_features  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402
from experiments.v16_lead_features import ALL_LEADS, HSP_LEADS, lead_features  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v16/heat"
SETS = {"hsp": HSP_LEADS, "all": ALL_LEADS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--set", choices=list(SETS), default="hsp")
    ap.add_argument("--clf-rounds", type=int, default=0, help="classifier rounds (0 = frozen 580, selected on April)")
    ap.add_argument("--q-scale", type=float, default=1.0, help="multiplier of the frozen quantile rounds (91 / 299 / 538)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", nargs="*", default=[], help="further columns of the thermal feature frame, e.g. year_cos")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    X = pd.concat([xtr.loc[:, spec["features"] + a.extra], lead_features(train)[SETS[a.set]]], axis=1)
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    hidden = (hfold >= 0) & (m < hstart)
    pos = np.flatnonzero(hidden)
    prob, q = np.zeros(len(pos)), np.zeros((len(pos), len(levels)))
    for k in range(3):
        held = hfold == k
        fit = ok & ~(held & (m < hstart))
        idx = np.flatnonzero(hidden & held)
        at = np.searchsorted(pos, idx)
        t0 = time.time()
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=a.clf_rounds or int(spec["rounds"]["classifier"]))
        prob[at] = clf.predict(X.iloc[idx], num_threads=a.threads)
        fp = fit & (np.nan_to_num(y) > 0)
        for j, al in enumerate(levels):
            mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(round(spec["rounds"][str(al)] * a.q_scale)))
            q[at, j] = mq.predict(X.iloc[idx], num_threads=a.threads)
        imp = pd.Series(clf.feature_importance("gain"), index=X.columns)
        print(time.strftime("%H:%M:%S"), "fold", k, f"{time.time()-t0:.0f}s", "lead share of classifier gain %.4f" % (imp[SETS[a.set]].sum() / imp.sum()), flush=True)
    np.savez(RES / f"trunc_all_lead_{a.set}{a.tag}.npz", pos=pos, start=hstart[pos], prob=prob, q=q)


if __name__ == "__main__":
    main()
