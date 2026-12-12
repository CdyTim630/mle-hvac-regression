"""v15: truncated-history simulation of the heating hurdle for EVERY hidden row (not only January-March).

Same folds and truncation months as v13_heat_trunc.py / v13_shift_stack2.py.  The hidden April and May rows of a
household "joined in May / June" are a transition month adjacent to the visible history: the mirrored analogue of
October for the test households that joined late.  Used to check a recalibration outside the months it was trained on.
Output: results/optimization_v15/heat/trunc_all.npz  (pos, start, prob, q)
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

FROZEN = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v15/heat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    X = xtr.loc[:, spec["features"]]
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
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=int(spec["rounds"]["classifier"]))
        prob[at] = clf.predict(X.iloc[idx], num_threads=a.threads)
        fp = fit & (np.nan_to_num(y) > 0)
        for j, al in enumerate(levels):
            mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(spec["rounds"][str(al)]))
            q[at, j] = mq.predict(X.iloc[idx], num_threads=a.threads)
        print(time.strftime("%H:%M:%S"), "fold", k, f"{time.time()-t0:.0f}s", flush=True)
    np.savez(RES / "trunc_all.npz", pos=pos, start=hstart[pos], prob=prob, q=q)


if __name__ == "__main__":
    main()
