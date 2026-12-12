"""v14: truncated-history simulation for indoor temperature, extended to every hidden month.

Same folds, simulated join months and stage-1 models as v13_shift_stack2.py (three folds of the 66
early households, held households truncated to "joined in month s", s = 4..9), but the prediction is
saved for ALL rows that were removed from the fit (January .. s-1), not only January-March.  The
hidden April/May rows are the closest available analogue of October: mild heating-season weather
for a household whose cold season was never observed.

Tree parts (strong physical, thermal residual, local household model) and the frozen neural net
(checkpoints of v14_nn_blind.py are reused when their fit hashes match).
Output: results/optimization_v14/nn_blind/trunc_all.npz  (pos, start, sp, tr, local, avail, nn)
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
from experiments import neural_frozen as nf  # noqa: E402
from experiments.hurdle import load_features  # noqa: E402
from experiments.v13_shift_stack import COMP, LOCAL_PARAMS, T, anchor, local_features  # noqa: E402
from experiments.v13_shift_stack2 import NAMES, assignment  # noqa: E402

OUT = ROOT / "experiments/results/optimization_v14/nn_blind"
SPEC = ROOT / "optimized/frozen_v4/test/models/neural/spec.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-trees", action="store_true")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    hidden = (hfold >= 0) & (m < hstart)
    pos = np.flatnonzero(hidden)
    path = OUT / "trunc_all.npz"
    out = {"pos": pos, "start": hstart[pos], "sp": np.zeros(len(pos)), "tr": np.zeros(len(pos)), "local": np.zeros(len(pos)),
           "avail": np.zeros(len(pos), dtype=bool), "nn": np.zeros(len(pos))}
    # neural part first (cheap: checkpoints exist)
    spec_nn = json.loads(SPEC.read_text())
    feats_nn = nf.load_features("train")
    for k in range(3):
        held = hfold == k
        fit_mask = ~(held & (m < hstart))
        ev = hidden & held
        pred = nf.fit_predict(train.loc[fit_mask].reset_index(drop=True), train.loc[ev].reset_index(drop=True),
                              feats_nn.loc[fit_mask].reset_index(drop=True), feats_nn.loc[ev].reset_index(drop=True),
                              OUT / f"trunc_model_{k}", spec_nn)
        out["nn"][np.searchsorted(pos, np.flatnonzero(ev))] = pred[:, 0]
        log("nn fold", k, "rows", int(ev.sum()))
    np.savez(path, **out)
    if a.skip_trees:
        return
    lf, lcats = local_features(), ["schedule_code", "schedule_kind"]
    for k in range(3):
        held = hfold == k
        fit = ok & ~(held & (m < hstart))
        ev = hidden & held
        idx = np.flatnonzero(ev)
        where = np.searchsorted(pos, idx)
        for short, name in NAMES:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]),
                              num_boost_round=int(spec["rounds"]))
            out[short][where] = model.predict(X.iloc[idx], num_threads=a.threads) + anchor(X.iloc[idx], spec["anchor"])
            log("fold", k, short, f"{time.time()-t0:.0f}s", "eval rows", len(idx))
        for h in np.unique(hh[ev]):
            sel = fit & (hh == h)
            if sel.sum() < 672:
                continue
            model = lgb.train(LOCAL_PARAMS, lgb.Dataset(xtr.loc[sel, lf], y[sel], categorical_feature=lcats), num_boost_round=220)
            ih = idx[hh[idx] == h]
            w = np.searchsorted(pos, ih)
            out["local"][w] = model.predict(xtr.iloc[ih][lf], num_threads=1)
            out["avail"][w] = True
        np.savez(path, **out)
        log("fold", k, "saved")


if __name__ == "__main__":
    main()
