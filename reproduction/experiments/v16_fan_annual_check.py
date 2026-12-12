"""v16: do the annual features of the fan models hurt in a season the fit has not seen?

Every fan model of the submitted pipeline (hurdle base, four-mass classifier/quantiles, half-hour classifier) has
year_sin AND year_cos among its inputs.  October-December lie in a (sin < 0, cos > 0) quadrant that no training row
occupies.  For indoor temperature the Public board preferred the trees without annual inputs; for cooling, cos only.
The fan was only ever judged on April / September forward folds (where the annual inputs help).

Check with the frozen fan hurdle (hurdle_base specification: classifier + positive quantiles, mixture median):
  q2   : fit January-March + July-September, predict April-June  (unseen quadrant, every annual input inside its range)
  fsep : fit January-August, predict September                    (one month ahead)
  gap  : January joiners lose February                            (seen quadrant; households keep the rest of winter)
Variants: both (frozen) | cos (year_sin dropped) | none.
Output: results/optimization_v16/fan/annual_{sim}_{variant}.npz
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

SPEC = ROOT / "optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base/manifest.json"
OUT = ROOT / "experiments/results/optimization_v16/fan"
DROP = {"both": [], "cos": ["year_sin"], "none": ["year_sin", "year_cos"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["q2", "fsep", "gap"])
    ap.add_argument("--variants", nargs="+", default=["both", "cos", "none"])
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads(SPEC.read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    m = train.timestamp.dt.month.to_numpy()
    y = train.fan_energy.to_numpy(float)
    ok = ~np.isnan(y)
    hjoin = train.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    quant = lambda v: np.round(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    for sim in a.sims:
        if sim == "q2":
            fit, pm = np.isin(m, [1, 2, 3, 7, 8, 9]), np.isin(m, [4, 5, 6])
        elif sim == "fsep":
            fit, pm = m <= 8, m == 9
        else:
            pm = (hjoin <= 1) & (m == 2)
            fit = ~pm
        fit = fit & ok
        yy = y[pm]
        okk = ~np.isnan(yy)
        for v in a.variants:
            feats = [f for f in spec["features"] if f not in DROP[v]]
            X = xtr.loc[:, feats]
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=int(spec["rounds"]["classifier"]))
            p = clf.predict(X[pm], num_threads=a.threads)
            fp = fit & (np.nan_to_num(y) > 0)
            q = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(spec["rounds"][str(al)])).predict(X[pm], num_threads=a.threads) for al in levels])
            pred = quant(np.maximum(mixture_median(p, q, levels), 0))
            np.savez(OUT / f"annual_{sim}_{v}.npz", pos=np.flatnonzero(pm), prob=p, q=q)
            mm = m[pm]
            print(time.strftime("%H:%M:%S"), "%-5s %-5s" % (sim, v), f"{time.time()-t0:.0f}s", "fan MAE %.4f  mean p %.3f (true on-rate %.3f)  mean pred %.3f (true mean %.3f)" % (
                np.abs(yy - pred)[okk].mean(), p[okk].mean(), (yy[okk] > 0).mean(), pred[okk].mean(), yy[okk].mean()),
                " by month: " + " ".join("%d:%.3f" % (k, np.abs(yy - pred)[okk & (mm == k)].mean()) for k in np.unique(mm)), flush=True)


if __name__ == "__main__":
    main()
