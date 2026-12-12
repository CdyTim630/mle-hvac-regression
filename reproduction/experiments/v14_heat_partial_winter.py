"""v14: does the heating hurdle under-call cold months for households whose winter was only partly observed?

The 66 households with Q1 labels are predicted in October-December with the frozen hurdle and no
recalibration.  But only 23 of them were observed in January, 43 in February; a household that joined
in March has shown the model nothing but a mild month.  Three simulations with the frozen heating
hurdle (classifier + positive quantiles), each with 3 household folds:

  gap : January joiners lose their February rows (January and March+ kept)   -> predict February
        ("full winter depth seen, unseen weeks": the situation of a January joiner in December)
  s2  : January joiners lose their January rows                              -> predict January
        ("joined in February": deepest month never seen)
  s3  : January and February joiners lose January-February                   -> predict January-February
        ("joined in March")

Output: shift_stack/stage1_partial_winter_heating.npz with, per simulation, row positions, probability,
positive quantiles.
"""
from __future__ import annotations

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
from experiments.v13_shift_stack import OUT  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"
TARGET, COMPONENT, THREADS = "heating_energy", "heating_energy__hurdle_thermal_noannual", 14
SIMS = {"gap": ((1,), (2,)), "s2": ((1,), (1,)), "s3": ((1, 2), (1, 2))}  # (join months of simulated households, hidden months)


def main():
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / TARGET / COMPONENT / "manifest.json").read_text())["spec"]
    levels = spec["levels"]
    X = xtr.loc[:, spec["features"]]
    cats = spec["categorical_features"]
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[TARGET].to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    out = {}
    for name, (joins, hidden) in SIMS.items():
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target_rows = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target_rows)
        prob = np.zeros(len(pos))
        q = np.zeros((len(pos), len(levels)))
        for k in range(3):
            hide = target_rows & (hfold == k)
            fit = ok & ~hide
            idx = np.flatnonzero(hide)
            w = np.searchsorted(pos, idx)
            t0 = time.time()
            clf = lgb.train(dict(spec["parameters"], objective="binary", num_threads=THREADS),
                            lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats),
                            num_boost_round=int(spec["rounds"]["classifier"]))
            prob[w] = clf.predict(X.iloc[idx], num_threads=THREADS)
            fp = fit & (np.nan_to_num(y) > 0)
            for jq, al in enumerate(levels):
                mq = lgb.train(dict(spec["parameters"], objective="quantile", alpha=al, num_threads=THREADS),
                               lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(spec["rounds"][str(al)]))
                q[w, jq] = mq.predict(X.iloc[idx], num_threads=THREADS)
            print(time.strftime("%H:%M:%S"), name, "fold", k, f"{time.time()-t0:.0f}s", flush=True)
        out[f"{name}_pos"], out[f"{name}_prob"], out[f"{name}_q"] = pos, prob, q
        np.savez(OUT / "stage1_partial_winter_heating.npz", **out)


if __name__ == "__main__":
    main()
