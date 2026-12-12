"""v13: truncated-history simulation for the heating occurrence classifier.

The blind-Q1 simulation (v13_shift_stack_energy.py) hides every simulated household's cold season
but keeps April-September, so each of them still shows some spring heating.  Most test households
without Q1 labels joined in June-September and show almost no heating at all in the fit; the full
classifier gives them clearly lower December probabilities than earlier joiners at the same weather.
Here the 66 early households are split in three folds (same assignment as v13_shift_stack2.py); the
held households are truncated to "joined in month s" (s = 4..9), the frozen heating classifier is
refitted, and their January-March occurrence probability is saved for the stage-2 recalibration.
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
from experiments.v13_shift_stack import OUT  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="heating_energy")
    ap.add_argument("--component", default="heating_energy__hurdle_thermal_noannual")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / a.target / a.component / "manifest.json").read_text())["spec"]
    X = xtr.loc[:, spec["features"]]
    params = dict(spec["parameters"], objective="binary", num_threads=a.threads)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[a.target].to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    q1 = (m <= 3) & (hfold >= 0)
    pos = np.flatnonzero(q1)
    prob = np.zeros(len(pos))
    for k in range(3):
        held = hfold == k
        fit = ok & ~(held & (m < hstart))
        idx = np.flatnonzero(q1 & held)
        t0 = time.time()
        clf = lgb.train(params, lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=spec["categorical_features"]),
                        num_boost_round=int(spec["rounds"]["classifier"]))
        prob[np.searchsorted(pos, idx)] = clf.predict(X.iloc[idx], num_threads=a.threads)
        print(time.strftime("%H:%M:%S"), "fold", k, f"{time.time()-t0:.0f}s", flush=True)
    np.savez(OUT / f"stage1_truncated_q1_{a.target}.npz", prob=prob, pos=pos, start=hstart[pos])


if __name__ == "__main__":
    main()
