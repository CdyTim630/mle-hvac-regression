"""v13: truncated-history simulation for the heating positive quantiles (with and without household id).

Same folds / simulated join months as v13_heat_trunc.py.  The frozen quantile heads (0.1/0.3/0.5,
positive rows only) are refitted with the held households truncated to "joined in month s", once
with the frozen feature list and once without household_id, and the held January-March rows are
predicted.  Purpose: check whether late joiners' positive heating amounts are under-estimated.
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
from experiments.v13_shift_stack2 import assignment  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"
TARGET, COMPONENT, THREADS = "heating_energy", "heating_energy__hurdle_thermal_noannual", 14


def main():
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / TARGET / COMPONENT / "manifest.json").read_text())["spec"]
    levels = spec["levels"]
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[TARGET].to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    q1 = (m <= 3) & (hfold >= 0)
    pos = np.flatnonzero(q1)
    out = {"pos": pos, "start": hstart[pos]}
    for tag, drop in [("id", []), ("noid", ["household_id"])]:
        feats = [f for f in spec["features"] if f not in drop]
        cats = [c for c in spec["categorical_features"] if c not in drop]
        X = xtr.loc[:, feats]
        q = np.zeros((len(pos), len(levels)))
        for k in range(3):
            held = hfold == k
            fit = ok & ~(held & (m < hstart)) & (np.nan_to_num(y) > 0)
            idx = np.flatnonzero(q1 & held)
            w = np.searchsorted(pos, idx)
            t0 = time.time()
            for jq, al in enumerate(levels):
                mq = lgb.train(dict(spec["parameters"], objective="quantile", alpha=al, num_threads=THREADS),
                               lgb.Dataset(X[fit], y[fit], categorical_feature=cats), num_boost_round=int(spec["rounds"][str(al)]))
                q[w, jq] = mq.predict(X.iloc[idx], num_threads=THREADS)
            print(time.strftime("%H:%M:%S"), tag, "fold", k, f"{time.time()-t0:.0f}s", flush=True)
        out[f"q_{tag}"] = q
    np.savez(OUT / "stage1_truncated_q1_heating_quantiles.npz", **out)


if __name__ == "__main__":
    main()
