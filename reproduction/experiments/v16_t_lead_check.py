"""v16: do future-setpoint features help the indoor-temperature tree components?

Partial-winter simulations of v15_t_partial_winter.py (gap / s2 / s3; households that keep part of their winter)
and the truncated-history simulation (households without any winter), same hidden rows.  The two global tree
components are refitted with the frozen specification plus the lead features of v16_lead_features.py and the
hidden rows are predicted.  Output: results/optimization_v16/t/{sim}_trees_lead.npz (pos, sp, tr).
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
from experiments.v13_shift_stack import COMP, anchor  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402
from experiments.v16_lead_features import ALL_LEADS, lead_features  # noqa: E402

T = "indoor_temperature"
OUT = ROOT / "experiments/results/optimization_v16/t"
SIMS = {"gap": (1, (2,)), "s2": (1, (1,)), "s3": (2, (1, 2))}
COMPONENTS = [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    L = lead_features(train)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    hjoin = train.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    for sim in a.sims:
        if sim.startswith("trunc"):                      # trunc0 / trunc1 / trunc2 = one fold of the truncated-history simulation
            fold, start = assignment(train)
            hfold = np.array([fold.get(int(h), -1) for h in hh])
            hstart = np.array([start.get(int(h), 0) for h in hh])
            hidden = (hfold == int(sim[-1])) & (m < hstart)
        else:
            last_join, months = SIMS[sim]
            hidden = (hjoin <= last_join) & np.isin(m, months)
        fit = ok & ~hidden
        out = {"pos": np.flatnonzero(hidden)}
        for short, name in COMPONENTS:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = pd.concat([xtr.loc[:, spec["features"]], L[ALL_LEADS]], axis=1)
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]))
            out[short] = model.predict(X[hidden], num_threads=a.threads) + anchor(X[hidden], spec["anchor"])
            imp = pd.Series(model.feature_importance("gain"), index=X.columns)
            log(sim, short, f"{time.time()-t0:.0f}s", "lead share of gain %.4f" % (imp[ALL_LEADS].sum() / imp.sum()))
        np.savez(OUT / f"{sim}_trees_lead.npz", **out)


if __name__ == "__main__":
    main()
