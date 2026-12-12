"""v16: were the round counts of the indoor-temperature tree components (selected on September) too small for winter?

Partial-winter simulation(s) (households that keep part of their winter) and one fold of the truncated-history
simulation; each global component is trained once with many rounds (frozen features, no lead features) and the hidden
rows are predicted at several iteration counts.  Output: results/optimization_v16/t/rounds_scan_{sim}.npz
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

T = "indoor_temperature"
OUT = ROOT / "experiments/results/optimization_v16/t"
SIMS = {"gap": (1, (2,)), "s2": (1, (1,)), "s3": (2, (1, 2))}
COMPONENTS = [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]
SCALE = (0.5, 1, 1.5, 2, 3, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--variant", choices=["noannual", "cosonly"], default="noannual", help="cosonly = the same components with year_cos kept (maps Q4 onto Q1)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    hjoin = train.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    for sim in a.sims:
        if sim == "fsep":                                # forward September: fit January-August, predict September (all households)
            hidden = m == 9
            fit = ok & (m <= 8)
        elif sim.startswith("cold"):                     # cold30: rows with outdoor < 30F removed from the fit and predicted (v18_cold_holdout.py)
            hidden = train.Outdoor_Temperature.to_numpy(float) < float(sim[4:])
        elif sim.startswith("trunc"):
            fold, start = assignment(train)
            hfold = np.array([fold.get(int(h), -1) for h in hh])
            hstart = np.array([start.get(int(h), 0) for h in hh])
            hidden = (hfold == int(sim[-1])) & (m < hstart)
        else:
            last_join, months = SIMS[sim]
            hidden = (hjoin <= last_join) & np.isin(m, months)
        if sim != "fsep":
            fit = ok & ~hidden
        pos = np.flatnonzero(hidden)
        out = {"pos": pos}
        for short, name in COMPONENTS:
            spec = json.loads((COMP / f"{name}__{a.variant}/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            base = int(spec["rounds"])
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(base * max(SCALE)))
            out[short] = np.stack([model.predict(X[hidden], num_iteration=int(base * s), num_threads=a.threads) + anchor(X[hidden], spec["anchor"]) for s in SCALE])
            yy, mm = y[pos], m[pos]
            okk = ~np.isnan(yy)
            print(time.strftime("%H:%M:%S"), sim, short, f"{time.time()-t0:.0f}s", " ".join("x%s %.4f" % (s, np.abs(yy - out[short][i])[okk].mean()) for i, s in enumerate(SCALE)), flush=True)
            if sim.startswith("trunc"):
                print("      Jan-Mar only:", " ".join("x%s %.4f" % (s, np.abs(yy - out[short][i])[okk & (mm <= 3)].mean()) for i, s in enumerate(SCALE)), flush=True)
        np.savez(OUT / (f"rounds_scan_{sim}.npz" if a.variant == "noannual" else f"rounds_scan_{sim}_{a.variant}.npz"), **out)


if __name__ == "__main__":
    main()
