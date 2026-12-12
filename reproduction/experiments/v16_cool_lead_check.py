"""v16: do future cool-setpoint features (pre-cooling before the cool setpoint drops) help the cooling hurdle?

Forward simulations with the frozen cos-only cooling hurdle (classifier + positive quantiles):
  sep : fit January-August, predict September (all households)
  may : fit January-April,  predict May       (households that joined by April)
Each is fitted twice: frozen features, and frozen features + the lead features of v16_lead_features.py.
Output: results/optimization_v16/cool/{sim}_{base|lead}.npz (pos, prob, q)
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
from experiments.v16_lead_features import ALL_LEADS, lead_features  # noqa: E402

COMP = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
OUT = ROOT / "experiments/results/optimization_v16/cool"
SIMS = {"sep": (8, 9), "may": (4, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["sep"])
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((COMP / "spec.json").read_text())
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    L = lead_features(train)[ALL_LEADS]
    m = train.timestamp.dt.month.to_numpy()
    y = train.cooling_energy.to_numpy(float)
    ok = ~np.isnan(y)
    for sim in a.sims:
        last, target = SIMS[sim]
        fit, ev = (m <= last) & ok, m == target
        for tag, X in (("base", xtr.loc[:, spec["features"]]), ("lead", pd.concat([xtr.loc[:, spec["features"]], L], axis=1))):
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=int(spec["rounds"]["classifier"]))
            prob = clf.predict(X[ev], num_threads=a.threads)
            fp = fit & (np.nan_to_num(y) > 0)
            q = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats),
                                           num_boost_round=int(spec["rounds"][str(al)])).predict(X[ev], num_threads=a.threads) for al in levels])
            np.savez(OUT / f"{sim}_{tag}.npz", pos=np.flatnonzero(ev), prob=prob, q=q)
            print(time.strftime("%H:%M:%S"), sim, tag, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
