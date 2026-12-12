"""v20: seed bagging of the two indoor-temperature tree models (forward September: fit January-August, predict September).

The tree part of the temperature recipe is two single LightGBM models (sp: strong_physical, tr: thermal_residual; L1
objective, bagging_fraction .9).  This fits each with extra seeds and compares the seed average with the single models,
alone and inside the submitted tree ensemble / blend with the neural net.
Output: results/optimization_v20/t_seedbag_fsep.npz (pos, sp [seed x rows], tr [seed x rows])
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
from experiments.v13_shift_stack import COMP, OUT, T, anchor, tree_ensemble  # noqa: E402

RES = ROOT / "experiments/results/optimization_v20"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    m = train.timestamp.dt.month.to_numpy()
    ev = m == 9
    pos = np.flatnonzero(ev)
    y = train[T].to_numpy(float)
    fit = (m <= 8) & ~np.isnan(y)
    s1 = np.load(OUT / "stage1_forward_sep.npz")
    assert (s1["pos"] == pos).all()
    path = RES / "t_seedbag_fsep.npz"
    done = dict(np.load(path)) if path.exists() else {}
    for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
        spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
        X = xtr.loc[:, spec["features"]]
        for seed in a.seeds:
            key = f"{short}_{seed}"
            if key in done:
                continue
            t0 = time.time()
            params = dict(spec["parameters"], num_threads=a.threads, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            model = lgb.train(params, lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]))
            done[key] = model.predict(X[ev], num_threads=a.threads) + anchor(X[ev], spec["anchor"])
            np.savez(path, **done)
            log(short, "seed", seed, f"{time.time()-t0:.0f}s")
    yt = y[pos]
    ok = np.isfinite(yt)
    mae = lambda p: float(np.abs(yt - p)[ok].mean())  # noqa: E731
    nn = np.load(ROOT / "experiments/results/optimization_v16/nn/fsep_base.npz")["pred"][:, 0].astype(float)
    for short in ("sp", "tr"):
        singles = [s1[short]] + [done[f"{short}_{s}"] for s in a.seeds]
        print(short, "single models:", [round(mae(v), 4) for v in singles], " mean of", len(singles), "seeds:", round(mae(np.mean(singles, axis=0)), 4), flush=True)
    sp_b = np.mean([s1["sp"]] + [done[f"sp_{s}"] for s in a.seeds], axis=0)
    tr_b = np.mean([s1["tr"]] + [done[f"tr_{s}"] for s in a.seeds], axis=0)
    e0 = tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"])
    e1 = tree_ensemble(sp_b, tr_b, s1["local"], s1["avail"])
    print(f"tree ensemble: single seed {mae(e0):.4f} -> seed average {mae(e1):.4f};   blend 0.75 tree + 0.25 NN: {mae(0.75 * e0 + 0.25 * nn):.4f} -> {mae(0.75 * e1 + 0.25 * nn):.4f}", flush=True)


if __name__ == "__main__":
    main()
