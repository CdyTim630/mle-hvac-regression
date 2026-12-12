"""v15: partial-winter simulations for indoor temperature (the situation of the 66 households WITH Q1 labels).

Every earlier season-shift simulation hides a household's whole cold season.  That matches the 134 test
households without Q1 labels, but the submitted recipe also adds the resulting correction g to the 66
households whose January-March was in the fit.  Here the held households keep part of their winter:

  gap : households that joined in January lose February            (keep January, March-September)
  s2  : households that joined in January lose January             (keep February-September)
  s3  : households that joined in January/February lose Jan-Feb     (keep March-September)

For each simulation the two tree components, the per-household local model and the neural component are
refitted with the frozen specifications and the hidden rows are predicted.
Output: results/optimization_v15/t_partial/{sim}_trees.npz (pos, sp, tr, local, avail) and {sim}_nn.npz (pos, nn).
The two parts must run in separate processes (--part trees / --part nn): LightGBM and PyTorch each bring their own
OpenMP runtime and deadlock on macOS when used one after the other in the same process.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
T = "indoor_temperature"

OUT = ROOT / "experiments/results/optimization_v15/t_partial"
NN_SPEC = ROOT / "optimized/frozen_v4/test/models/neural/spec.json"
SIMS = {"gap": (1, (2,)), "s2": (1, (1,)), "s3": (2, (1, 2))}      # name -> (latest join month of held households, hidden months)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=list(SIMS))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--part", choices=["trees", "nn"], required=True)
    a = ap.parse_args()
    # import only what the part needs: loading LightGBM before PyTorch makes the neural part crash (two OpenMP runtimes)
    if a.part == "nn":
        from experiments import neural_frozen as nf
    else:
        import lightgbm as lgb
        from experiments.hurdle import load_features
        from experiments.v13_shift_stack import COMP, LOCAL_PARAMS, anchor, local_features
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal") if a.part == "trees" else None
    nfeat = nf.load_features("train") if a.part == "nn" else None
    nspec = json.loads(NN_SPEC.read_text())
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    hjoin = train.household_id.map(join).to_numpy()
    for sim in a.sims:
        last_join, months = SIMS[sim]
        hidden = (hjoin <= last_join) & np.isin(m, months)
        fit = ok & ~hidden
        pos = np.flatnonzero(hidden)
        path = OUT / f"{sim}_{a.part}.npz"
        if path.exists():
            continue
        if a.part == "nn":
            t0 = time.time()
            keep = ~hidden
            pred = nf.fit_predict(train.loc[keep].reset_index(drop=True), train.loc[hidden].reset_index(drop=True),
                                  nfeat.loc[keep].reset_index(drop=True), nfeat.loc[hidden].reset_index(drop=True), OUT / f"nn_{sim}", nspec)
            np.savez(path, pos=pos, nn=pred[:, 0].astype(float))
            log(sim, "nn", f"{time.time()-t0:.0f}s")
            continue
        out = {"pos": pos}
        log(sim, "held households", int(np.unique(hh[hidden]).size), "hidden rows", int(hidden.sum()), "fit rows", int(fit.sum()))
        for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]),
                              num_boost_round=int(spec["rounds"]))
            out[short] = model.predict(X[hidden], num_threads=a.threads) + anchor(X[hidden], spec["anchor"])
            log(sim, short, f"{time.time()-t0:.0f}s")
        feats = local_features()
        loc, avail = np.zeros(len(pos)), np.zeros(len(pos), dtype=bool)
        hid_hh = hh[hidden]
        for h in np.unique(hid_hh):
            sel = fit & (hh == h)
            if sel.sum() < 672:
                continue
            model = lgb.train(LOCAL_PARAMS, lgb.Dataset(xtr.loc[sel, feats], y[sel], categorical_feature=["schedule_code", "schedule_kind"]), num_boost_round=220)
            idx = hid_hh == h
            loc[idx] = model.predict(xtr.loc[hidden].loc[idx, feats], num_threads=1)
            avail[idx] = True
        out["local"], out["avail"] = loc, avail
        np.savez(path, **out)
        log(sim, "trees saved")


if __name__ == "__main__":
    main()
