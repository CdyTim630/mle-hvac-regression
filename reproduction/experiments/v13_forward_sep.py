"""v13: forward (out-of-time) September simulation for the stage-2 correctors.

The blind-Q1 simulation only contains January-March rows, so the stage-2 models never see a
transition month and extrapolate their cold-season correction into October (Public: removing the
October temperature correction improved the score).  Here every component is refitted on
January-August and September is predicted for all 200 households.  These rows are true forward
errors of a warm-fitted model in the first cooler month and are appended to the stage-2 training set.
Saved: indoor-temperature tree ensemble parts and the heating occurrence probability / quantiles.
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
from experiments.v13_shift_stack import COMP, LOCAL_PARAMS, OUT, T, anchor, local_features  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    ev = m == 9
    pos = np.flatnonzero(ev)
    # heating hurdle
    hp = OUT / "stage1_forward_sep_heating_energy.npz"
    if not hp.exists():
        spec = json.loads((FROZEN / "heating_energy/heating_energy__hurdle_thermal_noannual/manifest.json").read_text())["spec"]
        X = xtr.loc[:, spec["features"]]
        y = train["heating_energy"].to_numpy(float)
        fit = (m <= 8) & ~np.isnan(y)
        params = dict(spec["parameters"], num_threads=a.threads)
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=spec["categorical_features"]),
                        num_boost_round=int(spec["rounds"]["classifier"]))
        prob = clf.predict(X[ev], num_threads=a.threads)
        fp = fit & (np.nan_to_num(y) > 0)
        q = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=spec["categorical_features"]),
                                       num_boost_round=int(spec["rounds"][str(al)])).predict(X[ev], num_threads=a.threads) for al in spec["levels"]])
        np.savez(hp, prob=prob, q=q, pos=pos)
        log("heating forward done")
    tp = OUT / "stage1_forward_sep.npz"
    if not tp.exists():
        y = train[T].to_numpy(float)
        fit = (m <= 8) & ~np.isnan(y)
        out = {"pos": pos}
        for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]),
                              num_boost_round=int(spec["rounds"]))
            out[short] = model.predict(X[ev], num_threads=a.threads) + anchor(X[ev], spec["anchor"])
            log("forward", short, f"{time.time()-t0:.0f}s")
        lf, lcats = local_features(), ["schedule_code", "schedule_kind"]
        loc, avail = np.zeros(len(pos)), np.zeros(len(pos), dtype=bool)
        eh = hh[pos]
        for h in np.unique(eh):
            sel = fit & (hh == h)
            if sel.sum() < 672:
                continue
            model = lgb.train(LOCAL_PARAMS, lgb.Dataset(xtr.loc[sel, lf], y[sel], categorical_feature=lcats), num_boost_round=220)
            idx = eh == h
            loc[idx] = model.predict(xtr.iloc[pos[idx]][lf], num_threads=1)
            avail[idx] = True
        out["local"], out["avail"] = loc, avail
        np.savez(tp, **out)
        log("indoor forward done; local households", int(len(np.unique(eh[avail]))))


if __name__ == "__main__":
    main()
