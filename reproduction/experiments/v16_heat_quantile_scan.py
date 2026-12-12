"""v16: capacity of the positive-quantile models of the heating hurdle on a winter fold.

Partial-winter simulation 'gap' (hidden February of the January joiners), lead-aware features.  The classifier
probability is taken from v16_heat_rounds_scan.py (1000 rounds); only the three quantile models are varied.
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
from experiments.v16_heat_rounds_scan import CLF_ROUNDS  # noqa: E402
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL, RES  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

CONFIGS = {"frozen": {}, "leaves127": {"num_leaves": 127}, "leaves255": {"num_leaves": 255, "min_data_in_leaf": 40}, "lr10": {"learning_rate": 0.1}, "leaves127_mdl30": {"num_leaves": 127, "min_data_in_leaf": 30},
           "leaves31": {"num_leaves": 31}}
SCALE = (1, 2, 4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="gap")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    X = pd.concat([xtr.loc[:, spec["features"]], lead_features(train)[HSP_LEADS]], axis=1)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    joins, hidden = PARTIAL[a.sim]
    members = np.array(sorted(join.index[join.isin(joins)]))
    perm = np.random.RandomState(20261126).permutation(members)
    fold = {int(h): i % 3 for i, h in enumerate(perm)}
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    target_rows = (hfold >= 0) & np.isin(m, hidden)
    pos = np.flatnonzero(target_rows)
    z = np.load(RES / f"rounds_scan_{a.sim}.npz")
    assert (z["pos"] == pos).all()
    P = z["P"][CLF_ROUNDS.index(1000)]
    yy = y[pos]
    okk = ~np.isnan(yy)
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    for name in a.configs:
        params = dict(spec["parameters"], num_threads=a.threads, **CONFIGS[name])
        Q = np.zeros((len(SCALE), len(pos), len(levels)))
        t0 = time.time()
        for k in range(3):
            hide = target_rows & (hfold == k)
            fit = ok & ~hide
            idx = np.flatnonzero(hide)
            w = np.searchsorted(pos, idx)
            fp = fit & (np.nan_to_num(y) > 0)
            for j, al in enumerate(levels):
                base = int(spec["rounds"][str(al)])
                mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(base * max(SCALE)))
                for i, s in enumerate(SCALE):
                    Q[i, w, j] = mq.predict(X.iloc[idx], num_iteration=int(base * s), num_threads=a.threads)
        print(time.strftime("%H:%M:%S"), "%-16s" % name, f"{time.time()-t0:.0f}s", " ".join("x%d %.4f" % (s, np.abs(yy - quant(np.maximum(mixture_median(P, Q[i], levels), 0)))[okk].mean()) for i, s in enumerate(SCALE)), flush=True)
        np.save(RES / f"quantile_scan_{a.sim}_{name}.npy", Q)


if __name__ == "__main__":
    main()
