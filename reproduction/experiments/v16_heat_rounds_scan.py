"""v16: were the heating hurdle's round counts (chosen on April / September folds) too small for winter?

Partial-winter simulation(s) with the lead-aware hurdle; every model is trained once with many rounds and the
hidden rows are predicted at several iteration counts.  Output: results/optimization_v16/heat/rounds_scan_{sim}.npz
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
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL, RES  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

CLF_ROUNDS = (300, 580, 1000, 1500, 2200, 3000)
Q_SCALE = (0.5, 1, 2, 4, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    X = pd.concat([xtr.loc[:, spec["features"]], lead_features(train)[HSP_LEADS]], axis=1)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    for name in a.sims:
        joins, hidden = PARTIAL[name]
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target_rows = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target_rows)
        P = np.zeros((len(CLF_ROUNDS), len(pos)))
        Q = np.zeros((len(Q_SCALE), len(pos), len(levels)))
        for k in range(3):
            hide = target_rows & (hfold == k)
            fit = ok & ~hide
            idx = np.flatnonzero(hide)
            w = np.searchsorted(pos, idx)
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=max(CLF_ROUNDS))
            for i, r in enumerate(CLF_ROUNDS):
                P[i, w] = clf.predict(X.iloc[idx], num_iteration=r, num_threads=a.threads)
            fp = fit & (np.nan_to_num(y) > 0)
            for j, al in enumerate(levels):
                base = int(spec["rounds"][str(al)])
                mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(base * max(Q_SCALE)))
                for i, s in enumerate(Q_SCALE):
                    Q[i, w, j] = mq.predict(X.iloc[idx], num_iteration=int(base * s), num_threads=a.threads)
            print(time.strftime("%H:%M:%S"), name, "fold", k, f"{time.time()-t0:.0f}s", flush=True)
        np.savez(RES / f"rounds_scan_{name}.npz", pos=pos, P=P, Q=Q)
        yy = y[pos]
        okk = ~np.isnan(yy)
        tab = pd.DataFrame({f"q x{s}": [float(np.abs(yy - quant(np.maximum(mixture_median(P[i], Q[jx], levels), 0)))[okk].mean()) for i in range(len(CLF_ROUNDS))] for jx, s in enumerate(Q_SCALE)}, index=[f"clf {r}" for r in CLF_ROUNDS])
        print(name, "heating MAE on hidden rows (frozen: clf 580, q x1)")
        print(tab.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
