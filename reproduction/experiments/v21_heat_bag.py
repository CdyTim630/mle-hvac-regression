"""v21: seed bagging of the heating hurdle (lead + r2 chain) - classifier AND positive quantiles.

--what sim   partial-winter folds gap / s2 / s3 (rows of v16_heat_stage1_lead.py --what partial): for every seed the
             classifier (1000 rounds) and the three positive quantiles (frozen rounds x 8) are refitted with
             seed / bagging_seed / feature_fraction_seed = seed.  Output results/optimization_v21/heat_bag_{sim}.npz
             (pos, seeds, P [seed x rows], Q [seed x rows x levels])
--what test  the same seeds fitted on all labelled rows, test set predicted.  Output heat_bag_test.npz (ids, seeds, P, Q)
--parts      c (classifier) and / or q (quantiles); a part that is skipped is stored as NaN
The evaluation (averaging over seeds, blending with the neural hurdle) is v21_heat_blend.py.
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
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

RES = ROOT / "experiments/results/optimization_v21"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["sim", "test"], default="sim")
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 12, 13])
    ap.add_argument("--parts", default="cq")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--clf-rounds", type=int, default=1000)
    ap.add_argument("--q-scale", type=float, default=8.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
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

    def fit_predict(fit, Xp, seed):
        params = dict(spec["parameters"], num_threads=a.threads, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, deterministic=True)
        p = np.full(len(Xp), np.nan)
        q = np.full((len(Xp), len(levels)), np.nan)
        if "c" in a.parts:
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=a.clf_rounds)
            p = clf.predict(Xp, num_threads=a.threads)
        if "q" in a.parts:
            fp = fit & (np.nan_to_num(y) > 0)
            for j, al in enumerate(levels):
                mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(round(spec["rounds"][str(al)] * a.q_scale)))
                q[:, j] = mq.predict(Xp, num_threads=a.threads)
        return p, q

    if a.what == "test":
        test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
        XT = pd.concat([load_features("test", "thermal").loc[:, spec["features"]], lead_features(test)[HSP_LEADS]], axis=1)
        path = RES / f"heat_bag_test{a.tag}.npz"
        P, Q, done = [], [], []
        if path.exists():
            z = np.load(path)
            P, Q, done = list(z["P"]), list(z["Q"]), [int(s) for s in z["seeds"]]
        for seed in a.seeds:
            if seed in done:
                continue
            t0 = time.time()
            p, q = fit_predict(ok, XT, seed)
            P.append(p); Q.append(q); done.append(seed)
            np.savez(path, ids=test.id.to_numpy(), seeds=np.array(done), P=np.array(P), Q=np.array(Q))
            log("test seed", seed, f"{time.time()-t0:.0f}s", "mean p %.4f" % np.nanmean(p))
        return
    for name in a.sims:
        joins, hidden = PARTIAL[name]
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target)
        path = RES / f"heat_bag_{name}{a.tag}.npz"
        P, Q, done = [], [], []
        if path.exists():
            z = np.load(path)
            P, Q, done = list(z["P"]), list(z["Q"]), [int(s) for s in z["seeds"]]
        for seed in a.seeds:
            if seed in done:
                continue
            t0 = time.time()
            p, q = np.zeros(len(pos)), np.zeros((len(pos), len(levels)))
            for k in range(3):
                hide = target & (hfold == k)
                idx = np.flatnonzero(hide)
                at = np.searchsorted(pos, idx)
                p[at], q[at] = fit_predict(ok & ~hide, X.iloc[idx], seed)
            P.append(p); Q.append(q); done.append(seed)
            np.savez(path, pos=pos, seeds=np.array(done), P=np.array(P), Q=np.array(Q))
            log(name, "seed", seed, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
