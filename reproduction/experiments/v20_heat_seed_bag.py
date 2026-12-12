"""v20: seed bagging of the heating occurrence classifier (partial-winter folds gap / s2 / s3).

The hurdle classifier is one LightGBM model (bagging_fraction .9, feature_fraction .9, one seed).  Averaging the logits of
several seeds removes the model-variance part of the error; the positive quantiles stay those of the lead + r2 chain
(results/optimization_v16/heat/partial_lead_r2.npz), so only the occurrence probability changes.
Output: results/optimization_v20/heat_seedbag_{sim}.npz (pos, P [seed x rows]) and heat_seedbag.json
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
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

RES = ROOT / "experiments/results/optimization_v20"
SEEDS = (20261008, 11, 12, 13, 14)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap", "s2", "s3"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=5)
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
    ref = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
    lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
    rows = []
    for name in a.sims:
        joins, hidden = PARTIAL[name]
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target_rows = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target_rows)
        assert (ref[f"{name}_pos"] == pos).all()
        path = RES / f"heat_seedbag_{name}.npz"
        seeds = SEEDS[:a.seeds]
        if path.exists():
            P = np.load(path)["P"]
        else:
            P = np.zeros((len(seeds), len(pos)))
            for si, seed in enumerate(seeds):
                t0 = time.time()
                params = dict(spec["parameters"], num_threads=a.threads, objective="binary", seed=seed, bagging_seed=seed, feature_fraction_seed=seed, deterministic=True)
                for k in range(3):
                    hide = target_rows & (hfold == k)
                    idx = np.flatnonzero(hide)
                    fit = ok & ~hide
                    clf = lgb.train(params, lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=a.rounds)
                    P[si, np.searchsorted(pos, idx)] = clf.predict(X.iloc[idx], num_threads=a.threads)
                log(name, "seed", seed, f"{time.time()-t0:.0f}s")
            np.savez(path, pos=pos, P=P, seeds=np.array(seeds))
        yt = y[pos]
        okt = np.isfinite(yt)
        q = ref[f"{name}_q"]

        def score(prob):
            pred = np.round(np.clip(mixture_median(prob, q, levels), 0, 60) * 4) / 4
            p = np.clip(prob[okt], 1e-6, 1 - 1e-6)
            t = yt[okt] > 0
            return float(np.abs(yt - pred)[okt].mean()), float(-(t * np.log(p) + (~t) * np.log(1 - p)).mean())

        r0 = score(ref[f"{name}_prob"])
        rows.append({"sim": name, "what": "saved r2 (seed 20261008)", "MAE": r0[0], "logloss": r0[1]})
        for si in range(len(seeds)):
            r = score(P[si])
            rows.append({"sim": name, "what": f"single seed {seeds[si]}", "MAE": r[0], "logloss": r[1]})
        for k in range(2, len(seeds) + 1):
            r = score(1 / (1 + np.exp(-lg(P[:k]).mean(axis=0))))
            rows.append({"sim": name, "what": f"logit mean of {k} seeds", "MAE": r[0], "logloss": r[1]})
        tab = pd.DataFrame([r for r in rows if r["sim"] == name])
        print(tab.round(4).to_string(), flush=True)
    (RES / "heat_seedbag.json").write_text(json.dumps(rows, indent=1))
    tab = pd.DataFrame(rows)
    print(tab.pivot_table(index="what", columns="sim", values="MAE", sort=False).round(4).to_string())


if __name__ == "__main__":
    main()
