"""v20: seed bagging of the four-state fan classifier (the S10 / S11 input that decides between the atoms 0 / 5 / 30 and the
interior).  One fit per seed on a fold of v17_fan_fold.py, frozen specification and rounds x --scale.

  --what fit   LightGBM only:  results/optimization_v17/fan/{sim}/clf_seeds.npz  (seed -> probabilities of the hidden rows)
  --what eval  NumPy only:     S10 and S11 with the single classifier vs the mean of the seeds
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
OUT = ROOT / "experiments/results/optimization_v17/fan"
HALF = ROOT / "optimized/half_hour_candidate/models"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit(a):
    import lightgbm as lgb
    from experiments.hurdle import load_features
    from experiments.v17_fan_fold import hidden_mask, month_cap
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    xtr["half_hour_slot"] = train.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
    y = train.fan_energy.to_numpy(float)
    ok = np.isfinite(y)
    cls = np.where(y == 0, 0, np.where(y == 5, 1, np.where(y == 30, 3, 2))).astype(np.int32)
    contract = json.loads((HALF / "classifier.json").read_text())["contract"]
    names = lgb.Booster(model_file=str(HALF / "classifier.txt")).feature_name()
    X = xtr.loc[:, names]
    for sim in a.sims:
        D = OUT / sim
        hid = hidden_mask(train, sim)
        assert (np.flatnonzero(hid) == np.load(D / "pos.npy")).all()
        fitm = ok & ~hid
        if month_cap(sim):
            fitm = fitm & (train.timestamp.dt.month.to_numpy() <= month_cap(sim))
        path = D / f"clf_seeds_x{a.scale:g}.npz"
        done = dict(np.load(path)) if path.exists() else {}
        for seed in a.seeds:
            if str(seed) in done:
                continue
            t0 = time.time()
            params = dict(contract["parameters"], num_threads=a.threads, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            model = lgb.train(params, lgb.Dataset(X[fitm], cls[fitm], categorical_feature=contract["categorical_features"]), num_boost_round=int(round(contract["rounds"] * a.scale)))
            done[str(seed)] = model.predict(X[hid], num_threads=a.threads).astype(np.float32)
            np.savez(path, **done)
            log(sim, "seed", seed, f"{time.time()-t0:.0f}s")
        print(sim, "classifier parameters:", {k: contract["parameters"].get(k) for k in ("bagging_fraction", "feature_fraction", "num_leaves", "learning_rate")}, flush=True)


def evaluate(a):
    from experiments import v10_conditional_confidence as m
    from experiments.v17_fan_fold import CLF_SCALE, month_cap
    parent, math = m.parent, m.math
    pooled = parent.legacy_functions()["pooled_median"]
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    mon = train.timestamp.dt.month.to_numpy()
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = train.fan_energy.to_numpy(float)[pos]
        ok = np.isfinite(y)
        hh = train.household_id.to_numpy()[pos]
        cov = parent.COVARIATES
        fitf = train.loc[~hid & ((mon <= month_cap(sim)) if month_cap(sim) else True), cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        if (D / "heat.npz").exists():
            hz = np.load(D / "heat.npz")
            heat = (hz["prob"], hz["q"])
        else:
            hz = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
            assert (hz[f"{sim}_pos"] == pos).all()
            heat = (hz[f"{sim}_prob"], hz[f"{sim}_q"])
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        energy = {"cooling": (cool["pc"], cool["qc"]), "heating": heat}
        S = np.load(D / f"clf_seeds_x{a.scale:g}.npz")
        ref = np.load(D / "clf.npy")[CLF_SCALE.index(a.scale)]
        probs = {"saved": ref, **{f"seed {k}": S[k].astype(float) for k in S.files}}
        probs[f"mean of {len(S.files)} seeds"] = np.mean([S[k].astype(float) for k in S.files], axis=0)
        probs[f"mean of saved + {len(S.files)} seeds"] = np.mean([ref] + [S[k].astype(float) for k in S.files], axis=0)
        res = {}
        for name, P in probs.items():
            p = P / P.sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
            s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            s11 = proc(m.predict(ctx, energy, fan, tables, w)[0])
            res[name] = s11
            print(f"{sim}  x{a.scale:g}  {name:26s} S10 {np.abs(y - s10)[ok].mean():.4f}   S11 {np.abs(y - s11)[ok].mean():.4f}", flush=True)
        singles = [np.abs(y - v)[ok].mean() for k, v in res.items() if k.startswith("seed") or k == "saved"]
        best = res[f"mean of saved + {len(S.files)} seeds"]
        d = pd.Series((np.abs(y - best) - np.abs(y - res["saved"]))[ok]).groupby(hh[ok]).mean()
        print(f"{sim}: single classifiers mean {np.mean(singles):.4f} (min {np.min(singles):.4f}, max {np.max(singles):.4f}); bagged {np.abs(y - best)[ok].mean():.4f}; vs saved: households better {int((d < 0).sum())} worse {int((d > 0).sum())}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["fit", "eval"], required=True)
    ap.add_argument("--sims", nargs="+", default=["fsep"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    (fit if a.what == "fit" else evaluate)(a)
