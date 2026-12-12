"""Retrain frozen-v4 LightGBM components WITHOUT year_sin/cos, identical parameters and rounds.

Public evidence (2026-11-12): a 50/50 blend of S11 indoor temperature with a single tree model
scored 1.61735 with annual features and 1.61165 without; the annual coordinates of Q4 lie in a
season quadrant never seen during fitting.

For indoor temperature the S11 column is reconstructed exactly as a delta on the frozen recipe:
    T_new = T_S11 + 0.75 * (1 - 0.1*local) * [0.25*(SP' - SP) + 0.75*(TR' - TR)]
(0.75 = 1 - NN weight; local = household has a local model; SP/TR = saved full-data component
predictions). NN and local models are unchanged.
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
from experiments.global_search import thermal_anchor  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"
OUT = ROOT / "experiments/results/optimization_v13/components"
ANNUAL = ["year_sin", "year_cos"]  # overridden by --drop
SUFFIX = "noannual"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def anchor(X, kind):
    if kind == "thermal":
        return thermal_anchor(X)
    if kind == "midpoint":
        return ((X.Indoor_CoolSetpoint + X.Indoor_HeatSetpoint) / 2).fillna(72).to_numpy()
    return np.zeros(len(X))


def retrain(target, component, threads, xtr, xte, train):
    spec = json.loads((FROZEN / target / component / "manifest.json").read_text())["spec"]
    feats = [c for c in spec["features"] if c not in ANNUAL]
    cats = [c for c in spec["categorical_features"] if c in feats]
    params = dict(spec["parameters"], num_threads=threads)
    out = OUT / f"{component}__{SUFFIX}"
    out.mkdir(parents=True, exist_ok=True)
    y = train[target].to_numpy(dtype=float)
    ok = ~np.isnan(y)
    X, XT = xtr.loc[:, feats], xte.loc[:, feats]
    t0 = time.time()
    if spec["kind"] == "lgb":
        lab = y[ok] - anchor(X.loc[ok], spec["anchor"])
        model = lgb.train(params, lgb.Dataset(X.loc[ok], lab, categorical_feature=cats), num_boost_round=int(spec["rounds"]))
        model.save_model(str(out / "model.txt"))
        pred = model.predict(XT, num_threads=threads) + anchor(XT, spec["anchor"])
    else:  # hurdle
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X.loc[ok], (y[ok] > 0).astype(int), categorical_feature=cats),
                        num_boost_round=int(spec["rounds"]["classifier"]))
        clf.save_model(str(out / "classifier.txt"))
        prob = clf.predict(XT, num_threads=threads)
        pos = ok & (np.nan_to_num(y) > 0)
        qs = []
        for alpha in spec["levels"]:
            mq = lgb.train(dict(params, objective="quantile", alpha=alpha), lgb.Dataset(X.loc[pos], y[pos], categorical_feature=cats),
                           num_boost_round=int(spec["rounds"][str(alpha)]))
            mq.save_model(str(out / f"q{alpha}.txt"))
            qs.append(mq.predict(XT, num_threads=threads))
        q = np.column_stack(qs)
        np.save(out / "probability.npy", prob)
        np.save(out / "quantiles.npy", q)
        pred = np.maximum(mixture_median(prob, q, spec["levels"]), 0)
    np.save(out / "predictions.npy", pred)
    (out / "spec.json").write_text(json.dumps(dict(spec, features=feats, categorical_features=cats, derived_from=component), indent=1))
    old = np.load(FROZEN / target / component / "predictions.npy")
    log(component, f"{time.time()-t0:.0f}s", "mean old/new", round(float(old.mean()), 4), round(float(pred.mean()), 4),
        "mean|diff|", round(float(np.abs(pred - old).mean()), 4))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", nargs="+", required=True, help="target/component")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--drop", nargs="+", default=["year_sin", "year_cos"])
    ap.add_argument("--suffix", default="noannual")
    a = ap.parse_args()
    global ANNUAL, SUFFIX
    ANNUAL, SUFFIX = a.drop, a.suffix
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr = load_features("train", "thermal")
    xte = load_features("test", "thermal")
    ids = np.load(FROZEN / "indoor_temperature/indoor_temperature__global_thermal_residual/prediction_ids.npy")
    assert (ids == test.id.to_numpy()).all()
    for tc in a.components:
        target, component = tc.split("/")
        retrain(target, component, a.threads, xtr, xte, train)


if __name__ == "__main__":
    main()
