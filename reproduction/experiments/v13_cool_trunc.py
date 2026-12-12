"""v13: shoulder-season simulation and occurrence recalibration for the cooling hurdle.

Test months (October-December) follow the cooling season; 89 households joined in June or later and
never showed a shoulder or cold month in the fit.  Simulation: the households that have April data
are split in three folds; the held households lose every row before June, the year_cos-only cooling
hurdle (same parameters and rounds) is refitted, and their January-May rows are predicted.  Stage 2
is a small binary GBM (no household id) on the simulated occurrence, validated leave-households-out;
positive quantiles are unchanged and the prediction stays the mixture median.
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
from experiments.v13_shift_stack import STAGE2, OUT  # noqa: E402

COMP = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
TARGET = "cooling_energy"
S2 = ["Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint", "hour", "outdoor_minus_cool", "Outdoor_Temperature_mean_48",
      "Outdoor_Temperature_mean_336", "outdoor_mean_48_minus_cool", "outdoor_mean_336_minus_cool", "thermal_tau24_gain10_cooldemand",
      "thermal_tau72_gain10_cooldemand", "Indoor_CoolSetpoint_stable_age", "Indoor_CoolSetpoint_change_3"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def frame(X, p, q):
    d = X.loc[:, S2].copy()
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    d["s_prob"], d["s_logit"] = p, np.log(pc / (1 - pc))
    for j in range(q.shape[1]):
        d[f"s_q{j}"] = q[:, j]
    return d


def quant(v):
    return np.round(np.clip(v, 0, 60) * 4) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    spec = json.loads((COMP / "spec.json").read_text())
    feats, cats, levels = spec["features"], spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y_all = train[TARGET].to_numpy(float)
    ok_all = ~np.isnan(y_all)
    early = np.unique(hh[m <= 4])
    perm = np.random.RandomState(20261117).permutation(early)
    fold = {int(h): i % 3 for i, h in enumerate(perm)}
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    ev = (m <= 5) & (hfold >= 0)
    pos = np.flatnonzero(ev)
    path = OUT / "stage1_truncated_shoulder_cooling_energy.npz"
    if path.exists():
        z = np.load(path)
        prob, q = z["prob"], z["q"]
    else:
        X = xtr.loc[:, feats]
        prob, q = np.zeros(len(pos)), np.zeros((len(pos), len(levels)))
        for k in range(3):
            held = hfold == k
            fit = ok_all & ~(held & (m < 6))
            idx = np.flatnonzero(ev & held)
            w = np.searchsorted(pos, idx)
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y_all[fit] > 0).astype(int), categorical_feature=cats),
                            num_boost_round=int(spec["rounds"]["classifier"]))
            prob[w] = clf.predict(X.iloc[idx], num_threads=a.threads)
            fp = fit & (np.nan_to_num(y_all) > 0)
            for j, alpha in enumerate(levels):
                mq = lgb.train(dict(params, objective="quantile", alpha=alpha), lgb.Dataset(X[fp], y_all[fp], categorical_feature=cats),
                               num_boost_round=int(spec["rounds"][str(alpha)]))
                q[w, j] = mq.predict(X.iloc[idx], num_threads=a.threads)
            log("fold", k, f"{time.time()-t0:.0f}s")
        np.savez(path, prob=prob, q=q, pos=pos)
    y = y_all[pos]
    ok = ~np.isnan(y)
    h, mon = hh[pos], m[pos]
    D = frame(xtr.iloc[pos], prob, q)
    pb = dict(STAGE2, objective="binary", num_threads=a.threads)
    rounds = 300
    cv = np.zeros(len(D))
    for sd in (1, 2):
        for B in np.array_split(np.random.RandomState(sd).permutation(np.unique(h)), 5):
            te_ = np.isin(h, B)
            g = lgb.train(pb, lgb.Dataset(D[~te_ & ok], (y[~te_ & ok] > 0).astype(int)), num_boost_round=rounds)
            cv[te_] += g.predict(D[te_]) / 2
    s1 = np.abs(y - quant(np.maximum(mixture_median(prob, q, levels), 0)))
    s2 = np.abs(y - quant(np.maximum(mixture_median(cv, q, levels), 0)))
    report = {"stage1_mae": float(s1[ok].mean()), "stage2_lhho_mae": float(s2[ok].mean()),
              "by_month": {int(k): {"stage1": float(s1[ok & (mon == k)].mean()), "stage2": float(s2[ok & (mon == k)].mean()),
                                    "rate": float((y[ok & (mon == k)] > 0).mean()), "p1": float(prob[ok & (mon == k)].mean()),
                                    "p2": float(cv[ok & (mon == k)].mean())} for k in range(1, 6)}}
    log(json.dumps(report))
    model = lgb.train(pb, lgb.Dataset(D[ok], (y[ok] > 0).astype(int)), num_boost_round=rounds)
    model.save_model(str(OUT / "stage2_recal_cooling_energy.txt"))
    pf, qf = np.load(COMP / "probability.npy"), np.load(COMP / "quantiles.npy")
    p_new = model.predict(frame(xte, pf, qf))
    tm = test.timestamp.dt.month.to_numpy()
    old = np.maximum(mixture_median(pf, qf, levels), 0)
    new = np.maximum(mixture_median(p_new, qf, levels), 0)
    report["test"] = {int(k): {"p_full": float(pf[tm == k].mean()), "p_recal": float(p_new[tm == k].mean()),
                               "tree_old": float(old[tm == k].mean()), "tree_new": float(new[tm == k].mean())} for k in (10, 11, 12)}
    log(json.dumps(report["test"]))
    np.save(OUT / "p_recal_cooling_energy_test.npy", p_new)
    np.save(OUT / "cooling_tree_recal_test.npy", new)
    (OUT / "cooling_energy_recal_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
