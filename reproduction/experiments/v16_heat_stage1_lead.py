"""v16: heating hurdle (frozen specification) refitted with the future heat-setpoint features of v16_lead_features.py.

Every fit uses the frozen parameters, rounds and feature list of heating_energy__hurdle_thermal_noannual plus the
eight heat-setpoint lead features; nothing else changes.  One fit per simulation, same row definitions as the
scripts that produced the lead-free versions:

  --what partial : partial-winter simulations gap / s2 / s3 (v14_heat_partial_winter.py; households WITH winter labels)
  --what blind   : fit April-September, predict January-March            (v13_shift_stack_energy.py)
  --what sep     : fit January-August, predict September                 (v13_forward_sep.py)
  --what test    : fit all labelled rows, predict the test set; models saved
(the truncated-history simulation is v16_heat_trunc_lead.py)
--clf-rounds / --q-scale change the round counts (the frozen ones were selected on April, see v16_heat_rounds_scan.py).
Output: results/optimization_v16/heat/{partial,blind,sep}_lead{tag}.npz, test_lead{tag}.npz, models/*.txt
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
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v16/heat"
PARTIAL = {"gap": ((1,), (2,)), "s2": ((1,), (1,)), "s3": ((1, 2), (1, 2))}  # (join months of simulated households, hidden months)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["partial", "blind", "sep", "test"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--clf-rounds", type=int, default=0, help="classifier rounds (0 = frozen 580, selected on April)")
    ap.add_argument("--q-scale", type=float, default=1.0, help="multiplier of the frozen quantile rounds (91 / 299 / 538)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", nargs="*", default=[], help="further columns of the thermal feature frame, e.g. year_cos (the frozen hurdle has no annual feature)")
    a = ap.parse_args()
    (RES / "models").mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    X = pd.concat([xtr.loc[:, spec["features"] + a.extra], lead_features(train)[HSP_LEADS]], axis=1)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)

    def fit_predict(fit, Xpred, save=None):
        t0 = time.time()
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=a.clf_rounds or int(spec["rounds"]["classifier"]))
        prob = clf.predict(Xpred, num_threads=a.threads)
        fp = fit & (np.nan_to_num(y) > 0)
        q = np.zeros((len(Xpred), len(levels)))
        if save:
            clf.save_model(str(RES / "models" / f"{save}_classifier.txt"))
        for j, al in enumerate(levels):
            mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=int(round(spec["rounds"][str(al)] * a.q_scale)))
            q[:, j] = mq.predict(Xpred, num_threads=a.threads)
            if save:
                mq.save_model(str(RES / "models" / f"{save}_q{al}.txt"))
        log("fit", int(fit.sum()), "rows ->", len(Xpred), f"{time.time()-t0:.0f}s")
        return prob, q

    if "partial" in a.what:
        join = train.groupby("household_id").timestamp.min().dt.month
        out = {}
        for name, (joins, hidden) in PARTIAL.items():
            members = np.array(sorted(join.index[join.isin(joins)]))
            perm = np.random.RandomState(20261126).permutation(members)
            fold = {int(h): i % 3 for i, h in enumerate(perm)}
            hfold = np.array([fold.get(int(h), -1) for h in hh])
            target_rows = (hfold >= 0) & np.isin(m, hidden)
            pos = np.flatnonzero(target_rows)
            prob, q = np.zeros(len(pos)), np.zeros((len(pos), len(levels)))
            for k in range(3):
                hide = target_rows & (hfold == k)
                idx = np.flatnonzero(hide)
                w = np.searchsorted(pos, idx)
                prob[w], q[w] = fit_predict(ok & ~hide, X.iloc[idx])
            out[f"{name}_pos"], out[f"{name}_prob"], out[f"{name}_q"] = pos, prob, q
            np.savez(RES / f"partial_lead{a.tag}.npz", **out)
            log("partial", name, "done")
    if "blind" in a.what:
        q1 = m <= 3
        prob, q = fit_predict((m >= 4) & ok, X[q1])
        np.savez(RES / f"blind_lead{a.tag}.npz", prob=prob, q=q, pos=np.flatnonzero(q1))
    if "sep" in a.what:
        ev = m == 9
        prob, q = fit_predict((m <= 8) & ok, X[ev])
        np.savez(RES / f"sep_lead{a.tag}.npz", prob=prob, q=q, pos=np.flatnonzero(ev))
    if "test" in a.what:
        test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
        xte = load_features("test", "thermal")
        Xte = pd.concat([xte.loc[:, spec["features"] + a.extra], lead_features(test)[HSP_LEADS]], axis=1)
        assert list(Xte.columns) == list(X.columns)
        prob, q = fit_predict(ok, Xte, save="test" + a.tag)
        np.savez(RES / f"test_lead{a.tag}.npz", prob=prob, q=q, ids=test.id.to_numpy())


if __name__ == "__main__":
    main()
