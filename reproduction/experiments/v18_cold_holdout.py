"""v18: how do the models behave BELOW the coldest outdoor temperature they were fitted on?

December of the test set contains a cold spell far outside the training range (outdoor < 16F: 1,031 training rows vs
26,644 test rows; < 0F: 0 vs 6,462; minimum 2F vs -17F).  No simulation used so far contains such rows, so the
behaviour of the tree models there has never been measured.  Here it is measured inside the training data:

    cold hold-out: every labelled row with Outdoor_Temperature < EDGE is removed from the fit (all households) and
    predicted afterwards -> rows up to (EDGE - 2)F below the coldest fitted temperature.

--target heating : frozen heating hurdle + heat-setpoint leads (v16_heat_stage1_lead.py), rounds --clf-rounds / --q-scale
--target fan     : legacy fan hurdle only (quick check of the fan's own extrapolation; the full fan pipeline is not replayed)
--target T       : frozen "sp" T tree (quick check)
Variants (--variants):
    base     : the specification as submitted
    lintree  : LightGBM linear_tree=True (leaf-wise linear models extrapolate along the features)
    logbase  : positive quantiles fitted on log(y) with offset log(heat setpoint - outdoor) (multiplicative physics),
               classifier with a logistic offset in the same variable
Output: results/optimization_v18/cold/{target}_e{edge}_{variant}{tag}.npz (pos, prob, q | pred)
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
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

FROZEN_H = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v18/cold"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def offset_dt(train):
    """Indoor-outdoor driving difference used by the multiplicative offset (floored so the log exists)."""
    return np.maximum(train.Indoor_HeatSetpoint.to_numpy(float) - train.Outdoor_Temperature.to_numpy(float), 5.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="heating")
    ap.add_argument("--edges", nargs="+", type=float, default=[30.0])
    ap.add_argument("--variants", nargs="+", default=["base"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--clf-rounds", type=int, default=0)
    ap.add_argument("--q-scale", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN_H / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    X = pd.concat([xtr.loc[:, spec["features"]], lead_features(train)[HSP_LEADS]], axis=1)
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    out_t = train.Outdoor_Temperature.to_numpy(float)
    ldt = np.log(offset_dt(train))

    for edge in a.edges:
        cold = ok & (out_t < edge)
        fit = ok & ~cold
        pos = np.flatnonzero(cold)
        Xp = X.iloc[pos]
        fp = fit & (np.nan_to_num(y) > 0)
        log(f"edge {edge}: fit {fit.sum()} rows (positive {fp.sum()}), held-out cold rows {len(pos)}, households {train.household_id.iloc[pos].nunique()}")
        for v in a.variants:
            path = RES / f"heating_e{int(edge)}_{v}{a.tag}.npz"
            if path.exists():
                continue
            t0 = time.time()
            p2 = dict(params, linear_tree=True, linear_lambda=1.0) if v == "lintree" else dict(params)
            n_clf = a.clf_rounds or int(spec["rounds"]["classifier"])
            if v == "logbase":
                # logistic offset: one-variable logistic regression on log dT (Newton steps), then trees on top
                z = ldt[fit]; t = (y[fit] > 0).astype(float)
                b0, b1 = 0.0, 0.0
                for _ in range(30):
                    eta = b0 + b1 * z; p = 1 / (1 + np.exp(-eta)); w = p * (1 - p) + 1e-9
                    g0, g1 = (t - p).sum(), ((t - p) * z).sum()
                    h00, h01, h11 = w.sum(), (w * z).sum(), (w * z * z).sum()
                    det = h00 * h11 - h01 * h01
                    b0 += (h11 * g0 - h01 * g1) / det; b1 += (h00 * g1 - h01 * g0) / det
                log(f"  logistic offset: logit = {b0:.3f} + {b1:.3f} * log dT")
                ds = lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats, init_score=b0 + b1 * ldt[fit])
                clf = lgb.train(dict(p2, objective="binary"), ds, num_boost_round=n_clf)
                raw = clf.predict(Xp, num_threads=a.threads, raw_score=True) + b0 + b1 * ldt[pos]
                prob = 1 / (1 + np.exp(-raw))
            else:
                clf = lgb.train(dict(p2, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=n_clf)
                prob = clf.predict(Xp, num_threads=a.threads)
            q = np.zeros((len(pos), len(levels)))
            for j, al in enumerate(levels):
                n_q = int(round(spec["rounds"][str(al)] * a.q_scale))
                if v == "logbase":
                    # quantiles are equivariant under log: fit log(y) with offset log dT, exponentiate the prediction
                    c = float(np.quantile(np.log(y[fp]) - ldt[fp], al))
                    ds = lgb.Dataset(X[fp], np.log(y[fp]), categorical_feature=cats, init_score=c + ldt[fp])
                    mq = lgb.train(dict(p2, objective="quantile", alpha=al), ds, num_boost_round=n_q)
                    q[:, j] = np.exp(mq.predict(Xp, num_threads=a.threads) + c + ldt[pos])
                else:
                    mq = lgb.train(dict(p2, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=n_q)
                    q[:, j] = mq.predict(Xp, num_threads=a.threads)
            np.savez(path, pos=pos, prob=prob, q=q, levels=np.array(levels))
            pred = mixture_median(prob, q, levels)
            log(f"  {v}: {time.time()-t0:.0f}s  MAE {np.abs(y[pos]-pred).mean():.4f}  mean pred {pred.mean():.3f} truth {y[pos].mean():.3f}")


if __name__ == "__main__":
    main()
