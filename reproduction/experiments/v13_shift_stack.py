"""v13 shift-simulation stacking for indoor temperature.

Observation: predictions lag toward the fitting season (Apr-Sep fit -> February: mean error -0.47;
Jan-Jul fit -> August: -0.30; Jan-Feb fit -> March: +0.28).  Q4 is forecast from a warm-season
dominated fit, and 134 of 200 test households have no first-quarter labels at all.

Method
  stage 1 (blind): refit the no-annual indoor-temperature tree ensemble (strong physical,
          thermal residual, local household models; frozen-v4 parameters and rounds) on April-
          September only and predict January-March for the 66 households that have Q1 labels.
          This reproduces the situation of a test household whose cold season was never seen.
  stage 2: a small L1 GBM learns the stage-1 error from weather / setpoint / thermal-state
          features and the stage-1 prediction itself (no household id), validated by
          leave-households-out.
  apply:  correction g(features, full-fit tree ensemble) is added to the current best indoor
          temperature for test households without Q1 labels (the condition that was simulated).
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
from experiments.global_search import thermal_anchor  # noqa: E402

T = "indoor_temperature"
O, HS, CS = "Outdoor_Temperature", "Indoor_HeatSetpoint", "Indoor_CoolSetpoint"
COMP = ROOT / "experiments/results/optimization_v13/components"
OUT = ROOT / "experiments/results/optimization_v13/shift_stack"
FROZEN_LOCAL = ROOT / "optimized/frozen_v4/test/models/indoor_temperature/local/1b67d7b30248"
LOCAL_PARAMS = dict(objective="regression_l1", metric="l1", learning_rate=.05, num_leaves=15, min_data_in_leaf=25,
                    feature_fraction=.9, lambda_l2=5, max_bin=63, verbosity=-1, num_threads=1, seed=20261008,
                    deterministic=True, force_col_wise=True)
STAGE2 = dict(objective="l1", learning_rate=0.03, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.8,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, verbose=-1, seed=20261113, deterministic=True,
              force_row_wise=True)
STAGE2_ROUNDS = 400
S2_BASE = [O, HS, CS, "hour", "heat_minus_outdoor", "Outdoor_Temperature_mean_48", "Outdoor_Temperature_mean_336",
           "thermal_tau72_gain10_state", "thermal_tau24_gain10_heatdemand", "Indoor_HeatSetpoint_stable_age",
           "Indoor_HeatSetpoint_change_3", "heat_minus_outdoor_mean_48"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def anchor(X, kind):
    return thermal_anchor(X) if kind == "thermal" else np.zeros(len(X))


def local_features():
    base = list(pd.read_pickle(ROOT / "experiments/cache/train_features.pkl").columns)
    return [c for c in base if c not in ["household_id", "year_sin", "year_cos"]]


def tree_ensemble(sp, tr, local, avail):
    w = 0.1 * avail
    return (1 - w) * (0.25 * sp + 0.75 * tr) + w * np.where(avail, local, 0.0)


def stage2_frame(X, p):
    d = X.loc[:, S2_BASE].copy()
    d["p"] = p
    d["p_m_hsp"] = p - X[HS].to_numpy()
    d["csp_m_p"] = X[CS].to_numpy() - p
    d["anchor_m_hsp"] = thermal_anchor(X) - X[HS].to_numpy()
    return d


def stage1_blind(args, train, xtr):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "stage1_blind_q1.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    m = train.timestamp.dt.month.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    fit, q1 = (m >= 4) & ok, (m <= 3)
    out = {"pos": np.flatnonzero(q1)}
    for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
        spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
        feats, cats = spec["features"], spec["categorical_features"]
        X = xtr.loc[:, feats]
        t0 = time.time()
        model = lgb.train(dict(spec["parameters"], num_threads=args.threads),
                          lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=cats),
                          num_boost_round=int(spec["rounds"]))
        out[short] = model.predict(X[q1], num_threads=args.threads) + anchor(X[q1], spec["anchor"])
        log("blind", short, f"{time.time()-t0:.0f}s")
    feats = local_features()
    cats = ["schedule_code", "schedule_kind"]
    hh = train.household_id.to_numpy()
    loc, avail = np.zeros(q1.sum()), np.zeros(q1.sum(), dtype=bool)
    q1_hh = hh[q1]
    for h in np.unique(q1_hh):
        sel = fit & (hh == h)
        if sel.sum() < 672:
            continue
        model = lgb.train(LOCAL_PARAMS, lgb.Dataset(xtr.loc[sel, feats], y[sel], categorical_feature=cats), num_boost_round=220)
        idx = q1_hh == h
        loc[idx] = model.predict(xtr.loc[q1].loc[idx, feats], num_threads=1)
        avail[idx] = True
    out["local"], out["avail"] = loc, avail
    log("blind local households", int(len(np.unique(q1_hh[avail]))), "of", len(np.unique(q1_hh)))
    np.savez(path, **out)
    return out


def full_tree_ensemble(test, xte, train):
    sp = np.load(COMP / "indoor_temperature__global_strong_physical__noannual/predictions.npy")
    tr = np.load(COMP / "indoor_temperature__global_thermal_residual__noannual/predictions.npy")
    feats = local_features()
    loc, avail = np.zeros(len(test)), np.zeros(len(test), dtype=bool)
    for h, idx in test.groupby("household_id").indices.items():
        f = FROZEN_LOCAL / f"{h}.txt"
        if f.exists():
            loc[idx] = lgb.Booster(model_file=str(f)).predict(xte.iloc[idx][feats], num_threads=1)
            avail[idx] = True
        elif (FROZEN_LOCAL / f"{h}.json").exists():
            loc[idx] = json.loads((FROZEN_LOCAL / f"{h}.json").read_text())["constant"]
            avail[idx] = True
    cnt = train.groupby("household_id")[T].count()
    assert (avail == (test.household_id.map(cnt).fillna(0).to_numpy() >= 672)).all()
    return tree_ensemble(sp, tr, loc, avail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v13/submission_v13_T_noannual_ensemble.csv"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    s1 = stage1_blind(args, train, xtr)
    pos = s1["pos"]
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    p_blind = tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"])
    D = stage2_frame(Xq, p_blind)
    hh = train.household_id.to_numpy()[pos]
    mon = train.timestamp.dt.month.to_numpy()[pos]
    e = y - p_blind
    params = dict(STAGE2, num_threads=args.threads)
    # leave-households-out check with the real pipeline as stage 1
    cv = np.zeros(len(D))
    folds = np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5)
    for B in folds:
        te_ = np.isin(hh, B)
        g = lgb.train(params, lgb.Dataset(D[~te_ & ok], e[~te_ & ok]), num_boost_round=STAGE2_ROUNDS)
        cv[te_] = g.predict(D[te_])
    report = {"stage1_blind_mae": float(np.abs(e[ok]).mean()), "stage1_blind_mean_error": float(e[ok].mean()),
              "stage2_lhho_mae": float(np.abs(e - cv)[ok].mean()),
              "by_month": {int(k): {"stage1": float(np.abs(e[ok & (mon == k)]).mean()),
                                     "stage2": float(np.abs((e - cv)[ok & (mon == k)]).mean())} for k in [1, 2, 3]}}
    log(json.dumps(report))
    model = lgb.train(params, lgb.Dataset(D[ok], e[ok]), num_boost_round=STAGE2_ROUNDS)
    model.save_model(str(OUT / "stage2_indoor.txt"))
    p_full = full_tree_ensemble(test, xte, train)
    g = model.predict(stage2_frame(xte, p_full))
    has_q1 = test.household_id.isin(np.unique(hh)).to_numpy()
    base = pd.read_csv(args.base)
    assert (base.id.to_numpy() == test.id.to_numpy()).all()
    tm = test.timestamp.dt.month.to_numpy()
    report["test_correction"] = {"households_without_q1": int(test.loc[~has_q1, "household_id"].nunique()),
                                 "mean_g_by_month_noq1": {int(k): float(g[(tm == k) & ~has_q1].mean()) for k in [10, 11, 12]},
                                 "mean_g_by_month_q1": {int(k): float(g[(tm == k) & has_q1].mean()) for k in [10, 11, 12]},
                                 "mean_abs_g_noq1": float(np.abs(g[~has_q1]).mean())}
    log(json.dumps(report["test_correction"]))
    np.save(OUT / "g_indoor_test.npy", g)
    np.save(OUT / "has_q1_test.npy", has_q1)
    np.save(OUT / "T_shift_noq1.npy", base[T].to_numpy() + np.where(has_q1, 0.0, g))
    np.save(OUT / "T_shift_all.npy", base[T].to_numpy() + g)
    np.save(OUT / "test_ids.npy", test.id.to_numpy())
    (OUT / "indoor_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
