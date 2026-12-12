"""v13 shift-simulation stacking, faithful version ("truncated history").

v13_shift_stack.py simulated the missing cold season by refitting on April-September only: every
simulated household kept six warm months and nobody's winter was visible.  The real test condition
is different: the full fit sees the 66 early households' winter, and the 134 later households
joined between April and September, so their own history is 6, 5, ..., 1 months long.

Here the 66 early households are split into three folds.  In each fold the held households are
truncated to "joined in month s" (s cycles through 4..9: all rows before month s are removed from
the fit), everything else stays, and the truncated households' January-March rows are predicted.
Stage 2 learns the stage-1 error with two extra inputs: months of own history and the number of
own cool (<55F) rows in the fit.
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
from experiments.v13_shift_stack import (COMP, LOCAL_PARAMS, OUT, STAGE2, STAGE2_ROUNDS, T, O, anchor, full_tree_ensemble,  # noqa: E402
                                         local_features, stage2_frame, tree_ensemble)

NAMES = [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def assignment(train):
    m = train.timestamp.dt.month.to_numpy()
    early = np.array(sorted(train.household_id.to_numpy()[m <= 3].tolist()))
    early = np.unique(early)
    perm = np.random.RandomState(20261113).permutation(early)
    fold = {int(h): i % 3 for i, h in enumerate(perm)}
    start = {int(h): 4 + (i // 3) % 6 for i, h in enumerate(perm)}  # 4..9, balanced inside each fold
    return fold, start


def simulate(args, train, xtr):
    path = OUT / "stage1_truncated_q1.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    q1 = (m <= 3) & (hfold >= 0)
    pos = np.flatnonzero(q1)
    out = {"pos": pos, "sp": np.zeros(len(pos)), "tr": np.zeros(len(pos)), "local": np.zeros(len(pos)),
           "avail": np.zeros(len(pos), dtype=bool), "start": hstart[pos]}
    lf, lcats = local_features(), ["schedule_code", "schedule_kind"]
    for k in range(3):
        held = hfold == k
        dropped = held & (m < hstart)
        fit = ok & ~dropped
        ev = q1 & held
        idx = np.flatnonzero(ev)
        where = np.searchsorted(pos, idx)
        for short, name in NAMES:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=args.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]),
                              num_boost_round=int(spec["rounds"]))
            out[short][where] = model.predict(X.iloc[idx], num_threads=args.threads) + anchor(X.iloc[idx], spec["anchor"])
            log("fold", k, short, f"{time.time()-t0:.0f}s", "fit rows", int(fit.sum()), "eval rows", len(idx))
        for h in np.unique(hh[ev]):
            sel = fit & (hh == h)
            if sel.sum() < 672:
                continue
            model = lgb.train(LOCAL_PARAMS, lgb.Dataset(xtr.loc[sel, lf], y[sel], categorical_feature=lcats), num_boost_round=220)
            ih = idx[hh[idx] == h]
            w = np.searchsorted(pos, ih)
            out["local"][w] = model.predict(xtr.iloc[ih][lf], num_threads=1)
            out["avail"][w] = True
        np.savez(OUT / f"stage1_truncated_partial{k}.npz", **out)
    np.savez(path, **out)
    return out


def depth_features(train, households, start_month):
    """months of own history and own cool-row count, given each row's household and its (simulated) first month."""
    m = train.timestamp.dt.month.to_numpy()
    cool = (train[O].to_numpy() < 55)
    tab = pd.DataFrame({"h": train.household_id.to_numpy(), "m": m, "c": cool}).groupby(["h", "m"]).c.sum().unstack(fill_value=0)
    months = np.arange(1, 10)
    cum = {int(h): np.array([tab.loc[h, [mm for mm in months if mm >= s and mm in tab.columns]].sum() for s in months]) for h in tab.index}
    cool_n = np.array([cum[int(h)][int(s) - 1] for h, s in zip(households, start_month)])
    return np.minimum(10 - np.asarray(start_month), 6).astype(float), np.log1p(cool_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v13/submission_v13_T_noannual_ensemble.csv"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    s1 = simulate(args, train, xtr)
    pos = s1["pos"]
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    mon = train.timestamp.dt.month.to_numpy()[pos]
    p = tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"])
    e = y - p
    own, cool = depth_features(train, hh, s1["start"])
    params = dict(STAGE2, num_threads=args.threads)

    def frame(X, pred, own_m, cool_n, depth):
        d = stage2_frame(X, pred)
        if depth:
            d["own_months"], d["own_cool_rows"] = own_m, cool_n
        return d

    report = {"stage1_truncated_mae": float(np.abs(e[ok]).mean()), "stage1_mean_error": float(e[ok].mean()),
              "stage1_by_start_month": {int(s): {"mae": float(np.abs(e[ok & (s1["start"] == s)]).mean()), "mean_error": float(e[ok & (s1["start"] == s)].mean())}
                                        for s in range(4, 10)}}
    for depth in [False, True]:
        D = frame(Xq, p, own, cool, depth)
        cv = np.zeros(len(D))
        for sd in (1, 2):
            for B in np.array_split(np.random.RandomState(sd).permutation(np.unique(hh)), 5):
                te_ = np.isin(hh, B)
                g = lgb.train(params, lgb.Dataset(D[~te_ & ok], e[~te_ & ok]), num_boost_round=STAGE2_ROUNDS)
                cv[te_] += g.predict(D[te_]) / 2
        r = np.abs(e - cv)
        report[f"stage2_lhho_depth{int(depth)}"] = {"mae": float(r[ok].mean()), "by_month": {int(k): float(r[ok & (mon == k)].mean()) for k in [1, 2, 3]},
                                                     "by_start_month": {int(s): float(r[ok & (s1["start"] == s)].mean()) for s in range(4, 10)}}
    log(json.dumps(report))
    D = frame(Xq, p, own, cool, True)
    model = lgb.train(params, lgb.Dataset(D[ok], e[ok]), num_boost_round=STAGE2_ROUNDS)
    model.save_model(str(OUT / "stage2_indoor_truncated.txt"))
    first = train.groupby("household_id").timestamp.min().dt.month
    t_start = test.household_id.map(first).to_numpy()
    own_t, cool_t = depth_features(train, test.household_id.to_numpy(), np.maximum(t_start, 1))
    own_t = np.minimum(10 - t_start, 6).astype(float)
    p_full = full_tree_ensemble(test, xte, train)
    g = model.predict(frame(xte, p_full, own_t, cool_t, True))
    base = pd.read_csv(args.base)
    assert (base.id.to_numpy() == test.id.to_numpy()).all()
    tm = test.timestamp.dt.month.to_numpy()
    g_old = np.load(OUT / "g_indoor_test.npy")
    report["test"] = {"mean_g_by_join_month": {int(j): float(g[t_start == j].mean()) for j in range(1, 10)},
                      "mean_old_g_by_join_month": {int(j): float(g_old[t_start == j].mean()) for j in range(1, 10)},
                      "mean_g_by_month": {int(k): float(g[tm == k].mean()) for k in [10, 11, 12]}, "corr_with_old_g": float(np.corrcoef(g, g_old)[0, 1])}
    log(json.dumps(report["test"]))
    np.save(OUT / "g2_indoor_test.npy", g)
    np.save(OUT / "T_shift2_all.npy", base[T].to_numpy() + g)
    (OUT / "indoor_truncated_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
