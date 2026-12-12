"""v16: indoor temperature with more boosting rounds in the two global tree components.

Found on 2026-11-27: the round counts of the tree components (2223 / 1800) were selected on September.  On winter rows
they are too small: partial-winter simulation "gap" (hidden February of the January joiners), MAE of the
0.75 tree + 0.25 NN blend 0.7059 at x1, 0.6984 at x2, 0.6951 at x3, 0.6934 at x4 (v16_t_rounds_scan.py).

The submitted recipe is rebuilt with the components refitted at --scale times the frozen rounds; nothing else changes
(features, parameters, per-household local models, neural net, blend weights, stage-2 specifications, floor):

  --what fit    refit both components for the test set, the blind simulation (fit April-September, predict Q1) and the
                three folds of the truncated-history simulation (Q1 rows of the held households)
  --what build  tree ensemble -> blend with the NN -> stage-2 correctors retrained on the new simulations
                  households with Q1 labels, November-December : + tree-ensemble corrector (v13_shift_stack.py)
                  households without,       November-December : + blend corrector (v14_t_blend_stack.py) and floor
                  October                                       : blend only
                With --scale 1 --check the frozen predictions must be reproduced and the base column matched exactly.

Output: results/optimization_v16/t/chain_x{scale}/..., and the candidate CSV given by --out.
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
from experiments.v13_shift_stack import COMP, FROZEN_LOCAL, HS, OUT, STAGE2, STAGE2_ROUNDS, T, anchor, local_features, stage2_frame, tree_ensemble  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402
from experiments.v14_t_blend_stack import NN, SEEDS, W_NN, floor, frame  # noqa: E402

RES = ROOT / "experiments/results/optimization_v16/t"
COMPONENTS = [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]
BASE = ROOT / "optimized/v15/submission_v15b_HF_oct_climate_s035.csv"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_all(a, train, test, xtr, xte, D):
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train[T].to_numpy(float)
    ok = ~np.isnan(y)
    fold, start = assignment(train)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    q1 = m <= 3
    pos = np.flatnonzero(q1)
    jobs = [("test", ok, None), ("blind", (m >= 4) & ok, q1)]
    jobs += [(f"trunc{k}", ok & ~((hfold == k) & (m < hstart)), q1 & (hfold == k)) for k in range(3)]
    for name, fit, pred in jobs:
        path = D / f"{name}.npz"
        if path.exists() or name not in a.jobs:
            continue
        out = {} if pred is None else {"pos": np.flatnonzero(pred)}
        for short, comp in COMPONENTS:
            spec = json.loads((COMP / f"{comp}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            Xp = xte.loc[:, spec["features"]] if pred is None else X[pred]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads),
                              lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(round(spec["rounds"] * a.scale)))
            out[short] = model.predict(Xp, num_threads=a.threads) + anchor(Xp, spec["anchor"])
            if pred is None:
                model.save_model(str(D / f"test_{short}.txt"))
            log(name, short, f"{time.time()-t0:.0f}s")
        np.savez(path, **out)
    if not all((D / f"trunc{k}.npz").exists() for k in range(3)):
        return
    # truncated folds -> one array on the Q1 rows of the 66 households (same row order as stage1_truncated_q1.npz)
    sp, tr = np.full(len(pos), np.nan), np.full(len(pos), np.nan)
    for k in range(3):
        z = np.load(D / f"trunc{k}.npz")
        at = np.searchsorted(pos, z["pos"])
        sp[at], tr[at] = z["sp"], z["tr"]
    assert not np.isnan(sp).any()
    np.savez(D / "trunc.npz", pos=pos, sp=sp, tr=tr)


def local_test(test, xte, train):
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
    return loc, avail


def build(a, train, test, xtr, xte, D):
    zt, zb, zr = np.load(D / "test.npz"), np.load(D / "blind.npz"), np.load(D / "trunc.npz")
    ob, ot = np.load(OUT / "stage1_blind_q1.npz"), np.load(OUT / "stage1_truncated_q1.npz")
    pos = ob["pos"]
    assert (zb["pos"] == pos).all() and (zr["pos"] == pos).all() and (ot["pos"] == pos).all()
    tB, tT = tree_ensemble(zb["sp"], zb["tr"], ob["local"], ob["avail"]), tree_ensemble(zr["sp"], zr["tr"], ot["local"], ot["avail"])
    tB0, tT0 = tree_ensemble(ob["sp"], ob["tr"], ob["local"], ob["avail"]), tree_ensemble(ot["sp"], ot["tr"], ot["local"], ot["avail"])
    nB, nT = np.load(NN / "blind_q1.npz")["pred"][:, 0].astype(float), np.load(NN / "trunc_q1.npz")["pred"][:, 0].astype(float)
    loc, avail = local_test(test, xte, train)
    tree_te = tree_ensemble(zt["sp"], zt["tr"], loc, avail)
    tree_te0, nn_te = np.load(OUT / "T_tree_ensemble_test.npy"), np.load(OUT / "T_nn_test.npy")
    if a.check:
        assert np.abs(tB - tB0).max() < 1e-9 and np.abs(tT - tT0).max() < 1e-9 and np.abs(tree_te - tree_te0).max() < 1e-9, "scale 1 does not reproduce the frozen tree ensemble"
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    hsp = Xq[HS].to_numpy(float)
    params = dict(STAGE2, num_threads=a.threads)
    report = {"scale": a.scale, "stage1": {}, "lhho": {}}
    for name, new, old, nn in (("blind", tB, tB0, nB), ("trunc", tT, tT0, nT)):
        report["stage1"][name] = {"tree_frozen": float(np.abs(y - old)[ok].mean()), "tree_new": float(np.abs(y - new)[ok].mean()),
                                  "blend_frozen": float(np.abs(y - ((1 - W_NN) * old + W_NN * nn))[ok].mean()), "blend_new": float(np.abs(y - ((1 - W_NN) * new + W_NN * nn))[ok].mean())}
    # leave-households-out, both correctors, frozen vs new stage 1 (same folds as the original scripts)
    folds = np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5)
    for tag, B, Tr in (("frozen", tB0, tT0), ("new", tB, tT)):
        DtB = stage2_frame(Xq, B)
        DB, bB = frame(Xq, B, nB)
        DT, bT = frame(Xq, Tr, nT)
        cv_tree, cvB, cvT = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for F in folds:
            te, tr = np.isin(hh, F), ~np.isin(hh, F) & ok
            g = lgb.train(params, lgb.Dataset(DtB[tr], (y - B)[tr]), num_boost_round=STAGE2_ROUNDS)
            cv_tree[te] = g.predict(DtB[te])
            g2 = lgb.train(params, lgb.Dataset(pd.concat([DB[tr], DT[tr]]), np.concatenate([(y - bB)[tr], (y - bT)[tr]])), num_boost_round=STAGE2_ROUNDS)
            cvB[te], cvT[te] = g2.predict(DB[te]), g2.predict(DT[te])
        report["lhho"][tag] = {"blind_blend_plus_tree_corrector": float(np.abs(y - (bB + cv_tree))[ok].mean()),
                               "blind_blend_corrector_floor": float(np.abs(y - floor(bB + cvB, hsp, 1.0))[ok].mean()),
                               "trunc_blend_corrector_floor": float(np.abs(y - floor(bT + cvT, hsp, 1.0))[ok].mean())}
    print(json.dumps(report, indent=1), flush=True)
    # final correctors
    g_tree_model = lgb.train(params, lgb.Dataset(stage2_frame(Xq, tB)[ok], (y - tB)[ok]), num_boost_round=STAGE2_ROUNDS)
    g_tree = g_tree_model.predict(stage2_frame(xte, tree_te))
    DB, bB = frame(Xq, tB, nB)
    DT, bT = frame(Xq, tT, nT)
    Dte, b_te = frame(xte, tree_te, nn_te)
    Dall, e = pd.concat([DB[ok], DT[ok]]), np.concatenate([(y - bB)[ok], (y - bT)[ok]])
    g_blend = np.zeros(len(test))
    for sd in SEEDS:
        g_blend += lgb.train(dict(params, seed=sd), lgb.Dataset(Dall, e), num_boost_round=STAGE2_ROUNDS).predict(Dte) / len(SEEDS)
    np.save(D / "g_tree_test.npy", g_tree)
    np.save(D / "g_blend_test.npy", g_blend)
    np.save(D / "tree_ensemble_test.npy", tree_te)
    has_q1 = np.load(OUT / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    hsp_te = test[HS].to_numpy(float)
    new_t = b_te.copy()
    s = has_q1 & (tm >= 11)
    new_t[s] += g_tree[s]
    s = ~has_q1 & (tm >= 11)
    new_t[s] = floor(b_te + g_blend, hsp_te, 1.0)[s]
    base = pd.read_csv(a.base, dtype=str)
    assert (base.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = base[T].astype(float).to_numpy()
    if a.check:
        assert np.abs(g_tree - np.load(OUT / "g_indoor_test.npy")).max() < 1e-9, "tree corrector not reproduced"
        print("check: max |new - base| =", float(np.abs(new_t - old).max()), " (the blend corrector uses the same seeds; expect ~1e-9)")
    sel = np.ones(len(test), dtype=bool) if a.households == "all" else (has_q1 if a.households == "q1" else ~has_q1)
    out_t = np.where(sel, new_t, old)
    report["test"] = {f"{'q1' if g else 'noq1'}_{k}": {"mean_old": float(old[(has_q1 == g) & (tm == k)].mean()), "mean_new": float(out_t[(has_q1 == g) & (tm == k)].mean()),
                                                        "mean_abs_change": float(np.abs(out_t - old)[(has_q1 == g) & (tm == k)].mean())} for g in (True, False) for k in (10, 11, 12)}
    report["moved_score_units"] = float(0.4 * np.abs(out_t - old).mean())
    print(json.dumps(report["test"], indent=1), "\nmoved score units", report["moved_score_units"])
    if a.out:
        base[T] = [repr(float(v)) for v in out_t]
        base.to_csv(a.out, index=False)
        Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))
    (D / f"report_{a.households}.json").write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["fit", "build"])
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default="")
    ap.add_argument("--households", choices=["all", "q1", "noq1"], default="all")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", nargs="+", default=["test", "blind", "trunc0", "trunc1", "trunc2"], help="which stage-1 fits to run")
    a = ap.parse_args()
    D = RES / f"chain_x{a.scale:g}"
    D.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    if "fit" in a.what:
        fit_all(a, train, test, xtr, xte, D)
    if "build" in a.what:
        build(a, train, test, xtr, xte, D)


if __name__ == "__main__":
    main()
