"""v20: October indoor temperature for all 200 households - variance reduction + a one-month-ahead corrector.

October is one month ahead of the last training month for every household, so "fit January-August, predict September"
(forward September, 272,544 rows, 200 households) is a faithful rehearsal - unlike the winter simulations, whose
temperature gains reached the Public board at one fifth.  The submitted October recipe is 0.75 tree ensemble + 0.25 ONE
neural net, no correction.  In forward September (T MAE 0.9114):

  * the neural net is very seed-dependent: single nets 0.989-1.015, mean of 5 nets 0.933 (= the tree ensemble 0.934);
    blend (1-w) trees + w mean-of-5 at w = 0.35: 0.9025 (households better 126, worse 74; every week of the month and
    every join-month group better); w = 0.45: 0.8997 but the last days of the month and the summer joiners turn;
  * the two tree models gain 0.4% from averaging three seeds (0.9339 -> 0.9299);
  * a small L1 GBM on the one-month-ahead error of the blend (the stage-2 model of v13/v14, 100 rounds), trained on
    OTHER households, removes another 1% (0.9025 -> 0.8932 full strength, 0.8946 half strength).

  --what trees : test-set refits of the two tree models with extra seeds (LightGBM only)
  --what eval  : the complete recipe in forward September, corrector leave-households-out
  --what build : October rows of --base get the new temperature; everything else is untouched
Neural predictions come from v16_nn_scan.py (--sims fsep test --configs ...; PyTorch, separate process).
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
from experiments.v13_shift_stack import COMP, OUT, STAGE2, T, anchor, stage2_frame, tree_ensemble  # noqa: E402

NN = ROOT / "experiments/results/optimization_v16/nn"
RES = ROOT / "experiments/results/optimization_v20"
TREES = [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]
G_SEEDS = (20261113, 20261126, 20261127)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def trees(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    y = train[T].to_numpy(float)
    fit = ~np.isnan(y)
    path = RES / "t_trees_test.npz"
    done = dict(np.load(path)) if path.exists() else {}
    for short, name in TREES:
        spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
        X, XT = xtr.loc[:, spec["features"]], xte.loc[:, spec["features"]]
        for seed in a.tree_seeds:
            key = f"{short}_{seed}"
            if key in done:
                continue
            t0 = time.time()
            params = dict(spec["parameters"], num_threads=a.threads, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
            model = lgb.train(params, lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]))
            done[key] = model.predict(XT, num_threads=a.threads) + anchor(XT, spec["anchor"])
            np.savez(path, **done)
            log("test refit", short, "seed", seed, f"{time.time()-t0:.0f}s")


def nn_fsep(cfg):
    return np.load(NN / f"fsep_{cfg}.npz")["pred"][:, 0].astype(float)


def nn_test(cfg, ids):
    if cfg == "base":
        return np.load(OUT / "T_nn_test.npy").astype(float)
    z = np.load(NN / f"test_{cfg}.npz")
    assert (z["ids"] == ids).all()
    return z["pred"][:, 0].astype(float)


def design(X, tree, nn, w):
    b = (1 - w) * tree + w * nn
    d = stage2_frame(X, b)
    d["nn_m_tree"] = nn - tree
    return d, b


def fsep_parts(a, train, xtr):
    s1 = np.load(OUT / "stage1_forward_sep.npz")
    pos = s1["pos"]
    sp, tr = [s1["sp"]], [s1["tr"]]
    if a.tree_seeds:
        z = np.load(RES / "t_seedbag_fsep.npz")
        sp += [z[f"sp_{s}"] for s in a.tree_seeds]
        tr += [z[f"tr_{s}"] for s in a.tree_seeds]
    tree = tree_ensemble(np.mean(sp, axis=0), np.mean(tr, axis=0), s1["local"], s1["avail"])
    nn = np.mean([nn_fsep(c) for c in a.nets], axis=0)
    return pos, tree, nn, tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"]), nn_fsep("base")


def evaluate(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    pos, tree, nn, tree0, nn0 = fsep_parts(a, train, xtr)
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    mae = lambda p, k=ok: float(np.abs(y - p)[k].mean())  # noqa: E731
    cur = 0.75 * tree0 + 0.25 * nn0
    D, b = design(Xq, tree, nn, a.w)
    params = dict(STAGE2, num_threads=a.threads)
    cv = np.zeros(len(y))
    for F in np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5):
        te, tr = np.isin(hh, F), ~np.isin(hh, F) & ok
        cv[te] = np.mean([lgb.train(dict(params, seed=s), lgb.Dataset(D[tr], (y - b)[tr]), num_boost_round=a.g_rounds).predict(D[te]) for s in G_SEEDS], axis=0)
    new = b + a.g_strength * cv
    print(f"forward September, nets {a.nets}, tree seeds {[20261008] + a.tree_seeds}, w = {a.w}, corrector {a.g_rounds} rounds x {a.g_strength}")
    print(f"  submitted October recipe {mae(cur):.4f} | new trees + nets {mae(b):.4f} | + corrector (leave-households-out) {mae(new):.4f}  [full strength {mae(b + cv):.4f}]")
    d = pd.Series((np.abs(y - new) - np.abs(y - cur))[ok]).groupby(hh[ok]).mean()
    print(f"  households better {int((d < 0).sum())}, worse {int((d > 0).sum())}; household-mean delta {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})")
    jm = pd.Series(hh).map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    wk = (train.timestamp.dt.day.to_numpy()[pos] - 1) // 7
    print("  by join month group:", {g: round(mae(new, ok & m) - mae(cur, ok & m), 4) for g, m in (("Jan-Mar", jm <= 3), ("Apr-May", (jm >= 4) & (jm <= 5)), ("Jun-Aug", jm >= 6))})
    print("  by week of September:", {int(k): round(mae(new, ok & (wk == k)) - mae(cur, ok & (wk == k)), 4) for k in range(5)})
    out_t = train.Outdoor_Temperature.to_numpy(float)[pos]
    print("  by outdoor temperature:", {f"{lo}-{hi}": round(mae(new, ok & (out_t >= lo) & (out_t < hi)) - mae(cur, ok & (out_t >= lo) & (out_t < hi)), 4) for lo, hi in ((0, 50), (50, 60), (60, 70), (70, 80), (80, 130))})


def build(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    # corrector: trained on every household of forward September, same recipe
    pos, tree_f, nn_f, _, _ = fsep_parts(a, train, xtr)
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    Df, bf = design(Xq, tree_f, nn_f, a.w)
    params = dict(STAGE2, num_threads=a.threads)
    models = [lgb.train(dict(params, seed=s), lgb.Dataset(Df[ok], (y - bf)[ok]), num_boost_round=a.g_rounds) for s in G_SEEDS]
    # test-set parts
    sub = pd.read_csv(a.base)
    assert (sub.id.to_numpy() == test.id.to_numpy()).all()
    octo = (test.timestamp.dt.month == 10).to_numpy()
    tree0 = np.load(OUT / "T_tree_ensemble_test.npy")
    nn0 = nn_test("base", test.id.to_numpy())
    old = sub[T].to_numpy(float)
    assert np.abs(old[octo] - (0.75 * tree0 + 0.25 * nn0)[octo]).max() < 1e-9, "the base file does not carry the submitted October recipe"
    sp0 = np.load(COMP / "indoor_temperature__global_strong_physical__noannual/predictions.npy")
    tr0 = np.load(COMP / "indoor_temperature__global_thermal_residual__noannual/predictions.npy")
    cnt = train.groupby("household_id")[T].count()
    avail = test.household_id.map(cnt).fillna(0).to_numpy() >= 672
    tree = tree0.copy()
    if a.tree_seeds:
        z = np.load(RES / "t_trees_test.npz")
        sp = np.mean([sp0] + [z[f"sp_{s}"] for s in a.tree_seeds], axis=0)
        tr = np.mean([tr0] + [z[f"tr_{s}"] for s in a.tree_seeds], axis=0)
        tree = tree0 + (1 - 0.1 * avail) * (0.25 * (sp - sp0) + 0.75 * (tr - tr0))          # the local models stay as they are
    nn = np.mean([nn_test(c, test.id.to_numpy()) for c in a.nets], axis=0)
    Dt, bt = design(xte, tree, nn, a.w)
    g = np.mean([m.predict(Dt[octo]) for m in models], axis=0)
    new = old.copy()
    new[octo] = bt[octo] + a.g_strength * g
    out = sub.copy()
    out[T] = new
    for c in ("cooling_energy", "heating_energy", "fan_energy"):
        assert (out[c].to_numpy() == sub[c].to_numpy()).all()
    assert np.isfinite(new).all() and (new[~octo] == old[~octo]).all()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    rep = {"base": str(a.base), "nets": a.nets, "tree_seeds": a.tree_seeds, "w": a.w, "g_rounds": a.g_rounds, "g_strength": a.g_strength,
           "october_rows": int(octo.sum()), "mean_abs_change_october": float(np.abs(new - old)[octo].mean()), "moved_score_units": float(0.4 * np.abs(new - old).mean()),
           "mean_change_october": float((new - old)[octo].mean()), "mean_abs_corrector": float(np.abs(a.g_strength * g).mean()),
           "mean_abs_change_trees": float(np.abs(tree - tree0)[octo].mean()), "mean_abs_change_nn": float(np.abs(nn - nn0)[octo].mean())}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["trees", "eval", "build"], required=True)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--nets", nargs="+", default=["base", "w512", "w512_nosin", "w512_s11", "w512_nosin_s11"])
    ap.add_argument("--tree-seeds", type=int, nargs="*", default=[11, 12])
    ap.add_argument("--w", type=float, default=0.35)
    ap.add_argument("--g-rounds", type=int, default=100)
    ap.add_argument("--g-strength", type=float, default=0.5)
    ap.add_argument("--base", default=str(ROOT / "optimized/v18/submission_v18a_F_timer_floor.csv"))
    ap.add_argument("--out", default=str(ROOT / "optimized/v20/submission_v20a_T_october.csv"))
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    {"trees": trees, "eval": evaluate, "build": build}[a.what](a)
