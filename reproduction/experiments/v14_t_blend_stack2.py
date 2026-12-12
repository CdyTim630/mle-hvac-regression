"""v14b: one indoor-temperature corrector for October-December (replaces "no correction in October").

v13 switched the stage-2 correction off in October because the corrector, learned from hidden
January-March rows only, hurt there on Public.  The extended truncated simulation
(experiments/v14_t_trunc_ext.py) reproduces that: on hidden May rows the January-March corrector
raises the MAE (0.989 -> 1.03), while it still helps on the cold rows inside April/May.  The fix is
to show the corrector mild weather too.

  stage 1 : b = 0.75 tree ensemble + 0.25 NN (NN = mean of the seeds given by --nn-seeds)
  stage 2 : v13 small L1 GBM on the error of b; inputs = v13 stage-2 inputs + (NN - tree);
            training rows = blind simulation (Q1) + truncated simulation, hidden months January-May
  floor   : T >= heat setpoint - 1 F, only when the heating season is active
            (heat setpoint - 24 h mean outdoor temperature >= 15 F)
  apply   : households without Q1 labels, all of October-December.
            Households with Q1 labels keep the v13 recipe (tree corrector, none in October); with
            --nn-seeds their 25% NN part is replaced by the seed mean as well.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import load_features  # noqa: E402
from experiments.v13_shift_stack import HS, OUT, STAGE2, STAGE2_ROUNDS, T, stage2_frame, tree_ensemble  # noqa: E402

NB = ROOT / "experiments/results/optimization_v14/nn_blind"
NS = ROOT / "experiments/results/optimization_v14/nn_seeds"
W_NN = 0.25
SEEDS = (20261113, 20261126, 20261127)
FROZEN_SEED = 20261008


def frame(X, tree, nn, w=W_NN):
    b = (1 - w) * tree + w * nn
    d = stage2_frame(X, b)
    d["nn_m_tree"] = nn - tree
    return d, b


def nn_sims(seeds):
    """mean NN indoor prediction over seeds for: blind Q1 rows, truncated hidden rows, test rows"""
    blind, trunc, test = [], [], []
    for s in seeds:
        if s == FROZEN_SEED:
            blind.append(np.load(NB / "blind_q1.npz")["pred"][:, 0])
            trunc.append(np.load(NB / "trunc_all.npz")["nn"])
            test.append(np.load(OUT / "T_nn_test.npy"))
        else:
            blind.append(np.load(NS / f"blind_seed{s}.npz")["pred"][:, 0])
            trunc.append(np.load(NS / f"truncall_seed{s}.npz")["pred"][:, 0])
            test.append(np.load(NS / f"test_seed{s}.npy")[:, 0])
    return [np.mean(np.asarray(v, dtype=float), axis=0) for v in (blind, trunc, test)]


def floor(pred, X, margin, season):
    hsp = X[HS].to_numpy(float)
    active = (hsp - X["Outdoor_Temperature_mean_48"].to_numpy(float)) >= season
    return np.where(active & ~np.isnan(hsp), np.maximum(pred, hsp - margin), pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nn-seeds", type=int, nargs="+", default=[FROZEN_SEED])
    ap.add_argument("--w-nn", type=float, default=W_NN)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--season", type=float, default=15.0)
    ap.add_argument("--max-month", type=int, default=5, help="last hidden month of the truncated simulation used for training")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--october-gate", type=float, default=None,
                    help="only change October rows of no-Q1 households whose heat setpoint - 24 h mean outdoor temperature >= this value; everything else keeps --base")
    a = ap.parse_args()
    w = a.w_nn
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    nB, nA, n_te = nn_sims(a.nn_seeds)
    sb = np.load(OUT / "stage1_blind_q1.npz")
    A = np.load(NB / "trunc_all.npz")
    posB, posA = sb["pos"], A["pos"]
    tB = tree_ensemble(sb["sp"], sb["tr"], sb["local"], sb["avail"])
    tA = tree_ensemble(A["sp"], A["tr"], A["local"], A["avail"])
    yall, mall, hall = train[T].to_numpy(float), train.timestamp.dt.month.to_numpy(), train.household_id.to_numpy()
    XB, XA = xtr.iloc[posB], xtr.iloc[posA]
    yB, yA, mA, hB, hA = yall[posB], yall[posA], mall[posA], hall[posB], hall[posA]
    okB, okA = ~np.isnan(yB), ~np.isnan(yA) & (mA <= a.max_month)
    DB, bB = frame(XB, tB, nB, w)
    DA, bA = frame(XA, tA, nA, w)
    params = dict(STAGE2, num_threads=a.threads)
    # leave-households-out on the truncated simulation, reference = recipe of the 1.50858 submission
    # (frozen-seed NN, corrector trained on Q1 rows only, no correction in April/May, unconditional floor in Q1 months)
    nB0, nA0, _ = nn_sims([FROZEN_SEED])
    DB0, bB0 = frame(XB, tB, nB0)
    DA0, bA0 = frame(XA, tA, nA0)
    q1A = mA <= 3
    ref, new = np.zeros(len(yA)), np.zeros(len(yA))
    for F in np.array_split(np.random.RandomState(1).permutation(np.unique(hB)), 5):
        teA, trA, trB = np.isin(hA, F), ~np.isin(hA, F) & okA, ~np.isin(hB, F) & okB
        g0 = lgb.train(params, lgb.Dataset(pd.concat([DB0[trB], DA0[trA & q1A]]), np.concatenate([(yB - bB0)[trB], (yA - bA0)[trA & q1A]])), num_boost_round=STAGE2_ROUNDS)
        ref[teA] = np.where(q1A[teA], floor(bA0[teA] + g0.predict(DA0[teA]), XA[teA], a.margin, -1e9), bA0[teA])
        g1 = lgb.train(params, lgb.Dataset(pd.concat([DB[trB], DA[trA]]), np.concatenate([(yB - bB)[trB], (yA - bA)[trA]])), num_boost_round=STAGE2_ROUNDS)
        new[teA] = floor(bA[teA] + g1.predict(DA[teA]), XA[teA], a.margin, a.season)
    d = pd.DataFrame({"m": mA, "hh": hA, "ref": np.abs(yA - ref), "new": np.abs(yA - new)})[okA]
    report = {"nn_seeds": a.nn_seeds, "w_nn": w, "lhho_by_month": {int(k): {"reference": float(v.ref.mean()), "new": float(v.new.mean())} for k, v in d.groupby("m")}}
    for name, sel in (("jan_mar", d.m <= 3), ("apr_may", d.m >= 4)):
        ph = d[sel].groupby("hh")[["ref", "new"]].mean()
        report[f"lhho_{name}"] = {"reference": float(d[sel].ref.mean()), "new": float(d[sel].new.mean()), "households_better": int((ph.new < ph.ref).sum()), "households": len(ph),
                                  "household_mean_delta": float((ph.new - ph.ref).mean()), "household_se": float((ph.new - ph.ref).std() / np.sqrt(len(ph)))}
    print(json.dumps(report, indent=1))
    # final corrector
    D, e = pd.concat([DB[okB], DA[okA]]), np.concatenate([(yB - bB)[okB], (yA - bA)[okA]])
    tree_te = np.load(OUT / "T_tree_ensemble_test.npy")
    Dte, b_te = frame(xte, tree_te, n_te, w)
    g = np.zeros(len(test))
    for sd in SEEDS:
        g += lgb.train(dict(params, seed=sd), lgb.Dataset(D, e), num_boost_round=STAGE2_ROUNDS).predict(Dte) / len(SEEDS)
    base = pd.read_csv(a.base, dtype=str)
    assert (base.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = base[T].astype(float).to_numpy()
    has_q1 = np.load(OUT / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    g_old = np.where(tm == 10, 0.0, np.load(OUT / "g_indoor_test.npy"))
    q1_recipe = (1 - W_NN) * tree_te + W_NN * n_te + g_old          # v13 recipe with the (seed-mean) NN
    new_t = np.where(has_q1, q1_recipe, floor(b_te + g, xte, a.margin, a.season))
    if a.october_gate is not None:
        cold = (xte[HS].to_numpy(float) - xte["Outdoor_Temperature_mean_48"].to_numpy(float)) >= a.october_gate
        new_t = np.where(~has_q1 & (tm == 10) & cold, new_t, old)
    report["test"] = {"rows_changed": int((np.abs(new_t - old) > 1e-9).sum()), "mean_abs_change_all_rows": float(np.abs(new_t - old).mean()),
                      "mean_abs_change_by_month_noq1": {int(k): float(np.abs(new_t - old)[~has_q1 & (tm == k)].mean()) for k in (10, 11, 12)},
                      "mean_abs_change_q1": float(np.abs(new_t - old)[has_q1].mean()),
                      "mean_g_by_month_noq1": {int(k): float(g[~has_q1 & (tm == k)].mean()) for k in (10, 11, 12)}}
    print(json.dumps(report["test"], indent=1))
    base[T] = [repr(float(v)) for v in new_t]
    base.to_csv(a.out, index=False)
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
