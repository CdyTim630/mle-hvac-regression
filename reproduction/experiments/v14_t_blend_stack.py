"""v14: season-shift corrector for the BLENDED indoor temperature (trees + neural net).

Problem found on 2026-11-26.  The submitted indoor temperature is 0.75 tree ensemble + 0.25 NN + g, where
the stage-2 corrector g was learned from the blind error of the tree ensemble alone.  The NN never went
through a season-shift simulation.  Running it (experiments/v14_nn_blind.py) shows that for a household
whose winter was not observed the NN errs in the opposite direction of the trees (truncated simulation:
tree mean error -0.47, NN +0.17), so adding the tree corrector to the blend over-corrects the NN part:
test rows of late joiners fall more than 1 F below the heat setpoint 7-9% of the time in December
(training truth: ~4%).

Check that the simulation can be trusted: with the NN included, the truncated simulation reproduces the
direction of every earlier Public probe on this column (no correction, NN weight 0, NN weight 0.5,
correction x1.6, history-depth corrector) -- including the history-depth corrector that the NN-free
leave-households-out check had wrongly preferred.

Method
  stage 1: blend b = 0.75 tree ensemble + 0.25 NN, both from the same simulation
           (blind: fit April-September, predict Q1;  truncated: held households "joined in month s")
  stage 2: the v13 small L1 GBM, trained on the error of b over the union of both simulations, with one
           extra input: NN minus tree ensemble.  No household id.
  floor  : indoor temperature >= heat setpoint - 1 F (a working thermostat; truth violates it in ~4% of rows
           and those rows cannot be told apart).
  apply  : households without Q1 labels, November-December (the simulated condition).  October and the 66
           households with Q1 labels keep the submitted values unless --october / --floor-all is given.

Leave-households-out result (T MAE, same folds for both):  truncated 0.9615 -> 0.9125,  blind 0.7960 -> 0.7846.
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

NN = ROOT / "experiments/results/optimization_v14/nn_blind"
W_NN = 0.25
SEEDS = (20261113, 20261126, 20261127)


def frame(X, tree, nn):
    b = (1 - W_NN) * tree + W_NN * nn
    d = stage2_frame(X, b)
    d["nn_m_tree"] = nn - tree
    return d, b


def load_sim(which):
    s1 = np.load(OUT / ("stage1_blind_q1.npz" if which == "blind" else "stage1_truncated_q1.npz"))
    z = np.load(NN / f"{which}_q1.npz")
    assert (s1["pos"] == z["pos"]).all()
    return s1["pos"], tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"]), z["pred"][:, 0].astype(float)


def floor(pred, hsp, margin):
    return np.where(np.isnan(hsp), pred, np.maximum(pred, hsp - margin))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v13/submission_v13d_F_rule_FU_u100.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--floor-only", action="store_true", help="keep the submitted temperature, only apply the floor (to the rows selected below)")
    ap.add_argument("--floor-all", action="store_true", help="apply the floor to every test row, not only the corrected ones")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    pos, tB, nB = load_sim("blind")
    pos2, tT, nT = load_sim("trunc")
    assert (pos == pos2).all()
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    hsp = Xq[HS].to_numpy(float)
    DB, bB = frame(Xq, tB, nB)
    DT, bT = frame(Xq, tT, nT)
    params = dict(STAGE2, num_threads=a.threads)
    # leave-households-out: current recipe (tree-only corrector learned on the blind simulation) vs new
    cur, new = {"blind": np.zeros(len(y)), "trunc": np.zeros(len(y))}, {"blind": np.zeros(len(y)), "trunc": np.zeros(len(y))}
    DtB, DtT = stage2_frame(Xq, tB), stage2_frame(Xq, tT)
    for F in np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5):
        te, tr = np.isin(hh, F), ~np.isin(hh, F) & ok
        g_old = lgb.train(params, lgb.Dataset(DtB[tr], (y - tB)[tr]), num_boost_round=STAGE2_ROUNDS)
        cur["blind"][te], cur["trunc"][te] = bB[te] + g_old.predict(DtB[te]), bT[te] + g_old.predict(DtT[te])
        g_new = lgb.train(params, lgb.Dataset(pd.concat([DB[tr], DT[tr]]), np.concatenate([(y - bB)[tr], (y - bT)[tr]])), num_boost_round=STAGE2_ROUNDS)
        new["blind"][te], new["trunc"][te] = bB[te] + g_new.predict(DB[te]), bT[te] + g_new.predict(DT[te])
    report = {"lhho": {}}
    for k in ("blind", "trunc"):
        d = pd.Series((np.abs(y - floor(new[k], hsp, a.margin)) - np.abs(y - cur[k]))[ok]).groupby(hh[ok]).mean()
        report["lhho"][k] = {"current": float(np.abs(y - cur[k])[ok].mean()), "new_corrector": float(np.abs(y - new[k])[ok].mean()),
                             "new_corrector_floor": float(np.abs(y - floor(new[k], hsp, a.margin))[ok].mean()),
                             "current_floor": float(np.abs(y - floor(cur[k], hsp, a.margin))[ok].mean()),
                             "households_better": int((d < 0).sum()), "household_mean_delta": float(d.mean()), "household_se": float(d.std() / np.sqrt(len(d)))}
    print(json.dumps(report["lhho"], indent=1))
    # final corrector on every simulated household
    D, e = pd.concat([DB[ok], DT[ok]]), np.concatenate([(y - bB)[ok], (y - bT)[ok]])
    tree_te, nn_te = np.load(OUT / "T_tree_ensemble_test.npy"), np.load(OUT / "T_nn_test.npy")
    Dte, b_te = frame(xte, tree_te, nn_te)
    g = np.zeros(len(test))
    for i, sd in enumerate(SEEDS):
        model = lgb.train(dict(params, seed=sd), lgb.Dataset(D, e), num_boost_round=STAGE2_ROUNDS)
        model.save_model(str(NN / f"stage2_blend_seed{i}.txt"))
        g += model.predict(Dte) / len(SEEDS)
    np.save(NN / "g_blend_test.npy", g)
    base = pd.read_csv(a.base, dtype=str)
    assert (base.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = base[T].astype(float).to_numpy()
    has_q1 = np.load(OUT / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    hsp_te = test[HS].to_numpy(float)
    sel = ~has_q1 & (tm >= 11)
    new_t = old.copy()
    if not a.floor_only:
        new_t[sel] = (b_te + g)[sel]
    fl = np.ones(len(test), dtype=bool) if a.floor_all else sel
    new_t[fl] = floor(new_t, hsp_te, a.margin)[fl]
    g_old_te = np.load(OUT / "g_indoor_test.npy")
    report["test"] = {"rows_changed": int((np.abs(new_t - old) > 1e-9).sum()), "mean_abs_change_all_rows": float(np.abs(new_t - old).mean()),
                      "mean_change_selected": float((new_t - old)[sel].mean()), "mean_g_new_selected": float(g[sel].mean()), "mean_g_old_selected": float(g_old_te[sel].mean()),
                      "below_floor_before": float((old < hsp_te - a.margin)[sel].mean()), "below_floor_after": float((new_t < hsp_te - a.margin)[sel].mean())}
    print(json.dumps(report["test"], indent=1))
    base[T] = [repr(float(v)) for v in new_t]
    base.to_csv(a.out, index=False)
    Path(a.out).with_suffix(".json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
