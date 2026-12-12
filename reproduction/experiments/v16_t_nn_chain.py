"""v16: indoor temperature with a larger neural component.

Found on 2026-11-27: the neural component (width 256, depth 3, 28 epochs) was frozen after April / September
development.  On winter rows it is too small: partial-winter simulation "gap", NN-alone MAE 0.710 (width 256) vs
0.672 (width 512); see v16_nn_scan.py.  The tree components and everything else stay frozen.

--what eval   leave-households-out comparison of the submitted recipe and the new one
                A  households without winter labels (blind + truncated simulations, as v14_t_blend_stack.py):
                   blend (1-w) tree + w NN, blend corrector trained on the union of both simulations, floor
                B  households with winter labels (partial-winter simulations gap / s2 / s3):
                   blend + corrector; the corrector is trained on the blind simulation of the OTHER households
                   (5 folds over the 66 households) either on the tree error (submitted recipe) or on the blend error
                C  forward September (fit January-August): blend only, the October-like condition
--what build  writes the indoor-temperature column for the chosen --config / --w-* into --out

Recipe written by build (same structure as the base):
  October                      : (1-w_oct) tree + w_oct NN
  November-December, no-Q1     : floor((1-w_noq1) tree + w_noq1 NN + blend corrector(blind + truncated), heat setpoint - 1)
  November-December, Q1        : (1-w_q1) tree + w_q1 NN + --q1-strength x corrector trained on the blind simulation (--q1-corrector)
  (--oct frozen keeps the October values of the base; --households q1 changes only the households with Q1 labels)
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
from experiments.v14_t_blend_stack import NN as NN14, SEEDS, floor  # noqa: E402

NN16 = ROOT / "experiments/results/optimization_v16/nn"
PART = ROOT / "experiments/results/optimization_v15/t_partial"
RES = ROOT / "experiments/results/optimization_v16/t"
BASE = ROOT / "optimized/v15/submission_v15b_HF_oct_climate_s035.csv"


def bframe(X, tree, nn, w):
    b = (1 - w) * tree + w * nn
    d = stage2_frame(X, b)
    d["nn_m_tree"] = nn - tree
    return d, b


def nn_sim(sim, cfg):
    """T prediction of the neural component on the rows of a simulation: frozen (cfg == 'frozen') or a v16 config."""
    if cfg == "frozen":
        if sim in ("blind", "trunc"):
            z = np.load(NN14 / f"{sim}_q1.npz")
            return z["pos"], z["pred"][:, 0].astype(float)
        if sim == "fsep":
            z = np.load(NN16 / "fsep_base.npz")
            return z["pos"], z["pred"][:, 0]
        z = np.load(PART / f"{sim}_nn.npz")
        return z["pos"], z["nn"].astype(float)
    zs = [np.load(NN16 / f"{sim}_{c}.npz") for c in cfg.split("+")]        # "a+b+c" = average of several runs (seeds)
    assert all((z["pos"] == zs[0]["pos"]).all() for z in zs)
    return zs[0]["pos"], np.mean([z["pred"][:, 0] for z in zs], axis=0)


def tree_sim(sim):
    z = np.load({"blind": OUT / "stage1_blind_q1.npz", "trunc": OUT / "stage1_truncated_q1.npz", "fsep": OUT / "stage1_forward_sep.npz"}.get(sim, PART / f"{sim}_trees.npz"))
    return z["pos"], tree_ensemble(z["sp"], z["tr"], z["local"], z["avail"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["eval"])
    ap.add_argument("--config", default="w512")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--w-noq1", type=float, default=0.5)
    ap.add_argument("--w-q1", type=float, default=0.5)
    ap.add_argument("--w-oct", type=float, default=0.25)
    ap.add_argument("--q1-corrector", choices=["tree", "blend"], default="blend")
    ap.add_argument("--q1-strength", type=float, default=0.75, help="multiplier of the Q1-household corrector (partial-winter simulations: 0.75 is better than 1.0 in all three)")
    ap.add_argument("--oct", choices=["frozen", "new"], default="frozen", help="frozen = keep the base values in October")
    ap.add_argument("--households", choices=["all", "q1", "noq1"], default="all")
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    y_all = train[T].to_numpy(float)
    hh_all = train.household_id.to_numpy()
    params = dict(STAGE2, num_threads=a.threads)
    pos, tB = tree_sim("blind")
    pos2, tT = tree_sim("trunc")
    assert (pos == pos2).all()
    Xq = xtr.iloc[pos]
    y = y_all[pos]
    ok = ~np.isnan(y)
    hh = hh_all[pos]
    hsp = Xq[HS].to_numpy(float)
    folds = np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5)
    variants = [("frozen", 0.25)] + [(a.config, w) for w in a.weights]

    if "eval" in a.what:
        rows = []
        for cfg, w in variants:
            pb, nB = nn_sim("blind", cfg)
            assert (pb == pos).all()
            try:
                pt, nT = nn_sim("trunc", cfg)
                assert (pt == pos).all()
                has_trunc = True
            except FileNotFoundError:                     # seeds run only for the Q1-household part: no truncated simulation
                nT, has_trunc = nB, False
            DB, bB = bframe(Xq, tB, nB, w)
            DT, bT = bframe(Xq, tT, nT, w)
            DtB = stage2_frame(Xq, tB)
            cvB, cvT = np.zeros(len(y)), np.zeros(len(y))
            part = {}
            for sim in ("gap", "s2", "s3"):
                pp, tp = tree_sim(sim)
                try:
                    pn, npred = nn_sim(sim, cfg)
                except FileNotFoundError:
                    continue
                assert (pp == pn).all()
                Xp = xtr.iloc[pp]
                Dp, bp = bframe(Xp, tp, npred, w)
                part[sim] = dict(y=y_all[pp], hh=hh_all[pp], b=bp, D=Dp, Dt=stage2_frame(Xp, tp), g_tree=np.zeros(len(pp)), g_blend=np.zeros(len(pp)), g_union=np.zeros(len(pp)))
            for F in folds:
                te, tr = np.isin(hh, F), ~np.isin(hh, F) & ok
                g_union = lgb.train(params, lgb.Dataset(pd.concat([DB[tr], DT[tr]]), np.concatenate([(y - bB)[tr], (y - bT)[tr]])), num_boost_round=STAGE2_ROUNDS)
                cvB[te], cvT[te] = g_union.predict(DB[te]), g_union.predict(DT[te])
                g_tree = lgb.train(params, lgb.Dataset(DtB[tr], (y - tB)[tr]), num_boost_round=STAGE2_ROUNDS)          # submitted Q1 corrector: tree error, blind simulation
                g_blend = lgb.train(params, lgb.Dataset(DB[tr], (y - bB)[tr]), num_boost_round=STAGE2_ROUNDS)         # blend error, blind simulation
                for p in part.values():
                    m = np.isin(p["hh"], F)
                    p["g_tree"][m], p["g_blend"][m], p["g_union"][m] = g_tree.predict(p["Dt"][m]), g_blend.predict(p["D"][m]), g_union.predict(p["D"][m])
            r = {"nn": cfg, "w": w, "blind_blend": float(np.abs(y - bB)[ok].mean())}
            if has_trunc:
                r.update({"trunc_blend": float(np.abs(y - bT)[ok].mean()), "A_blind": float(np.abs(y - floor(bB + cvB, hsp, 1.0))[ok].mean()), "A_trunc": float(np.abs(y - floor(bT + cvT, hsp, 1.0))[ok].mean())})
            for sim, p in part.items():
                o = ~np.isnan(p["y"])
                r[f"{sim}_blend"] = float(np.abs(p["y"] - p["b"])[o].mean())
                for k in ("g_tree", "g_blend") + (("g_union",) if has_trunc else ()):
                    r[f"{sim}+{k}"] = float(np.abs(p["y"] - (p["b"] + p[k]))[o].mean())
                r[f"{sim}+g_blend*0.75"] = float(np.abs(p["y"] - (p["b"] + 0.75 * p["g_blend"]))[o].mean())
            try:
                pf, tf = tree_sim("fsep")
                pn, nf_ = nn_sim("fsep", cfg)
                assert (pf == pn).all()
                yy = y_all[pf]
                r["C_fsep_blend"] = float(np.abs(yy - ((1 - w) * tf + w * nf_))[~np.isnan(yy)].mean())
            except FileNotFoundError:
                pass
            rows.append(r)
            print(json.dumps(r), flush=True)
        tab = pd.DataFrame(rows).set_index(["nn", "w"]).T
        pd.set_option("display.width", 250)
        print(tab.round(4).to_string())
        (RES / f"nn_chain_eval_{a.config.replace('+', '-')}.json").write_text(json.dumps(rows, indent=1))

    if "build" in a.what:
        test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
        xte = load_features("test", "thermal")
        tree_te, nn_old = np.load(OUT / "T_tree_ensemble_test.npy"), np.load(OUT / "T_nn_test.npy")
        zts = [np.load(NN16 / f"test_{c}.npz") for c in a.config.split("+")]
        assert all((z["ids"] == test.id.to_numpy()).all() for z in zts)
        nn_te = np.mean([z["pred"][:, 0] for z in zts], axis=0)
        has_q1 = np.load(OUT / "has_q1_test.npy")
        tm = test.timestamp.dt.month.to_numpy()
        hsp_te = test[HS].to_numpy(float)
        _, nB = nn_sim("blind", a.config)
        b_noq1 = (1 - a.w_noq1) * tree_te + a.w_noq1 * nn_te
        g_noq1 = np.zeros(len(test))
        if a.households != "q1":
            # households without Q1 labels: blend corrector on the union of the two simulations (3 seeds, as v14)
            _, nT = nn_sim("trunc", a.config)
            DB, bB = bframe(Xq, tB, nB, a.w_noq1)
            DT, bT = bframe(Xq, tT, nT, a.w_noq1)
            Dte, b_noq1 = bframe(xte, tree_te, nn_te, a.w_noq1)
            Dall, e = pd.concat([DB[ok], DT[ok]]), np.concatenate([(y - bB)[ok], (y - bT)[ok]])
            for sd in SEEDS:
                g_noq1 += lgb.train(dict(params, seed=sd), lgb.Dataset(Dall, e), num_boost_round=STAGE2_ROUNDS).predict(Dte) / len(SEEDS)
        # households with Q1 labels: corrector trained on the blind simulation
        b_q1 = (1 - a.w_q1) * tree_te + a.w_q1 * nn_te
        if a.q1_corrector == "tree":
            g_q1 = lgb.train(params, lgb.Dataset(stage2_frame(Xq, tB)[ok], (y - tB)[ok]), num_boost_round=STAGE2_ROUNDS).predict(stage2_frame(xte, tree_te))
        else:
            DBq, bBq = bframe(Xq, tB, nB, a.w_q1)
            Dq, _ = bframe(xte, tree_te, nn_te, a.w_q1)
            g_q1 = np.zeros(len(test))
            for sd in SEEDS:
                g_q1 += lgb.train(dict(params, seed=sd), lgb.Dataset(DBq[ok], (y - bBq)[ok]), num_boost_round=STAGE2_ROUNDS).predict(Dq) / len(SEEDS)
        new_t = (1 - a.w_oct) * tree_te + a.w_oct * nn_te
        s = has_q1 & (tm >= 11)
        new_t[s] = (b_q1 + a.q1_strength * g_q1)[s]
        s = ~has_q1 & (tm >= 11)
        new_t[s] = floor(b_noq1 + g_noq1, hsp_te, 1.0)[s]
        base = pd.read_csv(a.base, dtype=str)
        assert (base.id.astype(int).to_numpy() == test.id.to_numpy()).all()
        old = base[T].astype(float).to_numpy()
        sel = np.ones(len(test), dtype=bool) if a.households == "all" else (has_q1 if a.households == "q1" else ~has_q1)
        if a.oct == "frozen":
            sel = sel & (tm >= 11)
        out_t = np.where(sel, new_t, old)
        rep = {"config": a.config, "q1_strength": a.q1_strength, "oct": a.oct, "w_noq1": a.w_noq1, "w_q1": a.w_q1, "w_oct": a.w_oct, "q1_corrector": a.q1_corrector, "households": a.households,
               "nn_test_mean_abs_diff_vs_frozen": float(np.abs(nn_te - nn_old).mean()),
               "by_group": {f"{'q1' if g else 'noq1'}_{k}": {"mean_old": float(old[(has_q1 == g) & (tm == k)].mean()), "mean_new": float(out_t[(has_q1 == g) & (tm == k)].mean()),
                                                           "mean_abs_change": float(np.abs(out_t - old)[(has_q1 == g) & (tm == k)].mean()),
                                                           "below_floor_new": float((out_t < hsp_te - 1.0)[(has_q1 == g) & (tm == k)].mean())} for g in (True, False) for k in (10, 11, 12)},
               "moved_score_units": float(0.4 * np.abs(out_t - old).mean())}
        print(json.dumps(rep, indent=1))
        if a.out:
            base[T] = [repr(float(v)) for v in out_t]
            base.to_csv(a.out, index=False)
            Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
