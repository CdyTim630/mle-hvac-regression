"""v21: November-December indoor temperature of the households WITHOUT winter labels - neural component averaged over seeds.

Submitted chain for these rows (v14_t_blend_stack.py):
    floor( 0.75 tree ensemble + 0.25 ONE neural net + blend corrector (trained on the blind + truncated simulations),
           heat setpoint - 1 )
2026-11-30: replacing single nets by seed averages was confirmed on Public for October (transfer about 1:1).  For
these rows the frozen net alone has MAE 0.905-0.935 (blind) / 1.14-1.28 (truncated) per seed and 0.862 / 1.078 as a
mean of four seeds; the blend improves 0.839 -> 0.828 (blind) and 1.073 -> 1.046 (truncated) at weight .35.  The
leave-households-out corrector hides most of that in the simulations (it is a third model fitted to simulated winter
errors), but its own gain reached Public at only about 1/5, so the blend-level gain is the better guide.

Seeds: the frozen net + seeds 11, 12, 13 of the same specification
    simulations : results/optimization_v14/nn_blind/{blind,trunc}_q1.npz, nn_seeds/{blind,trunc}_seed{11,12,13}.npz
    test        : results/optimization_v13/shift_stack/T_nn_test.npy, results/optimization_v16/nn/test_base_s{11,12,13}.npz

--what eval   leave-households-out table: single net / mean of the seeds, weights --weights
--what build  first rebuilds the values that --base carries on these rows (--base-seeds / --base-w; no extra seed and
              .25 = the chain submitted until 11-29, seeds 11 12 13 and .35 = v21a) and requires an exact match, then
              writes the new values (frozen net + --net-seeds, --w) into --out

Public 2026-11-30: v21a (frozen net + seeds 11 12 13, w .35) 1.48300 -> 1.48086.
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
from experiments.v13_shift_stack import HS, OUT, STAGE2, STAGE2_ROUNDS, T, stage2_frame  # noqa: E402
from experiments.v14_t_blend_stack import SEEDS, floor, load_sim  # noqa: E402

V14 = ROOT / "experiments/results/optimization_v14/nn_seeds"
NN16 = ROOT / "experiments/results/optimization_v16/nn"
NET_SEEDS = (11, 12, 13)


def bframe(X, tree, nn, w):
    b = (1 - w) * tree + w * nn
    d = stage2_frame(X, b)
    d["nn_m_tree"] = nn - tree
    return d, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["eval", "build"], default="eval")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.25, 0.35, 0.45])
    ap.add_argument("--w", type=float, default=0.35)
    ap.add_argument("--net-seeds", type=int, nargs="*", default=list(NET_SEEDS), help="extra seeds of the frozen net (the frozen net itself is always included)")
    ap.add_argument("--base-seeds", type=int, nargs="*", default=[], help="extra seeds in the recipe that --base carries")
    ap.add_argument("--base-w", type=float, default=0.25)
    ap.add_argument("--base", default=str(ROOT / "optimized/v20/submission_v20c_TCF_october.csv"))
    ap.add_argument("--out", default="")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    pos, tB, nB = load_sim("blind")
    pos2, tT, nT = load_sim("trunc")
    assert (pos == pos2).all()
    simB, simT = {0: nB}, {0: nT}                             # key 0 = the frozen net
    for s in sorted(set(a.net_seeds) | set(a.base_seeds)):
        zb, zt = np.load(V14 / f"blind_seed{s}.npz"), np.load(V14 / f"trunc_seed{s}.npz")
        assert (zb["pos"] == pos).all() and (zt["pos"] == pos).all()
        simB[s], simT[s] = zb["pred"][:, 0].astype(float), zt["pred"][:, 0].astype(float)
    seedsB, seedsT = [simB[s] for s in [0] + list(a.net_seeds)], [simT[s] for s in [0] + list(a.net_seeds)]
    mB, mT = np.mean(seedsB, axis=0), np.mean(seedsT, axis=0)
    Xq = xtr.iloc[pos]
    y = train[T].to_numpy(float)[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    hsp = Xq[HS].to_numpy(float)
    params = dict(STAGE2, num_threads=a.threads)
    mae = lambda p: float(np.abs(y - p)[ok].mean())  # noqa: E731

    if a.what == "eval":
        # three views of every recipe (households always held out, 5 folds):
        #   matched : corrector trained on both simulations (the chain as built)         - optimistic: the corrector is a third
        #             model fitted to the very simulated errors it is scored on and hides what the net average adds
        #   cross   : corrector trained on the OTHER simulation (blind -> truncated, truncated -> blind)
        #   floor   : no corrector, floor only
        # Public 2026-11-30 (v21a): frozen + 3 seeds at w .35 gained 0.0021, as the cross / floor views say, not the matched one.
        folds = np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5)
        print("net alone: blind", [round(mae(v), 4) for v in seedsB], "mean:", round(mae(mB), 4), "| truncated", [round(mae(v), 4) for v in seedsT], "mean:", round(mae(mT), 4))
        sets = [("frozen net", [0])] + [(f"frozen + {k} seeds", [0] + list(a.net_seeds[:k])) for k in sorted({3, len(a.net_seeds)}) if 0 < k <= len(a.net_seeds)]
        rows = []
        for name, ss in sets:
            nb, nt = np.mean([simB[s_] for s_ in ss], axis=0), np.mean([simT[s_] for s_ in ss], axis=0)
            for w in a.weights:
                DB, bB = bframe(Xq, tB, nb, w)
                DT, bT = bframe(Xq, tT, nt, w)
                out = {k: np.zeros(len(y)) for k in ("mB", "mT", "xB", "xT")}
                for F in folds:
                    te, tr = np.isin(hh, F), ~np.isin(hh, F) & ok
                    g = lgb.train(params, lgb.Dataset(pd.concat([DB[tr], DT[tr]]), np.concatenate([(y - bB)[tr], (y - bT)[tr]])), num_boost_round=STAGE2_ROUNDS)
                    out["mB"][te], out["mT"][te] = bB[te] + g.predict(DB[te]), bT[te] + g.predict(DT[te])
                    out["xT"][te] = bT[te] + lgb.train(params, lgb.Dataset(DB[tr], (y - bB)[tr]), num_boost_round=STAGE2_ROUNDS).predict(DT[te])
                    out["xB"][te] = bB[te] + lgb.train(params, lgb.Dataset(DT[tr], (y - bT)[tr]), num_boost_round=STAGE2_ROUNDS).predict(DB[te])
                fl = lambda v: floor(v, hsp, 1.0)  # noqa: E731
                r = {"nets": name, "w": w, "matched_blind": mae(fl(out["mB"])), "matched_trunc": mae(fl(out["mT"])), "cross_blind": mae(fl(out["xB"])), "cross_trunc": mae(fl(out["xT"])), "floor_blind": mae(fl(bB)), "floor_trunc": mae(fl(bT))}
                rows.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        tab = pd.DataFrame(rows).set_index(["nets", "w"])
        print(tab.round(4).to_string())
        return

    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xte = load_features("test", "thermal")
    tree_te, nn0 = np.load(OUT / "T_tree_ensemble_test.npy"), np.load(OUT / "T_nn_test.npy")
    te = {0: nn0}
    for s in sorted(set(a.net_seeds) | set(a.base_seeds)):
        z = np.load(NN16 / f"test_base_s{s}.npz")
        assert (z["ids"] == test.id.to_numpy()).all()
        te[s] = z["pred"][:, 0].astype(float)
    nets = [te[s] for s in [0] + list(a.net_seeds)]
    nn_te = np.mean(nets, axis=0)
    has_q1 = np.load(OUT / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    hsp_te = test[HS].to_numpy(float)
    rows = ~has_q1 & (tm >= 11)

    def chain(nb, nt, nte, w):
        DB, bB = bframe(Xq, tB, nb, w)
        DT, bT = bframe(Xq, tT, nt, w)
        Dte, bte = bframe(xte, tree_te, nte, w)
        Dall, e = pd.concat([DB[ok], DT[ok]]), np.concatenate([(y - bB)[ok], (y - bT)[ok]])
        g = np.zeros(len(test))
        for sd in SEEDS:
            g += lgb.train(dict(params, seed=sd), lgb.Dataset(Dall, e), num_boost_round=STAGE2_ROUNDS).predict(Dte) / len(SEEDS)
        return floor(bte + g, hsp_te, 1.0), g

    base = pd.read_csv(a.base, dtype=str)
    assert (base.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = base[T].astype(float).to_numpy()
    bs = [0] + list(a.base_seeds)
    sub0, g0 = chain(np.mean([simB[s] for s in bs], axis=0), np.mean([simT[s] for s in bs], axis=0), np.mean([te[s] for s in bs], axis=0), a.base_w)
    rebuilt = float(np.abs(sub0 - old)[rows].max())
    print(f"chain of the base rebuilt ({len(bs)} nets, w {a.base_w}): largest difference from the base on these rows {rebuilt:.2e}", flush=True)
    assert rebuilt < 1e-6, "the base file does not carry the stated chain on these rows"
    new, g1 = chain(mB, mT, nn_te, a.w)
    out_t = np.where(rows, new, old)
    hid = test.household_id.to_numpy()
    shift = pd.Series((out_t - old)[rows]).groupby(hid[rows]).mean()
    rep = {"w": a.w, "nets": len(nets), "net_seeds": list(a.net_seeds), "base_seeds": list(a.base_seeds), "base_w": a.base_w, "rows": int(rows.sum()), "households": int(len(shift)), "rebuilt_max_abs_diff": rebuilt,
           "net_mean_abs_diff_vs_single": float(np.abs(nn_te - nn0)[rows].mean()),
           "corrector_mean_old_new": [float(g0[rows].mean()), float(g1[rows].mean())],
           "by_month": {int(k): {"mean_old": float(old[rows & (tm == k)].mean()), "mean_new": float(out_t[rows & (tm == k)].mean()), "mean_abs_change": float(np.abs(out_t - old)[rows & (tm == k)].mean()),
                                 "at_floor_old": float((old <= hsp_te - 1.0 + 1e-9)[rows & (tm == k)].mean()), "at_floor_new": float((out_t <= hsp_te - 1.0 + 1e-9)[rows & (tm == k)].mean())} for k in (11, 12)},
           "household_mean_shift_quantiles": {str(q): float(shift.quantile(q)) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)},
           "moved_score_units": float(0.4 * np.abs(out_t - old).sum() / len(test))}
    print(json.dumps(rep, indent=1))
    if a.out:
        base[T] = [repr(float(v)) for v in out_t]
        base.to_csv(a.out, index=False)
        Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
