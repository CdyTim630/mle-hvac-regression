"""v21: the four-state fan classifier (0 / 5 / interior / 30) averaged with a neural classifier, through S10 / S11.

The fan pipeline's only learned model that decides between the atoms is one LightGBM classifier.  The neural hurdle of
v21_nn_hurdle.py --fan carries the same four states as a third task (cross-entropy).  Here the class probabilities are
blended geometrically,  P = normalise(P_tree^(1-w) * P_net^w),  P_net = softmax of the seed-averaged logits, and the
whole fan pipeline (S10 pooled CDF, S11 conditional layer) is evaluated on a fold of v17_fan_fold.py.
NumPy only (the fold directories hold every tree-side input).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments/results/optimization_v17/fan"
NN = ROOT / "experiments/results/optimization_v21/nn_hurdle"
NN16 = ROOT / "experiments/results/optimization_v16/nn"
L1_NETS = ["base_s11", "base_s12", "base_s13", "w512", "w512_s11", "w512_s12", "w512_nosin", "w512_nosin_s11", "w512_nosin_s12"]   # the nets of the v20 October fan step


def mixture_median(probability, quantiles, levels):
    """experiments.hurdle.mixture_median (copied: that module imports LightGBM)."""
    quantiles = np.sort(np.maximum(quantiles, 0), axis=1)
    alpha = np.maximum(1 - .5 / np.maximum(probability, 1e-12), 0)
    levels = np.array([0, *levels], dtype=float)
    q = np.column_stack([np.zeros(len(probability)), quantiles])
    right = np.searchsorted(levels, alpha, side="right").clip(1, len(levels) - 1)
    left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left])
    rows = np.arange(len(alpha))
    return q[rows, left] * (1 - fraction) + q[rows, right] * fraction


def v20_step(s11, cool_tree, mf, wf=0.4):
    """The October fan step of v20_october_cf.py: rows with cooling predicted whose S11 value is not an atom 0 / 5 / 30."""
    at = (s11 == 0) | (np.abs(s11 - 5) < 0.01) | (s11 >= 29.99)
    rows = (cool_tree > 0) & ~at
    return np.where(rows, np.round(np.clip((1 - wf) * s11 + wf * mf, 0, 30) * 4) / 4, s11)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["fsep"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--scale", type=float, default=1.0, help="rounds multiple of the tree classifier that is blended (1 = frozen)")
    ap.add_argument("--weights", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    ap.add_argument("--heat-blend", type=float, nargs=2, default=None, metavar=("WP", "WQ"), help="heating marginal of S11 = tree hurdle blended with the neural hurdle (nets --heat-seeds), as v21_heat_stage1_blend.py")
    ap.add_argument("--heat-seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--cool-blend", type=float, nargs=2, default=None, metavar=("WP", "WQ"), help="cooling marginal of S11 = tree hurdle blended with the neural hurdle (the --fan nets of --seeds), as v21_october_cool.py")
    ap.add_argument("--active", type=float, default=0, help="c > 0: conditional-layer weight = min(2 c w (1 - (1 - p_heat)(1 - p_cool)), .98), the submitted recipe of the Q1 households in November-December (c = .75, with --scale 3)")
    a = ap.parse_args()
    from experiments import v10_conditional_confidence as m
    from experiments.v17_fan_fold import CLF_SCALE, free_weight_predict, month_cap
    parent, math = m.parent, m.math
    pooled = parent.legacy_functions()["pooled_median"]
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    mon = train.timestamp.dt.month.to_numpy()
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = train.fan_energy.to_numpy(float)[pos]
        ok = np.isfinite(y)
        hh = train.household_id.to_numpy()[pos]
        heat_t, cool_t = train.heating_energy.to_numpy(float)[pos], train.cooling_energy.to_numpy(float)[pos]
        cov = parent.COVARIATES
        fitf = train.loc[~hid & ((mon <= month_cap(sim)) if month_cap(sim) else True), cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        if (D / "heat.npz").exists():
            hz = np.load(D / "heat.npz")
            heat = (hz["prob"], hz["q"])
        else:
            hz = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
            assert (hz[f"{sim}_pos"] == pos).all()
            heat = (hz[f"{sim}_prob"], hz[f"{sim}_q"])
        if a.heat_blend:
            lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
            hn = [np.load(NN / f"{sim}_w{a.width}_s{s}.npz") for s in a.heat_seeds]
            assert all((h["pos"] == pos).all() for h in hn)
            wp, wq = a.heat_blend
            heat = (1 / (1 + np.exp(-((1 - wp) * lg(heat[0]) + wp * np.mean([h["heat_logit"].astype(float) for h in hn], axis=0)))),
                    (1 - wq) * heat[1] + wq * np.mean([h["heat_q"].astype(float) for h in hn], axis=0))
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        cool = {"pc": cool["pc"], "qc": cool["qc"]}
        cool_tree_pq = (cool["pc"], cool["qc"])
        if a.cool_blend:
            lg2 = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
            cn = [np.load(NN / f"{sim}_w{a.width}_s{s}_fan.npz") for s in a.seeds]
            assert all((c["pos"] == pos).all() for c in cn)
            wp, wq = a.cool_blend
            cool = {"pc": 1 / (1 + np.exp(-((1 - wp) * lg2(cool["pc"]) + wp * np.mean([c["cool_logit"].astype(float) for c in cn], axis=0)))),
                    "qc": (1 - wq) * cool["qc"] + wq * np.mean([c["cool_q"].astype(float) for c in cn], axis=0)}
        energy = {"cooling": (cool["pc"], cool["qc"]), "heating": heat}
        ref = np.load(D / "clf.npy")[CLF_SCALE.index(a.scale)].astype(float)
        ref = ref / ref.sum(axis=1, keepdims=True)
        L = []
        for s in a.seeds:
            if not (NN / f"{sim}_w{a.width}_s{s}_fan.npz").exists():
                continue
            z = np.load(NN / f"{sim}_w{a.width}_s{s}_fan.npz")
            assert (z["pos"] == pos).all(), "rows of the neural classifier differ from the fan fold"
            L.append(z["fan_logits"].astype(float))
        cls = np.where(y == 0, 0, np.where(y == 5, 1, np.where(y == 30, 3, 2)))
        sm = lambda l: np.exp(l - l.max(axis=1, keepdims=True)) / np.exp(l - l.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)  # noqa: E731
        ll = lambda p: float(-np.log(np.clip(p[np.flatnonzero(ok), cls[ok]], 1e-9, 1)).mean())  # noqa: E731

        pact = 1 - (1 - heat[0]) * (1 - cool["pc"])

        def run(P):
            fan = {"bp": base["bp"], "bq": base["bq"], "p": P, "q": q}
            s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            if a.active > 0:
                return s10, proc(free_weight_predict(m)(ctx, energy, fan, tables, np.minimum(2 * w * a.active * pact, 0.98)))
            return s10, proc(m.predict(ctx, energy, fan, tables, w)[0])

        s10_0, s11_0 = run(ref)
        mae = lambda v, msk=None: float(np.abs(y - v)[ok if msk is None else ok & msk].mean())  # noqa: E731
        idle = (np.nan_to_num(heat_t) == 0) & (np.nan_to_num(cool_t) == 0)
        step = None
        if sim == "fsep":                                 # the v20 step on top (October recipe): forward-September files of the L1 nets
            cool_tree = mixture_median(cool["pc"], cool["qc"], [0.1, 0.3, 0.5])
            mf = np.mean([np.load(NN16 / f"fsep_{c}.npz")["pred"][:, 3] for c in L1_NETS], axis=0)
            step = lambda v: v20_step(v, cool_tree, mf)  # noqa: E731
        print(f"== {sim}: tree classifier x{a.scale:g}: logloss {ll(ref):.4f}  S10 {mae(s10_0):.4f}  S11 {mae(s11_0):.4f}   (idle rows {mae(s11_0, idle):.4f}, active rows {mae(s11_0, ~idle):.4f})" + (f"  + v20 step {mae(step(s11_0)):.4f}" if step else ""))
        hsel = np.nan_to_num(heat_t) > 0
        print(f"   heating rows of truth: S11 {mae(s11_0, hsel):.4f}; other rows {mae(s11_0, ~hsel):.4f}")
        if not L:
            continue
        print("   single nets: logloss", [round(ll(sm(l)), 4) for l in L], "| S11 with the net alone", [round(mae(run(sm(l))[1]), 4) for l in L[:1]])
        for k in sorted({1, len(L)}):
            Pn = sm(np.mean(L[:k], axis=0))
            for wgt in a.weights:
                P = ref ** (1 - wgt) * Pn ** wgt
                P = P / P.sum(axis=1, keepdims=True)
                s10, s11 = run(P)
                d = pd.Series((np.abs(y - s11) - np.abs(y - s11_0))[ok]).groupby(hh[ok]).mean()
                print(f"   mean of {k} nets, w {wgt}: logloss {ll(P):.4f}  S10 {mae(s10):.4f}  S11 {mae(s11):.4f} (idle {mae(s11, idle):.4f}, active {mae(s11, ~idle):.4f}); households better {int((d < 0).sum())} / worse {int((d > 0).sum())}; t {d.mean() / (d.std() / np.sqrt(len(d))):+.1f}" + (f"  + v20 step {mae(step(s11)):.4f}" if step else ""), flush=True)


if __name__ == "__main__":
    main()
