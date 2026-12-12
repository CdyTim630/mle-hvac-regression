"""v18: the weight of the legacy fan hurdle inside S10 on winter folds.

S10 pools the CDF of the legacy fan hurdle (weight .25) and of the four-state model (.75); the .25 was chosen on
September like every other fan setting.  On the folds of v17_fan_fold.py the legacy hurdle only costs accuracy in
winter (S10 alone, classifier x3: gap 1.7243 -> 1.7208, s3 2.1271 -> 2.0936, s2 2.1129 -> 2.0917 with weight 0;
truncated fold January-March 3.0575 -> 3.0327; forward September 3.1871 -> 3.1822 at weight .1).

This script replays the full chain used for the households WITH winter history (v17: classifier x3, conditional layer
with the activity-proportional weight) for several pool weights / classifier rounds / activity constants.

    custom_predict(m, a) : the frozen weighted-median algorithm with pool weight `a` and row weights up to 1
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments/results/optimization_v17/fan"


def custom_predict(m, a):
    """m = experiments.v10_conditional_confidence.  Same algorithm as m.predict, with
    s09_cdf = a * legacy + (1 - a) * four-state  and the row weight of the conditional layer allowed in (0, 1]."""
    parent, math = m.parent, m.math
    src = inspect.getsource(math.s09_cdf)
    assert ".25 * base + .75 * four" in src
    scope_m = dict(vars(math))
    exec(src.replace(".25 * base + .75 * four", f"{a!r} * base + {1 - a!r} * four"), scope_m)
    shim = types.SimpleNamespace(**{k: v for k, v in vars(math).items() if not k.startswith("__")})
    shim.s09_cdf = scope_m["s09_cdf"]
    wsrc = inspect.getsource(m.weighted_median).replace("(weight <= .5)", "(weight <= 1)")
    assert "(weight <= 1)" in wsrc
    scope = dict(vars(m))
    scope["math"] = shim
    exec(wsrc, scope)
    wm = scope["weighted_median"]

    def predict(context, energy, fan, model, weight):
        weight = np.maximum(np.asarray(weight, float), 1e-9)          # never the frozen zero-weight shortcut (it pools with .25)
        ctx = parent.contexts(context)
        hi = math.household_index(model["households"], context.household_id.to_numpy())
        tables = math.compiled_tables(model)
        out = np.empty(len(context))
        for first in range(0, len(context), parent.BATCH):
            sl = slice(first, first + parent.BATCH)
            pc, qc = [v[sl] for v in energy["cooling"]]
            ph, qh = [v[sl] for v in energy["heating"]]
            piece = math.segments(pc, qc, ph, qh, hi[sl], ctx[sl])
            out[sl] = wm(tables, piece, *[fan[k][sl] for k in ["bp", "bq", "p", "q"]], weight[sl])
        return out
    return predict


def late_eval(a):
    """Households WITHOUT winter history (truncated folds, hidden January-March / April-May, with the fan rule) and the
    forward-September fold (all households): frozen support weight, pool weight scanned."""
    from experiments import v10_conditional_confidence as m
    from experiments.hurdle import mixture_median
    from experiments.v13_shift_stack2 import assignment
    from experiments.v17_fan_fold import CLF_SCALE
    parent, math = m.parent, m.math
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    y_all = train.fan_energy.to_numpy(float)
    mon_all = train.timestamp.dt.month.to_numpy()
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    lv = json.loads((ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual/manifest.json").read_text())["spec"]["levels"]
    sg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))  # noqa: E731
    rows = []
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = y_all[pos]
        ok = np.isfinite(y)
        cov = parent.COVARIATES
        fitf = train.loc[~hid & ((mon_all <= 8) if sim == "fsep" else True), cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        mon = mon_all[pos]
        if sim == "fsep":
            z = np.load(ROOT / "experiments/results/optimization_v16/heat/sep_lead_r2.npz")
            ph, qh = z["prob"], z["q"]
            use, rule = np.zeros(len(pos), dtype=bool), np.zeros(len(pos))
            groups = {"Sep": np.ones(len(pos), dtype=bool)}
        else:
            za = np.load(ROOT / "experiments/results/optimization_v15/heat/trunc_all.npz")
            zl = np.load(ROOT / "experiments/results/optimization_v16/heat/trunc_all_lead_hsp_r2.npz")
            idx = np.searchsorted(za["pos"], pos)
            assert (za["pos"][idx] == pos).all() and (zl["pos"] == za["pos"]).all()
            ph = sg(lg(np.load(ROOT / "experiments/results/optimization_v16/heat/lhho_cv_v13design_lead_r2.npz")["trunc"][idx]) + 0.7)
            qh = zl["q"][idx]
            _, start = assignment(train)
            hh = train.household_id.to_numpy()[pos]
            ratio, share, use = np.full(len(pos), 1.07), np.ones(len(pos)), np.ones(len(pos), dtype=bool)
            for h in np.unique(hh):
                v = train[(train.household_id == h) & (mon_all >= start[int(h)])]
                ho = v[(v.heating_energy > 0) & (v.cooling_energy == 0) & v.fan_energy.notna()]
                r = (ho.fan_energy / ho.heating_energy).to_numpy()
                t = "U" if len(r) < 10 else ("F" if np.median(r) >= 0.9 else ("Z" if np.median(r) < 0.5 else "M"))
                if t == "U" and len(r) >= 1 and (r < 0.5).mean() >= 0.5:
                    t = "Z"
                sel = hh == h
                if t == "F":
                    ratio[sel], share[sel] = float(np.clip(np.median(r), 0.9, 1.5)), 0.97
                use[sel] = t in ("F", "U")
            rule = np.round(np.clip(np.maximum(mixture_median(share * ph, ratio[:, None] * qh, lv), 0), 0, 30) * 4) / 4
            groups = {"JanMar": mon <= 3, "AprMay": np.isin(mon, [4, 5]), "JunAug": mon >= 6}
        energy = {"cooling": (cool["pc"], cool["qc"]), "heating": (ph, qh)}
        P = np.load(D / "clf.npy")
        for cx in (1, 3):
            p = P[CLF_SCALE.index(cx)]
            p = p / p.sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
            for pool in a.pool:
                s11 = proc(custom_predict(m, pool)(ctx, energy, fan, tables, w))
                final = np.where(use, np.maximum(s11, rule), s11)
                r = {"sim": sim, "clf_x": cx, "pool": pool}
                for name, g in groups.items():
                    o = ok & g
                    if o.sum():
                        r[name] = float(np.abs(y - final)[o].mean())
                rows.append(r)
                print(json.dumps(r), flush=True)
    (OUT / "pool_scan_late.json").write_text(json.dumps(rows, indent=1))
    print(pd.DataFrame(rows).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--late", action="store_true", help="truncated folds / forward September instead of the partial-winter folds")
    ap.add_argument("--sims", nargs="+", default=["gap", "s3", "s2"])
    ap.add_argument("--pool", nargs="+", type=float, default=[0.25, 0.1, 0.0])
    ap.add_argument("--c", nargs="+", type=float, default=[0.75, 0.5])
    a = ap.parse_args()
    if a.late:
        return late_eval(a)
    from experiments import v10_conditional_confidence as m
    parent, math = m.parent, m.math
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    y_all = train.fan_energy.to_numpy(float)
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    rows = []
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = y_all[pos]
        ok = np.isfinite(y)
        cov = parent.COVARIATES
        fitf = train.loc[~hid, cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        z = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
        heat = (z[f"{sim}_prob"], z[f"{sim}_q"])
        energy = {"cooling": (cool["pc"], cool["qc"]), "heating": heat}
        pact = 1 - (1 - heat[0]) * (1 - cool["pc"])
        clfs = {3: np.load(D / "clf.npy")[4]}
        if (D / "clf_long.npy").exists():
            clfs[6] = np.load(D / "clf_long.npy")[5]
        hh = train.household_id.to_numpy()[pos]
        ref = None
        for cx, P in clfs.items():
            p = P / P.sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
            for pool in a.pool:
                pred_fn = custom_predict(m, pool)
                for c in a.c:
                    v = proc(pred_fn(ctx, energy, fan, tables, np.minimum(2 * w * c * pact, 0.98)))
                    err = np.abs(y - v)
                    if ref is None:
                        ref = err                                            # classifier x3, pool .25, c = .75 = the submitted v17 configuration
                    d = pd.Series((err - ref)[ok]).groupby(hh[ok]).mean()
                    r = {"sim": sim, "clf_x": cx, "pool": pool, "c": c, "MAE": float(err[ok].mean()), "hh_better": int((d < 0).sum()), "hh_worse": int((d > 0).sum())}
                    rows.append(r)
                    print(json.dumps(r), flush=True)
    tab = pd.DataFrame(rows)
    (OUT / "pool_scan.json").write_text(json.dumps(rows, indent=1))
    print(tab.pivot_table(index=["clf_x", "pool", "c"], columns="sim", values="MAE").round(4).to_string())


if __name__ == "__main__":
    main()
