"""v17: the complete fan pipeline on a winter fold.

The submitted fan is S11 = support-weighted mixture of
    S10  : pooled CDF of the legacy fan hurdle (25%) and the four-state model (75%: atoms 0 / 5 / 30 + interior
           quantiles, classifier with the half-hour feature)
    mech : per-household conditional fan histograms driven by the predicted cooling / heating marginals.
Every round count in it was selected on September (classifier 432, interior quantiles 448/1063/4140/2000/1599,
hurdle 549/426/990/999) and no component has ever seen a future-setpoint feature.  The original winter gate was a
cold-transfer fold (fit April-September); households that keep part of their winter were never used.

This script refits every fan component on the partial-winter simulations of v15_t_partial_winter.py
    gap : January joiners lose February      s2 : January joiners lose January      s3 : Jan/Feb joiners lose Jan-Feb
(one fit per simulation, all held households together) and predicts the hidden rows at several iteration counts,
with and without the lead features of v16_lead_features.py.

  --what fit   LightGBM only (run first, in its own process)
  --what eval  NumPy only: S10 and S11 on the hidden rows for every variant; heating marginal = frozen hurdle or the
               lead-aware one (v16); writes results/optimization_v17/fan/{sim}_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiments/results/optimization_v17/fan"
SIMS = {"gap": ((1,), (2,)), "s2": ((1,), (1,)), "s3": ((1, 2), (1, 2))}       # (join months of held households, hidden months)
BASE = ROOT / "optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base"
FOUR = ROOT / "optimized/four_mass_candidate/test/models/fan_energy/fan_energy__fan_four_mass_fixed5"
HALF = ROOT / "optimized/half_hour_candidate/models"
COOL = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
CLF_SCALE = (0.5, 1, 1.5, 2, 3)
Q_SCALE = (0.5, 1, 2)
Q_LEVELS = ["0.1", "0.3", "0.5", "0.7", "0.9"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def month_cap(sim):
    """Last month used for fitting in the forward folds (None = no cap)."""
    if sim == "fsep":
        return 8
    if sim.startswith("fw"):                              # fw{M}{a}{b}: fit months <= M, hidden months a..b (forward fold WITH a gap, v19)
        return int(sim[2])
    return None


def hidden_mask(train, sim):
    m = train.timestamp.dt.month.to_numpy()
    if sim == "fsep":                                     # forward September (fit January-August): the October-like month, all households
        return m == 9
    if sim.startswith("fw"):                              # only households with at least 14 days of history in the fitting months
        cap, a, b = int(sim[2]), int(sim[3]), int(sim[4])
        days = train[m <= cap].groupby("household_id").timestamp.apply(lambda v: v.dt.normalize().nunique())
        keep = train.household_id.map(days).fillna(0).to_numpy() >= 14
        return keep & (m >= a) & (m <= b)
    if sim.startswith("trunc"):                           # trunc0/1/2: one fold of the truncated-history simulation (households "joined in month s"; every row before s hidden)
        from experiments.v13_shift_stack2 import assignment
        fold, start = assignment(train)
        hh = train.household_id.to_numpy()
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        hstart = np.array([start.get(int(h), 0) for h in hh])
        return (hfold == int(sim[-1])) & (m < hstart)
    joins, months = SIMS[sim]
    hjoin = train.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    return np.isin(hjoin, joins) & np.isin(m, months)


def fit(a):
    import lightgbm as lgb
    from experiments.hurdle import load_features
    from experiments.v16_lead_features import ALL_LEADS, lead_features
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    xtr["half_hour_slot"] = train.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
    L = lead_features(train)[ALL_LEADS]
    y = train.fan_energy.to_numpy(float)
    ok = np.isfinite(y)
    cls = np.where(y == 0, 0, np.where(y == 5, 1, np.where(y == 30, 3, 2))).astype(np.int32)
    for sim in a.sims:
        D = OUT / sim
        D.mkdir(parents=True, exist_ok=True)
        hid = hidden_mask(train, sim)
        fitm = ok & ~hid
        if month_cap(sim):
            fitm = fitm & (train.timestamp.dt.month.to_numpy() <= month_cap(sim))
        np.save(D / "pos.npy", np.flatnonzero(hid))
        # ---- legacy fan hurdle (unchanged specification)
        if not (D / "base.npz").exists():
            spec = json.loads((BASE / "manifest.json").read_text())["spec"]
            X = xtr.loc[:, spec["features"]]
            params = dict(spec["parameters"], num_threads=a.threads)
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fitm], (y[fitm] > 0).astype(int), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]["classifier"]))
            bp = clf.predict(X[hid], num_threads=a.threads)
            fp = fitm & (np.nan_to_num(y) > 0)
            bq = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=spec["categorical_features"]),
                                            num_boost_round=int(spec["rounds"][str(al)])).predict(X[hid], num_threads=a.threads) for al in spec["levels"]])
            np.savez(D / "base.npz", bp=bp, bq=bq)
            log(sim, "legacy hurdle", f"{time.time()-t0:.0f}s")
        # ---- four-state classifier with the half-hour feature, with / without lead features
        contract = json.loads((HALF / "classifier.json").read_text())["contract"]
        names = lgb.Booster(model_file=str(HALF / "classifier.txt")).feature_name()
        for tag, X in (("clf", xtr.loc[:, names]), ("clf_lead", pd.concat([xtr.loc[:, names], L], axis=1))):
            if (D / f"{tag}.npy").exists() or tag not in a.parts:
                continue
            t0 = time.time()
            model = lgb.train(dict(contract["parameters"], num_threads=a.threads), lgb.Dataset(X[fitm], cls[fitm], categorical_feature=contract["categorical_features"]),
                              num_boost_round=int(round(contract["rounds"] * max(CLF_SCALE))))
            np.save(D / f"{tag}.npy", np.stack([model.predict(X[hid], num_iteration=int(round(contract["rounds"] * s)), num_threads=a.threads) for s in CLF_SCALE]))
            log(sim, tag, f"{time.time()-t0:.0f}s")
        # ---- interior quantiles (0 < fan < 30, fan != 5), with / without lead features
        qnames = lgb.Booster(model_file=str(FOUR / "q0.5.txt")).feature_name()
        inter = fitm & (cls == 2)
        for tag, X in (("q", xtr.loc[:, qnames]), ("q_lead", pd.concat([xtr.loc[:, qnames], L], axis=1))):
            if (D / f"{tag}.npy").exists() or tag not in a.parts:
                continue
            t0 = time.time()
            scales = tuple(x for x in Q_SCALE if x <= a.q_max)
            out = np.zeros((len(scales), int(hid.sum()), len(Q_LEVELS)))
            for j, lev in enumerate(Q_LEVELS):
                c = json.loads((FOUR / f"q{lev}.json").read_text())["contract"]
                model = lgb.train(dict(c["parameters"], num_threads=a.threads), lgb.Dataset(X[inter], y[inter], categorical_feature=c["categorical_features"]),
                                  num_boost_round=int(round(c["rounds"] * max(scales))))
                for i, s in enumerate(scales):
                    out[i, :, j] = model.predict(X[hid], num_iteration=int(round(c["rounds"] * s)), num_threads=a.threads)
            np.save(D / f"{tag}.npy", out)
            (D / f"{tag}_scales.json").write_text(json.dumps(scales))
            log(sim, tag, f"{time.time()-t0:.0f}s")
        # ---- cooling marginal (cos-only hurdle, as in the submitted fan)
        if not (D / "cool.npz").exists():
            spec = json.loads((COOL / "spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            yc = train.cooling_energy.to_numpy(float)
            fc = np.isfinite(yc) & ~hid & ((train.timestamp.dt.month.to_numpy() <= month_cap(sim)) if month_cap(sim) else True)
            params = dict(spec["parameters"], num_threads=a.threads)
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fc], (yc[fc] > 0).astype(int), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]["classifier"]))
            pc = clf.predict(X[hid], num_threads=a.threads)
            fp = fc & (np.nan_to_num(yc) > 0)
            qc = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], yc[fp], categorical_feature=spec["categorical_features"]),
                                            num_boost_round=int(spec["rounds"][str(al)])).predict(X[hid], num_threads=a.threads) for al in spec["levels"]])
            np.savez(D / "cool.npz", pc=pc, qc=qc)
            log(sim, "cooling marginal", f"{time.time()-t0:.0f}s")


def free_weight_predict(m):
    """m.predict with the mixture weight allowed above 0.5 (the frozen code asserts weight <= .5); everything else identical."""
    import inspect
    src = inspect.getsource(m.weighted_median).replace("(weight <= .5)", "(weight <= 1)")
    assert "(weight <= 1)" in src
    scope = dict(vars(m))
    exec(src, scope)
    wm, parent, math = scope["weighted_median"], m.parent, m.math

    def predict(context, energy, fan, model, weight):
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


def evaluate_trunc(a, sim, D, train, pos, hid, y, ok, ctx, tables, w, base, cool, qscales, m, pooled, free_predict, proc):
    """Households without any visible winter (the situation of the 134 test households without Q1 labels).

    Heating marginal = stage 1 or its recalibration (leave-households-out probabilities of v16_heat_recal_lead.py);
    the fan-follows-heating rule of the submitted recipe is applied with household types derived from the VISIBLE rows only.
    """
    from experiments.hurdle import mixture_median
    from experiments.v13_shift_stack2 import assignment
    V15, V16 = ROOT / "experiments/results/optimization_v15/heat", ROOT / "experiments/results/optimization_v16/heat"
    lv = json.loads((ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual/manifest.json").read_text())["spec"]["levels"]
    za, zl = np.load(V15 / "trunc_all.npz"), np.load(V16 / "trunc_all_lead_hsp_r2.npz")
    idx = np.searchsorted(za["pos"], pos)
    assert (za["pos"][idx] == pos).all() and (zl["pos"] == za["pos"]).all()
    sg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))  # noqa: E731
    cv_old = np.load(V16 / "lhho_cv_v13design_old.npz")["trunc"][idx]
    cv_new = np.load(V16 / "lhho_cv_v13design_lead_r2.npz")["trunc"][idx]
    heat = {"old_recal": (cv_old, za["q"][idx]), "old_recal+0.7": (sg(lg(cv_old) + 0.7), za["q"][idx]),
            "lead_r2_recal": (cv_new, zl["q"][idx]), "lead_r2_recal+0.7": (sg(lg(cv_new) + 0.7), zl["q"][idx])}
    # household types from the visible rows only (as v13_fan_heat_rule.py + v14 evidence)
    _, start = assignment(train)
    mon_all = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()[pos]
    ratio, share, use = np.full(len(pos), 1.07), np.ones(len(pos)), np.ones(len(pos), dtype=bool)
    types = {}
    for h in np.unique(hh):
        v = train[(train.household_id == h) & (mon_all >= start[int(h)])]
        ho = v[(v.heating_energy > 0) & (v.cooling_energy == 0) & v.fan_energy.notna()]
        r = (ho.fan_energy / ho.heating_energy).to_numpy()
        t = "U" if len(r) < 10 else ("F" if np.median(r) >= 0.9 else ("Z" if np.median(r) < 0.5 else "M"))
        if t == "U" and len(r) >= 1 and (r < 0.5).mean() >= 0.5:
            t = "Z"
        types[int(h)] = t
        sel = hh == h
        if t == "F":
            ratio[sel], share[sel] = float(np.clip(np.median(r), 0.9, 1.5)), 0.97
        use[sel] = t in ("F", "U")
    print(sim, "household types from visible rows:", {t: sum(v == t for v in types.values()) for t in "FUZM"}, flush=True)
    mon = mon_all[pos]
    P, Q = np.load(D / "clf.npy"), np.load(D / "q.npy")
    q1, rows = qscales.index(1), []
    if a.save_main:                                                    # only the submitted configuration; row-level outputs for v18_fan_regime.py
        ph, qh = heat["lead_r2_recal+0.7"]
        rule = np.round(np.clip(np.maximum(mixture_median(share * ph, ratio[:, None] * qh, lv), 0), 0, 30) * 4) / 4
        out = {}
        for ci in (CLF_SCALE.index(1), len(CLF_SCALE) - 1):
            p = P[ci] / P[ci].sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": Q[q1]}
            energy = {"cooling": (cool["pc"], cool["qc"]), "heating": (ph, qh)}
            out[f"s10_x{CLF_SCALE[ci]}"] = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            out[f"s11_x{CLF_SCALE[ci]}"] = proc(m.predict(ctx, energy, fan, tables, w)[0])
        np.savez(D / "main_rows.npz", pos=pos, ph=ph, pc=cool["pc"], rule=rule, use=use, weight=w, heat_median=mixture_median(ph, qh, lv), **out)
        log(sim, "saved main_rows.npz")
        return
    for htag, (ph, qh) in heat.items():
        rule = np.round(np.clip(np.maximum(mixture_median(share * ph, ratio[:, None] * qh, lv), 0), 0, 30) * 4) / 4
        for ci in (CLF_SCALE.index(1), len(CLF_SCALE) - 1):
            p = P[ci] / P[ci].sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": Q[q1]}
            energy = {"cooling": (cool["pc"], cool["qc"]), "heating": (ph, qh)}
            s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            pact = 1 - (1 - ph) * (1 - cool["pc"])
            for wmul in (0.0, 0.5, 1.0, 1.4, 1.8, "act0.75", "act1.0", "act1.5"):
                if isinstance(wmul, str):                              # weight proportional to the predicted activity of the row
                    s11 = proc(free_predict(ctx, energy, fan, tables, np.minimum(2 * w * float(wmul[3:]) * pact, 0.98)))
                else:
                    s11 = s10 if wmul == 0 else proc(m.predict(ctx, energy, fan, tables, w)[0] if wmul == 1.0 else free_predict(ctx, energy, fan, tables, np.minimum(w * wmul, 0.98)))
                final = np.where(use, np.maximum(s11, rule), s11)
                r = {"heat": htag, "clf_x": CLF_SCALE[ci], "wmul": str(wmul)}
                for name, mm in (("JanMar", mon <= 3), ("AprMay", np.isin(mon, [4, 5]))):
                    o = ok & mm
                    if o.sum():
                        r[f"{name}_S11"], r[f"{name}_S11+rule"] = float(np.abs(y - s11)[o].mean()), float(np.abs(y - final)[o].mean())
                rows.append(r)
                log(sim, json.dumps(r))
    (D / "eval.json").write_text(json.dumps(rows, indent=1))
    tab = pd.DataFrame(rows)
    for col in ("JanMar_S11", "JanMar_S11+rule", "AprMay_S11+rule"):
        if col in tab:
            print(col)
            print(tab.pivot_table(index=["heat", "clf_x"], columns="wmul", values=col).round(4).to_string(), flush=True)


def evaluate(a):
    from experiments import v10_conditional_confidence as m
    parent, math = m.parent, m.math
    pooled = parent.legacy_functions()["pooled_median"]
    free_predict = free_weight_predict(m)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    heat_files = {"frozen": ROOT / "experiments/results/optimization_v13/shift_stack/stage1_partial_winter_heating.npz",
                  "lead_r2": ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz"}
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = train.fan_energy.to_numpy(float)[pos]
        ok = np.isfinite(y)
        cov = parent.COVARIATES
        fitf = train.loc[~hid & ((train.timestamp.dt.month.to_numpy() <= month_cap(sim)) if month_cap(sim) else True), cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        qscales = tuple(json.loads((D / "q_scales.json").read_text()))
        if sim.startswith("trunc"):
            evaluate_trunc(a, sim, D, train, pos, hid, y, ok, ctx, tables, w, base, cool, qscales, m, pooled, free_predict, proc)
            continue
        heat = {}
        if sim == "fsep":
            for k, f in (("frozen", ROOT / "experiments/results/optimization_v13/shift_stack/stage1_forward_sep_heating_energy.npz"), ("lead_r2", ROOT / "experiments/results/optimization_v16/heat/sep_lead_r2.npz")):
                z = np.load(f)
                assert (z["pos"] == pos).all()
                heat[k] = (z["prob"], z["q"])
        else:
            for k, f in heat_files.items():
                z = np.load(f)
                assert (z[f"{sim}_pos"] == pos).all()
                heat[k] = (z[f"{sim}_prob"], z[f"{sim}_q"])
        Q = {t: np.load(D / f"{t}.npy") for t in ("q", "q_lead") if (D / f"{t}.npy").exists()}
        P = {t: np.load(D / f"{t}.npy") for t in ("clf", "clf_lead") if (D / f"{t}.npy").exists()}
        rows = []

        def run(ptag, ci, qtag, qi, htag, wmul=1.0):
            """wmul = 1: frozen weight .5 n / (n + 672);  wmul = c: 2c times that (cap c instead of .5)"""
            p = P[ptag][ci]
            p = p / p.sum(axis=1, keepdims=True)
            q = Q[qtag][qi]
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
            s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            energy = {"cooling": (cool["pc"], cool["qc"]), "heating": heat[htag]}
            s11 = proc(m.predict(ctx, energy, fan, tables, w)[0] if wmul == 1.0 else free_predict(ctx, energy, fan, tables, np.minimum(w * wmul, 0.98)))
            r = {"clf": ptag, "clf_x": CLF_SCALE[ci], "q": qtag, "q_x": qscales[qi], "heat": htag, "wmul": wmul,
                 "S10": float(np.abs(y - s10)[ok].mean()), "S11": float(np.abs(y - s11)[ok].mean())}
            rows.append(r)
            log(sim, json.dumps(r))
            return s11

        i1, q1 = CLF_SCALE.index(1), qscales.index(1)
        if a.scan_active:                                              # weight of the conditional layer proportional to the predicted activity of the row
            rows2 = []
            ph, pc = heat["lead_r2"][0], cool["pc"]
            pact = 1 - (1 - ph) * (1 - pc)
            hh_ = train.household_id.to_numpy()[pos]
            for ci in (i1, len(CLF_SCALE) - 1):
                p = P["clf"][ci] / P["clf"][ci].sum(axis=1, keepdims=True)
                fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": Q["q"][q1]}
                energy = {"cooling": (cool["pc"], cool["qc"]), "heating": heat["lead_r2"]}
                preds = {"S10": proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]])), "uniform x1.0": proc(m.predict(ctx, energy, fan, tables, w)[0])}
                for c in (0.5, 0.75, 1.0, 1.5):
                    preds[f"active x{c}"] = proc(free_predict(ctx, energy, fan, tables, np.minimum(2 * w * c * pact, 0.98)))
                for c in (0.75, 1.0):
                    preds[f"heat-only x{c}"] = proc(free_predict(ctx, energy, fan, tables, np.minimum(2 * w * c * ph, 0.98)))
                for k, v in preds.items():
                    d = pd.Series(np.abs(y - v)[ok]).groupby(hh_[ok]).mean()
                    rows2.append({"clf_x": CLF_SCALE[ci], "weight": k, "MAE": float(np.abs(y - v)[ok].mean()), "hh_mean": float(d.mean()), "hh_median": float(d.median())})
                    np.save(D / f"pred_x{CLF_SCALE[ci]}_{k.replace(' ', '_')}.npy", v)
                ref = np.abs(y - preds["uniform x1.0"])
                for k, v in preds.items():
                    d = pd.Series((np.abs(y - v) - ref)[ok]).groupby(hh_[ok]).mean()
                    rows2[[i for i, r in enumerate(rows2) if r["clf_x"] == CLF_SCALE[ci] and r["weight"] == k][0]].update({"hh_better_than_uniform": int((d < 0).sum()), "hh_worse": int((d > 0).sum()), "hh_se": float(d.std() / np.sqrt(len(d)))})
            print(pd.DataFrame(rows2).round(4).to_string(), flush=True)
            (D / "eval_active.json").write_text(json.dumps(rows2, indent=1))
            continue
        if a.scan_weights:                                             # weight of the conditional layer x classifier rounds x heating marginal
            for htag in ("lead_r2", "frozen"):
                for ci in (i1, len(CLF_SCALE) - 1):
                    for wmul in (0.2, 0.4, 0.6, 0.8, 1.0):
                        run("clf", ci, "q", q1, htag, wmul)
            (D / "eval_weights.json").write_text(json.dumps(rows, indent=1))
            tab = pd.DataFrame(rows)
            print(tab.pivot_table(index=["heat", "clf_x"], columns="wmul", values="S11").round(4).to_string(), flush=True)
            print("S10:", tab.groupby("clf_x").S10.first().round(4).to_dict(), flush=True)
            continue
        ref = run("clf", i1, "q", q1, "frozen")                       # the submitted configuration with the frozen heating marginal
        np.save(D / "s11_reference.npy", ref)
        run("clf", i1, "q", q1, "lead_r2")                            # v16: only the heating marginal changes
        for ci in range(len(CLF_SCALE)):                              # classifier rounds
            if ci != i1:
                run("clf", ci, "q", q1, "lead_r2")
        if "clf_lead" in P:                                            # lead features in the classifier
            for ci in range(len(CLF_SCALE)):
                run("clf_lead", ci, "q", q1, "lead_r2")
        for qi in range(len(qscales)):                                 # interior-quantile rounds
            if qi != q1:
                run("clf", i1, "q", qi, "lead_r2")
        if "q_lead" in Q:
            for qi in range(len(qscales)):
                run("clf_lead" if "clf_lead" in P else "clf", i1, "q_lead", qi, "lead_r2")
        for wmul in (0.6, 1.3, 1.6, 1.9):                               # weight of the conditional layer: cap .3 / .65 / .8 / .95 instead of .5
            run("clf", i1, "q", q1, "lead_r2", wmul)
        (D / "eval.json").write_text(json.dumps(rows, indent=1))
        print(pd.DataFrame(rows).round(4).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["fit", "eval"], required=True)
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--parts", nargs="+", default=["clf", "clf_lead", "q", "q_lead"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--scan-weights", action="store_true")
    ap.add_argument("--scan-active", action="store_true")
    ap.add_argument("--save-main", action="store_true", help="trunc folds: save the row-level outputs of the submitted configuration only")
    ap.add_argument("--q-max", type=float, default=2.0, help="largest multiple of the frozen interior-quantile rounds to fit")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (fit if a.what == "fit" else evaluate)(a)


if __name__ == "__main__":
    main()
