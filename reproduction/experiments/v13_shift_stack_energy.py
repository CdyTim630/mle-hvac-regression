"""v13 shift-simulation stacking for a hurdle energy target (heating first).

Same idea as v13_shift_stack.py: refit the frozen hurdle component on April-September only,
predict January-March for the 66 households with Q1 labels (their cold season is hidden from the
stage-1 fit), then learn the stage-1 error across households with a small L1 GBM and apply it to
test households that have no Q1 labels.

Stage-2 inputs: weather / setpoint / thermal-state features, the stage-1 occurrence probability,
positive quantiles and mixture median, and the blind indoor-temperature tree-ensemble prediction
relative to the setpoints (from v13_shift_stack.py).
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
from experiments.hurdle import load_features, mixture_median  # noqa: E402
from experiments.v13_shift_stack import S2_BASE, STAGE2, STAGE2_ROUNDS, OUT, tree_ensemble, full_tree_ensemble, HS, CS  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models"
CAPS = {"heating_energy": 60.0, "cooling_energy": 60.0}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def frame(X, prob, q, med, t_pred):
    d = X.loc[:, S2_BASE].copy()
    d["s_prob"] = prob
    for j in range(q.shape[1]):
        d[f"s_q{j}"] = q[:, j]
    d["s_med"] = med
    d["t_m_hsp"] = t_pred - X[HS].to_numpy()
    d["csp_m_t"] = X[CS].to_numpy() - t_pred
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="heating_energy")
    ap.add_argument("--component", default="heating_energy__hurdle_thermal_noannual")
    ap.add_argument("--base", default=str(ROOT / "optimized/v13/submission_v13_T_noannual_ensemble.csv"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mode", default="recal", choices=["residual", "recal"],
                    help="residual: L1 correction of the mixture median (no gain in LHHO); "
                         "recal: stage-2 binary model recalibrates the occurrence probability, quantiles unchanged")
    a = ap.parse_args()
    target = a.target
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    spec = json.loads((FROZEN / target / a.component / "manifest.json").read_text())["spec"]
    feats, cats, levels = spec["features"], spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    m = train.timestamp.dt.month.to_numpy()
    y_all = train[target].to_numpy(float)
    ok_all = ~np.isnan(y_all)
    fit, q1 = (m >= 4) & ok_all, (m <= 3)
    pos = np.flatnonzero(q1)
    path = OUT / f"stage1_blind_q1_{target}.npz"
    if path.exists():
        z = np.load(path)
        prob, q = z["prob"], z["q"]
    else:
        X = xtr.loc[:, feats]
        t0 = time.time()
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y_all[fit] > 0).astype(int), categorical_feature=cats),
                        num_boost_round=int(spec["rounds"]["classifier"]))
        prob = clf.predict(X[q1], num_threads=a.threads)
        fp = fit & (np.nan_to_num(y_all) > 0)
        qs = []
        for alpha in levels:
            mq = lgb.train(dict(params, objective="quantile", alpha=alpha), lgb.Dataset(X[fp], y_all[fp], categorical_feature=cats),
                           num_boost_round=int(spec["rounds"][str(alpha)]))
            qs.append(mq.predict(X[q1], num_threads=a.threads))
        q = np.column_stack(qs)
        np.savez(path, prob=prob, q=q, pos=pos)
        log("blind hurdle fitted", f"{time.time()-t0:.0f}s")
    med = np.maximum(mixture_median(prob, q, levels), 0)
    tz = np.load(OUT / "stage1_blind_q1.npz")
    assert (tz["pos"] == pos).all()
    t_blind = tree_ensemble(tz["sp"], tz["tr"], tz["local"], tz["avail"])
    Xq = xtr.iloc[pos]
    D = frame(Xq, prob, q, med, t_blind)
    y = y_all[pos]
    ok = ~np.isnan(y)
    hh = train.household_id.to_numpy()[pos]
    mon = m[pos]
    if a.mode == "recal":
        return recalibrate(a, target, D, prob, q, levels, y, ok, hh, mon, train, test, xte)
    e = y - med
    p2 = dict(STAGE2, num_threads=a.threads)
    cv = np.zeros(len(D))
    for B in np.array_split(np.random.RandomState(1).permutation(np.unique(hh)), 5):
        te_ = np.isin(hh, B)
        g = lgb.train(p2, lgb.Dataset(D[~te_ & ok], e[~te_ & ok]), num_boost_round=STAGE2_ROUNDS)
        cv[te_] = g.predict(D[te_])
    quant = lambda v: np.round(np.clip(v, 0, CAPS[target]) * 4) / 4  # noqa: E731
    s1e, s2e = np.abs(y - quant(med)), np.abs(y - quant(med + cv))
    report = {"stage1_blind_mae": float(s1e[ok].mean()), "stage2_lhho_mae": float(s2e[ok].mean()),
              "by_month": {int(k): {"stage1": float(s1e[ok & (mon == k)].mean()), "stage2": float(s2e[ok & (mon == k)].mean())} for k in [1, 2, 3]},
              "rate_true": float((y[ok] > 0).mean()), "rate_stage1": float((quant(med)[ok] > 0).mean()), "rate_stage2": float((quant(med + cv)[ok] > 0).mean())}
    log(json.dumps(report))
    model = lgb.train(p2, lgb.Dataset(D[ok], e[ok]), num_boost_round=STAGE2_ROUNDS)
    model.save_model(str(OUT / f"stage2_{target}.txt"))
    comp = FROZEN / target / a.component
    prob_f, q_f = np.load(comp / "probability.npy"), np.load(comp / "quantiles.npy")
    med_f = np.maximum(mixture_median(prob_f, q_f, levels), 0)
    t_full = full_tree_ensemble(test, xte, train)
    g = model.predict(frame(xte, prob_f, q_f, med_f, t_full))
    has_q1 = test.household_id.isin(np.unique(hh)).to_numpy()
    base = pd.read_csv(a.base)
    assert (base.id.to_numpy() == test.id.to_numpy()).all()
    assert np.abs(quant(med_f) - base[target].to_numpy()).max() < 1e-9, "base column is not the frozen component"
    tm = test.timestamp.dt.month.to_numpy()
    new_noq1 = np.where(has_q1, base[target].to_numpy(), quant(med_f + g))
    report["test"] = {"mean_base_by_month": {int(k): float(base[target].to_numpy()[tm == k].mean()) for k in [10, 11, 12]},
                      "mean_new_noq1_by_month": {int(k): float(new_noq1[tm == k].mean()) for k in [10, 11, 12]},
                      "rate_base": float((base[target] > 0).mean()), "rate_new": float((new_noq1 > 0).mean())}
    log(json.dumps(report["test"]))
    np.save(OUT / f"{target}_shift_noq1.npy", new_noq1)
    np.save(OUT / f"{target}_shift_all.npy", quant(med_f + g))
    np.save(OUT / f"g_{target}_test.npy", g)
    (OUT / f"{target}_report.json").write_text(json.dumps(report, indent=1))


def add_logit(D):
    D = D.copy()
    pr = np.clip(D["s_prob"].to_numpy(), 1e-6, 1 - 1e-6)
    D["s_logit"] = np.log(pr / (1 - pr))
    return D.drop(columns=["s_med"])


def recalibrate(a, target, D, prob, q, levels, y, ok, hh, mon, train, test, xte):
    """Stage-2 occurrence recalibration under the simulated season shift (LHHO 2.036 -> 2.002 for heating)."""
    D = add_logit(D)
    pb = dict(STAGE2, objective="binary", num_threads=a.threads)
    rounds = 300
    cv = np.zeros(len(D))
    seeds = (1, 2)
    for s_ in seeds:
        for B in np.array_split(np.random.RandomState(s_).permutation(np.unique(hh)), 5):
            te_ = np.isin(hh, B)
            g = lgb.train(pb, lgb.Dataset(D[~te_ & ok], (y[~te_ & ok] > 0).astype(int)), num_boost_round=rounds)
            cv[te_] += g.predict(D[te_]) / len(seeds)
    quant = lambda v: np.round(np.clip(v, 0, CAPS[target]) * 4) / 4  # noqa: E731
    s1 = quant(np.maximum(mixture_median(prob, q, levels), 0))
    s2 = quant(np.maximum(mixture_median(cv, q, levels), 0))
    report = {"mode": "recal", "stage1_blind_mae": float(np.abs(y - s1)[ok].mean()), "stage2_lhho_mae": float(np.abs(y - s2)[ok].mean()),
              "by_month": {int(k): {"stage1": float(np.abs(y - s1)[ok & (mon == k)].mean()), "stage2": float(np.abs(y - s2)[ok & (mon == k)].mean())} for k in [1, 2, 3]},
              "rate_true": float((y[ok] > 0).mean()), "mean_p_stage1": float(prob[ok].mean()), "mean_p_stage2": float(cv[ok].mean())}
    log(json.dumps(report))
    model = lgb.train(pb, lgb.Dataset(D[ok], (y[ok] > 0).astype(int)), num_boost_round=rounds)
    model.save_model(str(OUT / f"stage2_recal_{target}.txt"))
    comp = FROZEN / target / a.component
    prob_f, q_f = np.load(comp / "probability.npy"), np.load(comp / "quantiles.npy")
    med_f = np.maximum(mixture_median(prob_f, q_f, levels), 0)
    t_full = full_tree_ensemble(test, xte, train)
    p_new = model.predict(add_logit(frame(xte, prob_f, q_f, med_f, t_full)))
    has_q1 = test.household_id.isin(np.unique(hh)).to_numpy()
    base = pd.read_csv(a.base)
    assert (base.id.to_numpy() == test.id.to_numpy()).all()
    assert np.abs(quant(med_f) - base[target].to_numpy()).max() < 1e-9, "base column is not the frozen component"
    new_all = quant(np.maximum(mixture_median(p_new, q_f, levels), 0))
    new_noq1 = np.where(has_q1, base[target].to_numpy(), new_all)
    tm = test.timestamp.dt.month.to_numpy()
    report["test"] = {"mean_p_full": float(prob_f.mean()), "mean_p_recal_noq1": float(p_new[~has_q1].mean()), "mean_p_full_noq1": float(prob_f[~has_q1].mean()),
                      "mean_p_recal_q1": float(p_new[has_q1].mean()), "mean_p_full_q1": float(prob_f[has_q1].mean()),
                      "mean_base_by_month": {int(k): float(base[target].to_numpy()[tm == k].mean()) for k in [10, 11, 12]},
                      "mean_new_noq1_by_month": {int(k): float(new_noq1[tm == k].mean()) for k in [10, 11, 12]},
                      "rate_base": float((base[target] > 0).mean()), "rate_new_noq1": float((new_noq1 > 0).mean())}
    log(json.dumps(report["test"]))
    np.save(OUT / f"{target}_recal_noq1.npy", new_noq1)
    np.save(OUT / f"{target}_recal_all.npy", new_all)
    np.save(OUT / f"p_recal_{target}_test.npy", p_new)
    (OUT / f"{target}_recal_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
