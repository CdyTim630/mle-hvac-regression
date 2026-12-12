"""v16: heating and fan columns from the lead-aware heating chain (future heat-setpoint features).

Base = the best file (October climate-aware recalibration +0.35, November-December v13 recalibration +0.7 for the
households without Q1 labels; frozen stage 1 for the 66 households with Q1 labels).  The script first rebuilds the
base heating and fan columns from their recipe and requires an exact match, then swaps the heating inputs:

  --noq1 lead : households without Q1 labels: probability = lead-aware recalibration (v16_heat_recal_lead.py) in the
                same design as the base uses in that month (October: climate-aware, all simulations;
                November-December: v13 design, blind simulation) + the same late-joiner logit shifts as the base
                (October --oct-shift, November-December --nd-shift, households that joined May or later),
                positive quantiles = lead-aware stage 1
  --q1 lead   : households with Q1 labels: probability and quantiles = lead-aware stage 1 (v16_heat_stage1_lead.py)
  (default for both: keep the base)

heating = mixture median;  fan = S11 conditional fan re-derived with the new heating probability and quantiles,
then the fan-follows-heating rule for the no-Q1 households of type F / U (exactly the two steps of the base).
Indoor temperature and cooling are never touched; rows of a group that is not selected keep the base values.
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
from experiments.hurdle import mixture_median  # noqa: E402
from experiments.v13_fan_heat_rule import household_types  # noqa: E402
from experiments.v14_fan_type_evidence import evidence  # noqa: E402
from experiments.v15_october_heat import COMP, F, O, logit, rule_fan  # noqa: E402

V15 = ROOT / "experiments/results/optimization_v15/heat"
V16 = ROOT / "experiments/results/optimization_v16/heat"
BASE = ROOT / "optimized/v15/submission_v15b_HF_oct_climate_s035.csv"
sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def s11_fan(heat_prob, heat_q, clf_p=None, wmul=None, pool=None):
    """S11 conditional fan with a heating probability / positive quantiles for every test row (cos-only cooling, as in the base).

    clf_p : optional replacement of the four-state classifier probabilities (v17: more rounds)
    wmul  : optional per-row multiplier of the conditional-layer weight .5 n / (n + 672) (v17: winter folds prefer less)
    pool  : optional weight of the legacy fan hurdle inside S10 (frozen .25; v18_fan_pool.py: winter folds prefer 0)
    """
    from experiments import v10_conditional_confidence_candidate as cand
    train, test, fit = cand.data()
    energy, fan, frame, rawbaseline = cand.controls(train, test)
    context = test[cand.parent.COVARIATES].reset_index(drop=True)
    weight = np.load(cand.OUT / "query_weight.npy")
    with np.load(cand.OUT / "tables.npz") as z:
        tables = {k: z[k] for k in z.files}
    cool = COMP / "cooling_energy__hurdle_thermal__cosonly"
    e2 = dict(energy, heating=(heat_prob, heat_q), cooling=(np.load(cool / "probability.npy"), np.load(cool / "quantiles.npy")))
    if clf_p is not None:
        fan = dict(fan, p=clf_p / clf_p.sum(axis=1, keepdims=True))
    if pool is not None:
        from experiments.v18_fan_pool import custom_predict
        pred = custom_predict(cand.m, pool)(context, e2, fan, tables, np.minimum(weight * (1.0 if wmul is None else wmul), 0.98))
    elif wmul is None:
        pred, _ = cand.m.predict(context, e2, fan, tables, weight)
    else:
        w2 = weight * wmul
        if (w2 <= 0.5).all():
            pred, _ = cand.m.predict(context, e2, fan, tables, w2)
        else:
            from experiments.v17_fan_fold import free_weight_predict
            pred = free_weight_predict(cand.m)(context, e2, fan, tables, np.minimum(w2, 0.98))
    return np.rint(pred * 4) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", required=True)
    ap.add_argument("--noq1", choices=["base", "lead"], default="base")
    ap.add_argument("--q1", choices=["frozen", "lead"], default="frozen")
    ap.add_argument("--oct-shift", type=float, default=0.35)
    ap.add_argument("--nd-shift", type=float, default=0.7)
    ap.add_argument("--recal-oct", default="p_recal_lead_test.npy", help="lead-aware recalibrated probability for October (file in results/optimization_v16/heat)")
    ap.add_argument("--recal-nd", default="p_recal_v13design_lead_test.npy", help="the same for November-December")
    ap.add_argument("--noq1-quantiles", choices=["lead", "frozen"], default="lead")
    ap.add_argument("--columns", default="HF")
    ap.add_argument("--fan-clf-scale", type=float, default=0, help="v17: four-state fan classifier with this multiple of the frozen 432 rounds (file results/optimization_v17/fan/test_clf.npz); 0 = frozen")
    ap.add_argument("--fan-wmul-q1", type=float, default=1.0, help="v17: multiplier of the conditional-layer weight for the Q1 households")
    ap.add_argument("--fan-wmul-noq1", type=float, default=1.0, help="v17: the same for the households without Q1 labels")
    ap.add_argument("--fan-clf-groups", default="q1", help="households that get the classifier with more rounds: q1 | noq1 | all")
    ap.add_argument("--fan-active-q1", type=float, default=0, help="v17: Q1 households: conditional-layer weight = 2 c x frozen weight x predicted activity 1-(1-p_heat)(1-p_cool); 0 = off (c = 0.75 from the winter folds)")
    ap.add_argument("--fan-active-noq1", type=float, default=0, help="v17: the same for the households without Q1 labels")
    ap.add_argument("--fan-months", type=int, nargs="+", default=[11, 12], help="months in which the v17 weight settings apply (the winter folds say nothing about October; forward September prefers the frozen weight)")
    ap.add_argument("--fan-clf-months", type=int, nargs="+", default=None, help="months in which the classifier with more rounds is used (default: --fan-months)")
    ap.add_argument("--fan-clf-file", default="test_clf.npz", help="v18: classifier probabilities file in results/optimization_v17/fan (test_clf_x6.npz holds scales 1 / 3 / 6)")
    ap.add_argument("--fan-clf-scale-rest", type=float, default=0, help="v18: classifier scale for the rows outside --fan-clf-groups / --fan-clf-months (0 = frozen 432 rounds)")
    ap.add_argument("--fan-pool-q1", type=float, default=None, help="v18: weight of the legacy fan hurdle inside S10 for the Q1 households in --fan-months (frozen .25; winter folds prefer 0)")
    ap.add_argument("--stage1-tag", default="", help="suffix of the lead-aware stage-1 test file, e.g. _r2")
    ap.add_argument("--q1-tag-nd", default=None, help="stage-1 suffix for the Q1 households in November-December (default: --stage1-tag), e.g. _r2_cos")
    ap.add_argument("--noq1-tag-nd", default=None, help="stage-1 suffix of the quantiles of the no-Q1 households in November-December (default: --stage1-tag); must match --recal-nd")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    has_q1 = np.load(O / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    join = test.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    late = join >= 5
    lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    quant = lambda v: np.round(np.clip(np.maximum(v, 0), 0, 60) * 4) / 4  # noqa: E731
    p_frozen, q_frozen = np.load(F / "probability.npy"), np.load(F / "quantiles.npy")
    # ---- the base recipe
    p_base = np.where(has_q1, p_frozen, np.load(O / "p_heat_late_shift70_j5.npy"))
    octo = ~has_q1 & (tm == 10)
    p_base[octo] = sig(logit(np.load(V15 / "p_recal_climate_test.npy")) + np.where(late, 0.35, 0.0))[octo]
    info = household_types(train)
    low, hist = evidence(train)
    info = info.join(low).join(hist).fillna({"heat_rows": 0})
    info.loc[(info.type == "U") & (info.heat_rows >= 1) & (info.low_share >= 0.5), "type"] = "Z"
    b = pd.read_csv(a.base, dtype=str)
    assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    heat0, fan0 = b.heating_energy.astype(float).to_numpy(), b.fan_energy.astype(float).to_numpy()
    assert np.array_equal(quant(mixture_median(p_base, q_frozen, lv)), heat0), "base heating is not reproduced"
    pre0 = s11_fan(p_base, q_frozen)
    assert np.array_equal(rule_fan(pre0, p_base, q_frozen, lv, test, info, has_q1), fan0), "base fan is not reproduced"
    # ---- new heating inputs
    def stage1(tag_nd):
        """lead-aware stage 1: --stage1-tag in October, tag_nd in November-December"""
        zo, zn = np.load(V16 / f"test_lead{a.stage1_tag}.npz"), np.load(V16 / f"test_lead{a.stage1_tag if tag_nd is None else tag_nd}.npz")
        assert (zo["ids"] == test.id.to_numpy()).all() and (zn["ids"] == test.id.to_numpy()).all()
        return np.where(tm == 10, zo["prob"], zn["prob"]), np.where((tm == 10)[:, None], zo["q"], zn["q"])

    zq1, znq = stage1(a.q1_tag_nd), stage1(a.noq1_tag_nd)
    p_new, q_new = p_base.copy(), q_frozen.copy()
    sel = np.zeros(len(test), dtype=bool)
    if a.noq1 == "lead":
        shift = np.where(late, np.where(tm == 10, a.oct_shift, a.nd_shift), 0.0)
        recal = np.where(tm == 10, np.load(V16 / a.recal_oct), np.load(V16 / a.recal_nd))
        p_new[~has_q1] = sig(logit(recal) + shift)[~has_q1]
        if a.noq1_quantiles == "lead":
            q_new[~has_q1] = znq[1][~has_q1]
        sel |= ~has_q1
    if a.q1 == "lead":
        p_new[has_q1], q_new[has_q1] = zq1[0][has_q1], zq1[1][has_q1]
        sel |= has_q1
    heat = np.where(sel, quant(mixture_median(p_new, q_new, lv)), heat0)
    fan = fan0
    v17 = a.fan_clf_scale > 0 or a.fan_clf_scale_rest > 0 or a.fan_pool_q1 is not None or a.fan_wmul_q1 != 1.0 or a.fan_wmul_noq1 != 1.0 or a.fan_active_q1 > 0 or a.fan_active_noq1 > 0
    if "F" in a.columns:
        pre = s11_fan(p_new, q_new)
        assert np.array_equal(pre[~sel], pre0[~sel]), "S11 fan changed outside the selected households"
        if v17:
            inm = np.isin(tm, a.fan_months)
            clf_p = None
            if a.fan_clf_scale > 0 or a.fan_clf_scale_rest > 0:
                zc = np.load(ROOT / "experiments/results/optimization_v17/fan" / a.fan_clf_file)
                assert (zc["ids"] == test.id.to_numpy()).all()
                scales = [float(x) for x in zc["scales"]]
                clf_old = zc["p"][scales.index(1.0)]
                clf_new = zc["p"][scales.index(a.fan_clf_scale)] if a.fan_clf_scale > 0 else clf_old
                clf_rest = zc["p"][scales.index(a.fan_clf_scale_rest)] if a.fan_clf_scale_rest > 0 else clf_old
                grp = has_q1 if a.fan_clf_groups == "q1" else (~has_q1 if a.fan_clf_groups == "noq1" else np.ones(len(test), dtype=bool))
                inc = np.isin(tm, a.fan_clf_months or a.fan_months)
                clf_p = np.where((grp & inc)[:, None], clf_new, clf_rest)
            wmul = np.where(inm, np.where(has_q1, a.fan_wmul_q1, a.fan_wmul_noq1), 1.0)
            pact = 1 - (1 - p_new) * (1 - np.load(COMP / "cooling_energy__hurdle_thermal__cosonly" / "probability.npy"))
            if a.fan_active_q1 > 0:
                wmul = np.where(inm & has_q1, 2 * a.fan_active_q1 * pact, wmul)
            if a.fan_active_noq1 > 0:
                wmul = np.where(inm & ~has_q1, 2 * a.fan_active_noq1 * pact, wmul)
            pre_v17 = s11_fan(p_new, q_new, clf_p, wmul)
            if a.fan_pool_q1 is not None:
                pre_v17 = np.where(inm & has_q1, s11_fan(p_new, q_new, clf_p, wmul, pool=a.fan_pool_q1), pre_v17)
            touched = inm | np.isin(tm, a.fan_clf_months or a.fan_months) | (a.fan_clf_scale_rest > 0)
            assert np.array_equal(pre_v17[~touched], pre[~touched]), "v17 fan settings changed rows outside the selected months"
            pre = pre_v17
            sel = sel | (pre != pre0)
        fan = np.where(sel, rule_fan(pre, p_new, q_new, lv, test, info, has_q1), fan0)
    b["heating_energy"] = ["%g" % v for v in heat]
    b["fan_energy"] = ["%g" % v for v in fan]
    b.to_csv(a.out, index=False)
    n = len(test)
    rep = {"noq1": a.noq1, "q1": a.q1, "stage1_tag": a.stage1_tag, "q1_tag_nd": a.q1_tag_nd, "noq1_tag_nd": a.noq1_tag_nd, "oct_shift": a.oct_shift, "nd_shift": a.nd_shift, "recal_oct": a.recal_oct, "recal_nd": a.recal_nd, "noq1_quantiles": a.noq1_quantiles, "columns": a.columns,
           "fan_clf_scale": a.fan_clf_scale, "fan_clf_file": a.fan_clf_file, "fan_clf_scale_rest": a.fan_clf_scale_rest, "fan_pool_q1": a.fan_pool_q1, "fan_clf_groups": a.fan_clf_groups, "fan_wmul_q1": a.fan_wmul_q1, "fan_wmul_noq1": a.fan_wmul_noq1, "fan_active_q1": a.fan_active_q1, "fan_active_noq1": a.fan_active_noq1, "fan_months": a.fan_months, "fan_clf_months": a.fan_clf_months}
    for name, g in (("q1", has_q1), ("noq1", ~has_q1)):
        for mo in (10, 11, 12):
            m = g & (tm == mo)
            rep[f"{name}_{mo}"] = {"heat_mean_old": float(heat0[m].mean()), "heat_mean_new": float(heat[m].mean()), "heat_on_old": float((heat0[m] > 0).mean()), "heat_on_new": float((heat[m] > 0).mean()),
                                   "fan_mean_old": float(fan0[m].mean()), "fan_mean_new": float(fan[m].mean()), "p_mean_old": float(p_base[m].mean()), "p_mean_new": float(p_new[m].mean())}
        rep[f"{name}_moved_score_units"] = {"heating": float(0.2 * np.abs(heat - heat0)[g].sum() / n), "fan": float(0.2 * np.abs(fan - fan0)[g].sum() / n)}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
