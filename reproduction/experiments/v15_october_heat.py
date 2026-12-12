"""v15: heating (and the fan that follows it) by season for households without Q1 labels.

The submitted heating probability for these households is the v13 winter recalibration plus a +0.7 late-joiner logit
shift, applied to all of October-December.  Two leave-households-out simulations show that this over-calls in a
transition month, in the same way as the indoor-temperature correction that had to be switched off in October
(Public -0.0028):
  forward September (fit January-August)            heating MAE  raw 0.082 | submitted recipe 0.148 | climate-aware 0.083
  truncated households, hidden April / May          raw 1.086 / 0.759 | submitted 1.251 / 0.937 | climate-aware 1.105 / 0.764
while in the hidden January-March rows the climate-aware recalibration is as good as the v13 one (2.258 vs 2.274).

For the selected months (default: October) and households without Q1 labels:
  heating probability = --source + --oct-shift (logit; households that joined May or later, as in the submitted recipe)
        climate : climate-aware recalibration of v15_heat_recal_climate.py
        stage1  : frozen classifier without recalibration
        average : logit average of the v13 recalibration and the climate-aware one (LHHO January-March 2.254 at +0.3)
  heating             = mixture median with the frozen positive quantiles (unchanged)
  fan                 = the same two steps as the submitted file, fed with the new probability:
                        S11 conditional fan re-derived from it (v13_fan_recal.py machinery, cos-only cooling),
                        then the fan-follows-heating rule with the per-row type evidence of v14_fan_type_evidence.py
--also "11,12:average:0.7" adds further month groups in the same run.

Checks: with the submitted probability the script must reproduce the base heating column and the base fan column
exactly; rows outside the selected months and households with Q1 labels must not change.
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

O = ROOT / "experiments/results/optimization_v13/shift_stack"
COMP = ROOT / "experiments/results/optimization_v13/components"
F = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v15/heat"
SHARE_F, SHARE_U = 0.97, 1.0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def s11_fan(heat_prob, has_q1):
    """S11 conditional fan re-derived with a heating probability for the households without Q1 labels (exactly as v13_fan_recal.py)."""
    from experiments import v10_conditional_confidence_candidate as cand
    train, test, fit = cand.data()
    energy, fan, frame, rawbaseline = cand.controls(train, test)
    context = test[cand.parent.COVARIATES].reset_index(drop=True)
    weight = np.load(cand.OUT / "query_weight.npy")
    with np.load(cand.OUT / "tables.npz") as z:
        tables = {k: z[k] for k in z.files}
    ph, qh = energy["heating"]
    cool = COMP / "cooling_energy__hurdle_thermal__cosonly"
    e2 = dict(energy, heating=(np.where(has_q1, ph, heat_prob), qh), cooling=(np.load(cool / "probability.npy"), np.load(cool / "quantiles.npy")))
    pred, _ = cand.m.predict(context, e2, fan, tables, weight)
    return np.rint(pred * 4) / 4


def rule_fan(pre, p, q, lv, test, info, has_q1):
    ty = test.household_id.map(info["type"]).to_numpy()
    ratio = np.where(ty == "F", np.clip(test.household_id.map(info["rmed"]).to_numpy(float), 0.9, 1.5), 1.07)
    share = np.where(ty == "F", SHARE_F, SHARE_U)
    rule = np.round(np.clip(np.maximum(mixture_median(share * p, ratio[:, None] * q, lv), 0), 0, 30) * 4) / 4
    return np.where(~has_q1 & np.isin(ty, ["F", "U"]), np.maximum(pre, rule), pre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v14/submission_v14_F_evidence.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--oct-shift", type=float, required=True, help="logit shift added to the new probability in the selected months")
    ap.add_argument("--months", type=int, nargs="+", default=[10], help="test months whose no-Q1 rows are changed (default: October only)")
    ap.add_argument("--source", choices=["climate", "stage1", "average"], default="climate",
                    help="climate = climate-aware recalibration; stage1 = frozen classifier without any recalibration; "
                         "average = logit average of the v13 recalibration and the climate-aware one")
    ap.add_argument("--shift-april", type=float, default=0.0, help="shift for households that joined in April (the submitted recipe gives them none)")
    ap.add_argument("--columns", default="HF", help="H = heating only, HF = heating and fan")
    ap.add_argument("--also", nargs="*", default=[], help='further month groups "months:source:shift", e.g. "11,12:average:0.7"')
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    has_q1 = np.load(O / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    q = np.load(F / "quantiles.npy")
    lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    quant = lambda v: np.round(np.clip(np.maximum(v, 0), 0, 60) * 4) / 4  # noqa: E731
    p_sub = np.load(O / "p_heat_late_shift70_j5.npy")
    join = test.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()

    def source(name):
        if name == "climate":
            return np.load(RES / "p_recal_climate_test.npy")
        if name == "stage1":
            return np.load(F / "probability.npy")
        if name == "average":
            return 1 / (1 + np.exp(-0.5 * (logit(np.load(O / "p_recal_heating_energy_test.npy")) + logit(np.load(RES / "p_recal_climate_test.npy")))))
        raise ValueError(name)

    groups = [(a.months, a.source, a.oct_shift)]
    for g in a.also:                                             # e.g. "11,12:average:0.7"
        mo, so, sh = g.split(":")
        groups.append(([int(v) for v in mo.split(",")], so, float(sh)))
    p_mix = p_sub.copy()
    octo = np.zeros(len(test), dtype=bool)
    for months, so, sh in groups:
        sel = ~has_q1 & np.isin(tm, months)
        shift = np.where(join >= 5, sh, a.shift_april)           # as in the submitted recipe the shift is for households that joined May or later
        p_mix[sel] = (1 / (1 + np.exp(-(logit(source(so)) + shift))))[sel]
        octo |= sel
    b = pd.read_csv(a.base, dtype=str)
    assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    heat0, fan0 = b.heating_energy.astype(float).to_numpy(), b.fan_energy.astype(float).to_numpy()
    # household types with the per-row evidence of v14 (13, 35, 133 do not follow the heating)
    info = household_types(train)
    low, hist = evidence(train)
    info = info.join(low).join(hist).fillna({"heat_rows": 0})
    info.loc[(info.type == "U") & (info.heat_rows >= 1) & (info.low_share >= 0.5), "type"] = "Z"
    # reproduction of the base with the submitted probability
    assert np.array_equal(quant(mixture_median(p_sub, q, lv))[~has_q1], heat0[~has_q1]), "base heating is not the submitted recipe"
    pre_sub = np.load(ROOT / "experiments/results/optimization_v13/fan_recal/fan_heat_late70_coolcos.npy")
    assert np.array_equal(rule_fan(pre_sub, p_sub, q, lv, test, info, has_q1), fan0), "base fan is not the submitted recipe"
    heat = np.where(octo, quant(mixture_median(p_mix, q, lv)), heat0)
    fan = fan0
    if "F" in a.columns:
        pre_new = s11_fan(p_mix, has_q1)
        assert np.array_equal(pre_new[~octo], pre_sub[~octo]), "S11 fan changed outside the selected months"
        fan = rule_fan(pre_new, p_mix, q, lv, test, info, has_q1)
        assert np.array_equal(fan[~octo], fan0[~octo])
    b["heating_energy"] = ["%g" % v for v in heat]
    b["fan_energy"] = ["%g" % v for v in fan]
    b.to_csv(a.out, index=False)
    n = len(test)
    rep = {"shift": a.oct_shift, "months": a.months, "source": a.source, "also": a.also, "columns": a.columns, "rows_selected_noq1": int(octo.sum()),
           "heating": {"changed_rows": int((heat != heat0).sum()), "mean_old_oct": float(heat0[octo].mean()), "mean_new_oct": float(heat[octo].mean()),
                       "on_share_old": float((heat0[octo] > 0).mean()), "on_share_new": float((heat[octo] > 0).mean()),
                       "moved_score_units": float(0.2 * np.abs(heat - heat0).sum() / n)},
           "fan": {"changed_rows": int((fan != fan0).sum()), "mean_old_oct": float(fan0[octo].mean()), "mean_new_oct": float(fan[octo].mean()),
                   "moved_score_units": float(0.2 * np.abs(fan - fan0).sum() / n)},
           "mean_p_oct": {"submitted": float(p_sub[octo].mean()), "new": float(p_mix[octo].mean())}}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
