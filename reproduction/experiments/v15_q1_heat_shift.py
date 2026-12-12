"""v15: small logit shift of the heating probability for the 66 households WITH Q1 labels (November-December).

Partial-winter simulations (v14_heat_partial_winter.py: households keep part of their winter and a hidden winter
block is predicted) show a consistent mild under-calling for this kind of household: the heating MAE is lowest at
+0.2 (hide February: 1.918 -> 1.916; hide January: 2.890 -> 2.888) to +0.4 (households that keep only March:
2.268 -> 2.253).  The submitted file uses the frozen probability unchanged for these households.

  heating probability = frozen probability + --shift (logit) in --months, households with Q1 labels only
  heating             = mixture median with the frozen positive quantiles
  fan                 = S11 conditional fan re-derived from the shifted probability (no fan-follows-heating rule for
                        these households, as in the submitted file)
Checks: shift 0 reproduces the base exactly; households without Q1 labels and other months must not change.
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

O = ROOT / "experiments/results/optimization_v13/shift_stack"
COMP = ROOT / "experiments/results/optimization_v13/components"
F = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v14/submission_v14_F_evidence.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shift", type=float, required=True)
    ap.add_argument("--months", type=int, nargs="+", default=[11, 12])
    a = ap.parse_args()
    from experiments import v10_conditional_confidence_candidate as cand
    train, test, fit = cand.data()
    energy, fan_parts, frame, rawbaseline = cand.controls(train, test)
    context = test[cand.parent.COVARIATES].reset_index(drop=True)
    weight = np.load(cand.OUT / "query_weight.npy")
    with np.load(cand.OUT / "tables.npz") as z:
        tables = {k: z[k] for k in z.files}
    has_q1 = np.load(O / "has_q1_test.npy")
    tm = test.timestamp.dt.month.to_numpy()
    ph, qh = energy["heating"]
    lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    assert np.array_equal(ph, np.load(F / "probability.npy"))
    quant = lambda v: np.round(np.clip(np.maximum(v, 0), 0, 60) * 4) / 4  # noqa: E731
    b = pd.read_csv(a.base, dtype=str)
    assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    heat0, fan0 = b.heating_energy.astype(float).to_numpy(), b.fan_energy.astype(float).to_numpy()
    assert np.array_equal(quant(mixture_median(ph, qh, lv))[has_q1], heat0[has_q1]), "base heating of Q1 households is not the frozen hurdle"
    sel = has_q1 & np.isin(tm, a.months)
    p_new = np.where(sel, 1 / (1 + np.exp(-(logit(ph) + a.shift))), ph)
    cool = COMP / "cooling_energy__hurdle_thermal__cosonly"
    p_fan = np.where(has_q1, p_new, np.load(O / "p_heat_late_shift70_j5.npy"))      # households without Q1 labels: as submitted
    pred, _ = cand.m.predict(context, dict(energy, heating=(p_fan, qh), cooling=(np.load(cool / "probability.npy"), np.load(cool / "quantiles.npy"))), fan_parts, tables, weight)
    s11 = np.rint(pred * 4) / 4
    assert np.array_equal(s11[has_q1 & ~sel], fan0[has_q1 & ~sel]), "S11 fan of unchanged Q1 rows is not reproduced"
    heat = np.where(sel, quant(mixture_median(p_new, qh, lv)), heat0)
    fan = np.where(sel, s11, fan0)
    b["heating_energy"] = ["%g" % v for v in heat]
    b["fan_energy"] = ["%g" % v for v in fan]
    b.to_csv(a.out, index=False)
    n = len(test)
    rep = {"shift": a.shift, "months": a.months, "rows": int(sel.sum()), "heating_changed_rows": int((heat != heat0).sum()), "fan_changed_rows": int((fan != fan0).sum()),
           "on_share_old": float((heat0[sel] > 0).mean()), "on_share_new": float((heat[sel] > 0).mean()),
           "moved_score_units": {"heating": float(0.2 * np.abs(heat - heat0).sum() / n), "fan": float(0.2 * np.abs(fan - fan0).sum() / n)}}
    print(json.dumps(rep))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
