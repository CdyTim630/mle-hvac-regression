"""v13: re-derive the S11 conditional fan with recalibrated upstream energy distributions.

The S11 fan median integrates a household mechanism table over the cooling / heating predictive
distributions.  Direct stage-2 correction of the fan does not help (LHHO 2.418 -> 2.480), but the
heating occurrence probability is under-called for households whose cold season was never seen
(LHHO recalibration 2.036 -> 2.003).  This script feeds the recalibrated heating probability (and
optionally the year_cos-only cooling hurdle) into the unchanged saved tables, weights and S10 fan
arrays.  No model or histogram is refitted; the original inputs must reproduce S11 exactly first.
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
from experiments import v10_conditional_confidence_candidate as cand  # noqa: E402

m, parent = cand.m, cand.parent
OUT = ROOT / "experiments/results/optimization_v13/fan_recal"
SHIFT = ROOT / "experiments/results/optimization_v13/shift_stack"
COMP = ROOT / "experiments/results/optimization_v13/components"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["heat_noq1", "heat_all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, test, fit = cand.data()
    energy, fan, frame, rawbaseline = cand.controls(train, test)
    context = test[parent.COVARIATES].reset_index(drop=True)
    weight = np.load(cand.OUT / "query_weight.npy")
    with np.load(cand.OUT / "tables.npz") as z:
        tables = {k: z[k] for k in z.files}
    saved_raw = np.load(cand.OUT / "raw_fan.npy")
    saved = np.load(cand.OUT / "fan.npy")
    t0 = time.time()
    if not (OUT / "reproduced.json").exists():
        pred0, _ = m.predict(context, energy, fan, tables, weight)
        np.testing.assert_array_equal(pred0, saved_raw)
        (OUT / "reproduced.json").write_text(json.dumps({"S11_raw_fan_reproduced_exactly": True, "seconds": round(time.time() - t0)}))
        log("S11 fan reproduced exactly", f"{time.time()-t0:.0f}s")
    has_q1 = np.load(SHIFT / "has_q1_test.npy")
    p_recal = np.load(SHIFT / "p_recal_heating_energy_test.npy")
    ph, qh = energy["heating"]
    cool_cos = COMP / "cooling_energy__hurdle_thermal__cosonly"
    options = {
        "heat_noq1": {"heating": (np.where(has_q1, ph, p_recal), qh)},
        "heat_all": {"heating": (p_recal, qh)},
        "coolcos": {"cooling": (np.load(cool_cos / "probability.npy"), np.load(cool_cos / "quantiles.npy"))},
        "heat_noq1_coolcos": {"heating": (np.where(has_q1, ph, p_recal), qh),
                              "cooling": (np.load(cool_cos / "probability.npy"), np.load(cool_cos / "quantiles.npy"))},
    }
    late = SHIFT / "p_heat_late_shift70_j5.npy"  # recalibrated heating + 0.7 logit for households joined May or later (v13_heat_late_shift.py)
    if late.exists():
        options["heat_late70_coolcos"] = {"heating": (np.where(has_q1, ph, np.load(late)), qh), "cooling": options["coolcos"]["cooling"]}
    tm = test.timestamp.dt.month.to_numpy()
    for name in a.variants:
        t0 = time.time()
        e2 = dict(energy, **options[name])
        pred, _ = m.predict(context, e2, fan, tables, weight)
        values = np.rint(pred * 4) / 4
        assert np.isfinite(values).all() and ((values >= 0) & (values <= 30)).all()
        np.save(OUT / f"fan_{name}.npy", values)
        rep = {"variant": name, "changed_rows": int((values != saved).sum()), "mean_abs_change": float(np.abs(values - saved).mean()),
               "mean_S11_by_month": {int(k): float(saved[tm == k].mean()) for k in [10, 11, 12]},
               "mean_new_by_month": {int(k): float(values[tm == k].mean()) for k in [10, 11, 12]}, "seconds": round(time.time() - t0)}
        (OUT / f"fan_{name}.json").write_text(json.dumps(rep, indent=1))
        log(json.dumps(rep))
    np.save(OUT / "test_ids.npy", test.id.to_numpy())


if __name__ == "__main__":
    main()
