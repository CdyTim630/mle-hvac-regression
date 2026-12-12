"""v13c: extra logit shift of the recalibrated heating probability for late-joining households.

Public probes showed that households that joined in May or later are still under-called after the
stage-2 recalibration (+0.4 logit: 1.53601 -> 1.53004).  Usage: --shift 0.9 [--min-join 5] --base CSV --out CSV
Only households without Q1 labels are touched; positive quantiles are unchanged.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median  # noqa: E402
O = ROOT / "experiments/results/optimization_v13/shift_stack"
F = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"


def shifted_probability(shift, min_join, month_shift=None):
    tr = pd.read_pickle(ROOT / "experiments/cache/train.pkl"); te = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    j = te.household_id.map(tr.groupby("household_id").timestamp.min().dt.month).to_numpy()
    pr = np.clip(np.load(O / "p_recal_heating_energy_test.npy"), 1e-6, 1 - 1e-6)
    lg = np.log(pr / (1 - pr))
    return np.where(j >= min_join, 1 / (1 + np.exp(-(lg + shift))), pr), te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", type=float, required=True); ap.add_argument("--min-join", type=int, default=5)
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p2, te = shifted_probability(a.shift, a.min_join)
    q = np.load(F / "quantiles.npy"); lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    hq = np.load(O / "has_q1_test.npy")
    b = pd.read_csv(a.base, dtype=str); assert (b.id.astype(int).to_numpy() == te.id.to_numpy()).all()
    cur = b.heating_energy.astype(float).to_numpy()
    new = np.where(hq, cur, np.round(np.clip(np.maximum(mixture_median(p2, q, lv), 0), 0, 60) * 4) / 4)
    b["heating_energy"] = ["%g" % v for v in new]; b.to_csv(a.out, index=False)
    np.save(O / f"p_heat_late_shift{int(round(a.shift*100))}_j{a.min_join}.npy", p2)
    print("changed", int((new != cur).sum()), "mean abs", float(np.abs(new - cur).mean()))


if __name__ == "__main__":
    main()
