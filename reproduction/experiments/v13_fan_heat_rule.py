"""v13d: make the fan consistent with predicted heating for households whose winter was never observed.

Training data: in heating-only rows the fan runs at least as long as the heating in 76% of rows; per
household the median fan/heating ratio is 1.05-1.12 for ~83% of households ("F": forced air) and ~0 for
the rest ("Z": no fan with heating).  Households with Q1 labels are predicted consistently (F-type: fan
is 0 in 3% of heating-predicted rows), but households without winter history get fan = 0 in 13% (own
type F known from >= 10 heating rows) to 37% (type unknown) of the rows where heating is predicted,
because half of the S11 fan CDF comes from a household-id classifier that only saw their summer.

Rule (households without Q1 labels only):  fan = max(current fan, mixture_median(share * p_heat, ratio * q_heat))
  type F (>= 10 own heating-only rows, median ratio >= 0.9): share = --share-f, ratio = own median (clipped 0.9..1.5)
  type U (< 10 own heating-only rows):                         share = --share-u (prior share of F households), ratio 1.07
  type Z / mixed: unchanged.
p_heat is the probability behind the submitted heating column; q_heat are the frozen positive quantiles.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median  # noqa: E402
O = ROOT / "experiments/results/optimization_v13/shift_stack"
F = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"


def household_types(train):
    h, f, c = train.heating_energy.to_numpy(float), train.fan_energy.to_numpy(float), train.cooling_energy.to_numpy(float)
    on = (h > 0) & (c == 0) & ~np.isnan(f)
    d = pd.DataFrame({"hh": train.household_id.to_numpy()[on], "r": f[on] / h[on]})
    g = d.groupby("hh").r.agg(n="size", rmed="median")
    info = pd.DataFrame({"join": train.groupby("household_id").timestamp.min().dt.month}).join(g).fillna({"n": 0})
    info["type"] = np.where(info.n < 10, "U", np.where(info.rmed >= 0.9, "F", np.where(info.rmed < 0.5, "Z", "M")))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--heat-prob", default=str(O / "p_heat_late_shift70_j5.npy"))
    ap.add_argument("--share-f", type=float, default=0.97); ap.add_argument("--share-u", type=float, default=0.85)
    ap.add_argument("--types", default="FU")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl"); test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    info = household_types(train)
    p = np.load(a.heat_prob); q = np.load(F / "quantiles.npy"); lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    has_q1 = np.load(O / "has_q1_test.npy")
    b = pd.read_csv(a.base, dtype=str); assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    cur = b.fan_energy.astype(float).to_numpy()
    ty = test.household_id.map(info["type"]).to_numpy()
    ratio = np.where(ty == "F", np.clip(test.household_id.map(info["rmed"]).to_numpy(float), 0.9, 1.5), 1.07)
    share = np.where(ty == "F", a.share_f, a.share_u)
    rule = np.round(np.clip(np.maximum(mixture_median(share * p, ratio[:, None] * q, lv), 0), 0, 30) * 4) / 4
    use = ~has_q1 & np.isin(ty, list(a.types))
    new = np.where(use, np.maximum(cur, rule), cur)
    b["fan_energy"] = ["%g" % v for v in new]; b.to_csv(a.out, index=False)
    ch = new != cur
    print(json.dumps({"types": a.types, "households": int(test.household_id[use].nunique()), "changed_rows": int(ch.sum()),
                      "mean_abs_change_all_rows": float(np.abs(new - cur).mean()), "mean_old_on_changed": float(cur[ch].mean()), "mean_new_on_changed": float(new[ch].mean()),
                      "changed_from_zero": int((ch & (cur == 0)).sum())}))


if __name__ == "__main__":
    main()
