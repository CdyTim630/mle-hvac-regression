"""v15: fan of a thin-history household whose heating demonstrably runs without the fan.

Household 137 joined on the last training day (48 rows).  In those rows the heating ran 12 times and the fan
never ran.  In forced-air households the fan is never 0 while the heating runs (0 of 50,556 heating-only rows,
see v14_fan_type_evidence.py), so this household's heating does not drive the fan.  The fan-follows-heating rule
is therefore already not applied to it, but the S11 fan model itself knows nothing about a household with 48 rows
and falls back to the population: it predicts a fan in 30% of November-December rows (mean 2.76).

Reference: of the 9 households with at least 10 heating rows whose fan is 0 in at least half of them and whose
winter or long history is known (4, 30, 53, 63, 81, 107, 132, 181 and 133 by evidence), 7 show no fan activity
outside cooling at all.  With P(no fan) well above 0.5 the row-wise median is 0.

Rule: household without Q1 labels, fewer than 672 labelled rows, at least 10 heating-only rows, fan == 0 in every
training row  ->  fan = 0 wherever the submitted cooling is 0 (a fan that accompanies predicted cooling is kept).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
O = ROOT / "experiments/results/optimization_v13/shift_stack"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=672); ap.add_argument("--min-heat-rows", type=int, default=10)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl"); test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    t = train.dropna(subset=["fan_energy", "cooling_energy", "heating_energy"])
    g = t.groupby("household_id")
    info = pd.DataFrame({"rows": g.size(), "fan_rows": g.fan_energy.apply(lambda s: int((s > 0).sum())),
                         "heat_only_rows": g.apply(lambda x: int(((x.heating_energy > 0) & (x.cooling_energy == 0)).sum()))})
    has_q1 = np.load(O / "has_q1_test.npy")
    q1_households = set(test.household_id[has_q1].unique())
    pick = [int(h) for h in info.index if h not in q1_households and info.rows[h] < a.max_rows and info.fan_rows[h] == 0 and info.heat_only_rows[h] >= a.min_heat_rows]
    b = pd.read_csv(a.base, dtype=str); assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    fan, cool = b.fan_energy.astype(float).to_numpy(), b.cooling_energy.astype(float).to_numpy()
    sel = test.household_id.isin(pick).to_numpy() & (cool == 0)
    new = np.where(sel, 0.0, fan)
    b["fan_energy"] = ["%g" % v for v in new]; b.to_csv(a.out, index=False)
    ch = new != fan
    rep = {"households": pick, "evidence": {int(h): info.loc[h].astype(int).to_dict() for h in pick}, "changed_rows": int(ch.sum()),
           "changed_households": sorted(int(h) for h in test.household_id[ch].unique()), "fan_removed_score_units": float(0.2 * (fan - new).sum() / len(test)),
           "fan_kept_with_predicted_cooling_rows": int((test.household_id.isin(pick).to_numpy() & (cool > 0) & (fan > 0)).sum())}
    print(json.dumps(rep)); Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
