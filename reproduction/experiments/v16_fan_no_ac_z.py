"""v16: fan of late-joining households that demonstrably have no air conditioning in a cold climate.

Reference (households whose fan type is known from >= 3 heating-only rows; signature computed on rows WITHOUT heating,
so it is independent of the type definition):  "no cooling and no fan outside heating rows since mid-August" holds for
11 households.  The 7 whose fan never follows the heating (type Z: 53, 63, 81, 132, 133, 137, 181) include all 5 in a
cold climate (December mean outdoor temperature < 40 F); the 4 forced-air ones (83, 116, 135, 191) all live where the
December mean is above 50 F.  Among the cold-climate households that went through the late-September hot spell
(outdoor maximum 83-92 F), every forced-air household cooled; the only ones that did not are known Z households.
A cold-climate household without air conditioning is a house with a boiler or a furnace-only system: the thermostat
never drives a fan, and its recorded fan is 0 in every row (6 of 6 known cases).

Rule (households without Q1 labels, fan type unknown, i.e. fewer than 3 heating-only rows):
    no cooling row and no fan row in the whole history,
    at least --min-days days of history,
    the indoor temperature exceeded the cool setpoint by more than 1 F in at least --min-hot-rows rows (cooling was
    wanted and did not happen: no air conditioning, not just a cool summer),
    December mean outdoor temperature of the household's own test series below --max-dec-mean
->  fan = 0 wherever the submitted cooling is 0.
Qualifies: household 61 (47 days, 105 rows above the cool setpoint, indoor up to 85 F, December mean 34 F).
Not qualifying on purpose: 37 (5 days, never above the cool setpoint), 65 (December mean 58 F), 140 (one heating row with fan).
--also-thin adds the v15 thin-history rule (household 137: 12 heating rows, fan 0 in all of them).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
O = ROOT / "experiments/results/optimization_v13/shift_stack"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-days", type=int, default=28)
    ap.add_argument("--min-hot-rows", type=int, default=20)
    ap.add_argument("--max-dec-mean", type=float, default=40.0)
    ap.add_argument("--also-thin", action="store_true")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    t = train.dropna(subset=["fan_energy", "cooling_energy", "heating_energy", "indoor_temperature"])
    g = t.groupby("household_id")
    info = pd.DataFrame({"rows": g.size(), "cool_rows": g.cooling_energy.apply(lambda s: int((s > 0).sum())), "fan_rows": g.fan_energy.apply(lambda s: int((s > 0).sum())),
                         "heat_only_rows": g.apply(lambda x: int(((x.heating_energy > 0) & (x.cooling_energy == 0)).sum())),
                         "hot_rows": g.apply(lambda x: int((x.indoor_temperature > x.Indoor_CoolSetpoint + 1).sum()))})
    info["dec_mean"] = test[test.timestamp.dt.month == 12].groupby("household_id").Outdoor_Temperature.mean()
    has_q1 = np.load(O / "has_q1_test.npy")
    q1_households = set(test.household_id[has_q1].unique())
    late = ~info.index.isin(q1_households)
    no_ac = late & (info.heat_only_rows < 3) & (info.cool_rows == 0) & (info.fan_rows == 0) & (info.rows >= 48 * a.min_days) & (info.hot_rows >= a.min_hot_rows) & (info.dec_mean < a.max_dec_mean)
    thin = late & (info.rows < 672) & (info.fan_rows == 0) & (info.heat_only_rows >= 10)
    pick = sorted(int(h) for h in info.index[no_ac | (thin if a.also_thin else False)])
    b = pd.read_csv(a.base, dtype=str)
    assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    fan, cool = b.fan_energy.astype(float).to_numpy(), b.cooling_energy.astype(float).to_numpy()
    sel = test.household_id.isin(pick).to_numpy() & (cool == 0)
    new = np.where(sel, 0.0, fan)
    b["fan_energy"] = ["%g" % v for v in new]
    b.to_csv(a.out, index=False)
    rep = {"no_ac_households": sorted(int(h) for h in info.index[no_ac]), "thin_history_households": sorted(int(h) for h in info.index[thin]) if a.also_thin else [],
           "evidence": {int(h): {k: (float(v) if k == "dec_mean" else int(v)) for k, v in info.loc[h].items()} for h in pick},
           "changed_rows": int((new != fan).sum()), "fan_removed_score_units": {int(h): float(0.2 * (fan - new)[test.household_id.to_numpy() == h].sum() / len(test)) for h in pick}}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
