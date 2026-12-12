"""v14: use the few heating rows a late joiner does have to decide whether its fan follows the heating.

The v13d rule (experiments/v13_fan_heat_rule.py) treats every household with fewer than 10 heating-only
training rows as "unknown" and makes its fan follow the predicted heating.  But the per-row evidence is
far stronger than that threshold assumes.  In the 59 forced-air households with >= 50 heating-only rows
(50,556 rows) the fan is NEVER 0 while the heating runs and the fan/heating ratio is never below 0.5;
in the 12 households whose fan does not follow the heating, the ratio is below 0.5 in 80% of rows.
So a single heating row with ratio < 0.5 already identifies the type.

  evidence  : unknown-type household (1..9 heating-only rows) with ratio < 0.5 in at least half of them
              -> "no fan with heating": the rule is not applied (fan returns to the pre-rule value)
  signature : (--signature) unknown-type household with NO heating row, no cooling row and no fan activity
              in its whole history.  Among households of known type with this summer signature and no fan
              activity at all, 6 of 7 do not run a fan with heating -> the rule is not applied either.

Everything else is identical to v13d (types F and U, share-f 0.97, share-u 1.0).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median  # noqa: E402
from experiments.v13_fan_heat_rule import F, O, household_types  # noqa: E402


def evidence(train):
    t = train.dropna(subset=["fan_energy", "cooling_energy", "heating_energy"])
    ho = t[(t.heating_energy > 0) & (t.cooling_energy == 0)]
    low = (ho.fan_energy / ho.heating_energy < 0.5).groupby(ho.household_id).agg(["size", "mean"])
    g = t.groupby("household_id")
    hist = pd.DataFrame({"cool_rows": g.cooling_energy.apply(lambda s: int((s > 0).sum())), "fan_rows": g.fan_energy.apply(lambda s: int((s > 0).sum())),
                         "rows": g.size()})
    return low.rename(columns={"size": "heat_rows", "mean": "low_share"}), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="submission providing the other three columns")
    ap.add_argument("--fan-base", default=str(ROOT / "optimized/v13/submission_v13c_H07_F_late70.csv"), help="fan before the fan-follows-heating rule")
    ap.add_argument("--out", required=True)
    ap.add_argument("--heat-prob", default=str(O / "p_heat_late_shift70_j5.npy"))
    ap.add_argument("--share-f", type=float, default=0.97); ap.add_argument("--share-u", type=float, default=1.0)
    ap.add_argument("--signature", action="store_true"); ap.add_argument("--no-evidence", action="store_true")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl"); test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    info = household_types(train)
    low, hist = evidence(train)
    info = info.join(low).join(hist).fillna({"heat_rows": 0})
    ev = (info.type == "U") & (info.heat_rows >= 1) & (info.low_share >= 0.5)
    sig = (info.type == "U") & (info.heat_rows == 0) & (info.cool_rows == 0) & (info.fan_rows == 0)
    if not a.no_evidence:
        info.loc[ev, "type"] = "Z"
    if a.signature:
        info.loc[sig, "type"] = "N"
    p = np.load(a.heat_prob); q = np.load(F / "quantiles.npy"); lv = json.loads((F / "manifest.json").read_text())["spec"]["levels"]
    has_q1 = np.load(O / "has_q1_test.npy")
    b = pd.read_csv(a.base, dtype=str); fb = pd.read_csv(a.fan_base, dtype=str)
    assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all() and (fb.id.to_numpy() == b.id.to_numpy()).all()
    pre = fb.fan_energy.astype(float).to_numpy(); cur = b.fan_energy.astype(float).to_numpy()
    ty = test.household_id.map(info["type"]).to_numpy()
    ratio = np.where(ty == "F", np.clip(test.household_id.map(info["rmed"]).to_numpy(float), 0.9, 1.5), 1.07)
    share = np.where(ty == "F", a.share_f, a.share_u)
    rule = np.round(np.clip(np.maximum(mixture_median(share * p, ratio[:, None] * q, lv), 0), 0, 30) * 4) / 4
    use = ~has_q1 & np.isin(ty, ["F", "U"])
    new = np.where(use, np.maximum(pre, rule), pre)
    b["fan_energy"] = ["%g" % v for v in new]; b.to_csv(a.out, index=False)
    ch = new != cur
    rep = {"evidence_households": sorted(int(h) for h in info.index[ev]), "signature_households": sorted(int(h) for h in info.index[sig]),
           "changed_rows_vs_base": int(ch.sum()), "changed_households": sorted(int(h) for h in test.household_id[ch].unique()),
           "fan_removed_score_units": float(0.2 * (cur - new).sum() / len(test))}
    print(json.dumps(rep)); Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
