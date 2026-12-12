"""v18: timer-circulation floor for households with a very short history.

Finding (2026-11-28).  Some thermostats run the fan a fixed number of minutes in every half hour ("circulate" timer:
5, 7.5, 10, 12.5 minutes).  For households with months of history the fan pipeline keeps that level in its October-
December predictions, but for households that joined in the last weeks of September it lets the level decay to zero
(household 15: 9 days of history, fan = 5 in 89% of idle rows, predicted fan = 0 in 95% of November rows;
household 184: 24 days, fan = 10 in 65% of idle rows and below 2.5 in 7%, predicted 0 in 80% of November rows).

Evidence that the level persists (training data only):
  * truth, all households (scratch h26): timer level seen in the first 9 / 24 days of a household -> its idle median is
    still that level 1 / 2 / 3 months later in 81 / 71 / 80 % (9 days, 16 households) and 93 / 77 / 89 % (24 days, 15);
    MAE of predicting the level 1.5-2.5 (0.8-1.8) vs 5.7-6.8 for predicting zero.
  * pipeline in the loop, forward September (fit January-August): the two August joiners with a timer level
    (households 16 and 45) improve with the rule; households with a long history do NOT (their pipeline predictions
    already contain the level; a blanket floor costs +0.03 fan MAE) and "fan always on" levels (27.5-30) are
    unstable -> the rule is restricted to short histories and timer levels.
  * the share of idle rows without fan (0 to 25%) does not change the persistence (scratch h27: 80 / 70 / 83 % of 25
    households after 1 / 2 / 3 months for a level seen in the first 9 days) -> ZERO = 0.25.

Rule.  A household qualifies if (1) its training history covers at most MAX_DAYS days, (2) it has at least MIN_IDLE idle
rows (heating = cooling = 0), (3) the modal idle fan value v lies in [5, 12.5], at least SHARE of the idle rows are within
1.25 of v and at most ZERO of them are below 2.5.  For its test rows: fan = max(pipeline, v_schedule) where v_schedule is
the modal idle value of the row's schedule state (>= 30 idle rows, else v).

  --what sim   : the rule on the forward-September fold (pipeline in the loop; needs results/optimization_v17/fan/fsep)
  --what build : apply to --base and write --out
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
MAX_DAYS, MIN_IDLE, SHARE, ZERO, LOW, HIGH = 30, 150, 0.6, 0.25, 4.75, 12.75


def mode_share(v):
    m = float(pd.Series(v).round(2).mode().iloc[0])
    return m, float(np.mean(np.abs(v - m) <= 1.25))


def timer_level(history, max_days=MAX_DAYS):
    """history: labelled rows of one household (columns timestamp, Schedule, heating_energy, cooling_energy, fan_energy).
    Returns None or {"level": v, "by_schedule": {...}, "days": d, "idle_rows": n, "share": s, "zero": z}."""
    days = history.timestamp.dt.normalize().nunique()
    if days > max_days:
        return None
    idle = history[(history.heating_energy == 0) & (history.cooling_energy == 0) & history.fan_energy.notna()]
    if len(idle) < MIN_IDLE:
        return None
    f = idle.fan_energy.to_numpy(float)
    v, share = mode_share(f)
    zero = float(np.mean(f < 2.5))
    if not (LOW <= v <= HIGH and share >= SHARE and zero <= ZERO):
        return None
    by = {}
    for s, g in idle.groupby("Schedule"):
        if len(g) >= 30:
            vs, sh = mode_share(g.fan_energy.to_numpy(float))
            by[str(s)] = vs if (LOW <= vs <= HIGH and sh >= SHARE) else v
    return {"level": v, "by_schedule": by, "days": int(days), "idle_rows": int(len(idle)), "share": round(share, 3), "zero": round(zero, 3)}


def apply_rule(pred, rows, levels):
    """pred: pipeline fan for `rows` (household_id, Schedule); levels: {household: timer_level dict}."""
    out = np.asarray(pred, float).copy()
    hh, sched = rows.household_id.to_numpy(), rows.Schedule.astype(str).to_numpy()
    for h, lv in levels.items():
        k = np.flatnonzero(hh == h)
        floor = np.array([lv["by_schedule"].get(s, lv["level"]) for s in sched[k]])
        out[k] = np.maximum(out[k], floor)
    return out


def sim():
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    F = ROOT / "experiments/results/optimization_v17/fan/fsep"
    pos, s11 = np.load(F / "pos.npy"), np.load(F / "pred_x1_uniform_x1.0.npy")
    rows = train.iloc[pos]
    y = rows.fan_energy.to_numpy(float)
    ok = np.isfinite(y)
    hist = train[train.timestamp.dt.month <= 8]
    levels = {}
    for h, g in hist.groupby("household_id"):
        lv = timer_level(g)
        if lv is not None:
            levels[int(h)] = lv
    new = apply_rule(s11, rows, levels)
    print(f"forward September: pipeline fan MAE {np.abs(y - s11)[ok].mean():.4f} -> with rule {np.abs(y - new)[ok].mean():.4f}; qualifying households {len(levels)}")
    hh = rows.household_id.to_numpy()
    for h, lv in levels.items():
        k = (hh == h) & ok
        print(f"   household {h}: {lv}  rows {k.sum()}  MAE {np.abs(y - s11)[k].mean():.3f} -> {np.abs(y - new)[k].mean():.3f}  (mean truth {y[k].mean():.2f}, pipeline {s11[k].mean():.2f}, rule {new[k].mean():.2f})")
    for max_days in (45, 60, 400):                                         # what a wider rule would have done
        lv2 = {int(h): l for h, g in hist.groupby("household_id") if (l := timer_level(g, max_days)) is not None}
        n2 = apply_rule(s11, rows, lv2)
        d = pd.Series((np.abs(y - n2) - np.abs(y - s11))[ok]).groupby(hh[ok]).mean()
        d = d[d != 0]
        print(f"   history <= {max_days} days: {len(lv2)} households, MAE {np.abs(y - n2)[ok].mean():.4f}; better {int((d < 0).sum())} worse {int((d > 0).sum())}")


def build(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    sub = pd.read_csv(a.base)
    assert (sub.id.to_numpy() == test.id.to_numpy()).all()
    levels = {}
    for h, g in train.groupby("household_id"):
        lv = timer_level(g)
        if lv is not None:
            levels[int(h)] = lv
    old = sub.fan_energy.to_numpy(float)
    new = np.rint(np.clip(apply_rule(old, test, levels), 0, 30) * 4) / 4
    mon = test.timestamp.dt.month.to_numpy()
    hh = test.household_id.to_numpy()
    report = {}
    for h, lv in levels.items():
        k = hh == h
        report[h] = dict(lv, rows_changed=int((new[k] != old[k]).sum()), moved_score_units=round(float(0.2 * np.abs(new[k] - old[k]).sum() / len(test)), 5),
                         mean_fan_by_month={int(m): [round(float(old[k & (mon == m)].mean()), 2), round(float(new[k & (mon == m)].mean()), 2)] for m in (10, 11, 12)})
        print(f"household {h}: {report[h]}")
    out = sub.copy()
    out["fan_energy"] = new
    for c in ("indoor_temperature", "cooling_energy", "heating_energy"):
        assert (out[c].to_numpy() == sub[c].to_numpy()).all()
    assert np.isfinite(new).all() and (new >= old).all() and new.min() >= 0 and new.max() <= 30
    out.to_csv(a.out, index=False)
    moved = float(0.2 * np.abs(new - old).mean())
    Path(a.out).with_suffix(".json").write_text(json.dumps({"base": str(a.base), "rule": __doc__.split("Rule.")[1].split("--what")[0].strip(), "parameters": dict(MAX_DAYS=MAX_DAYS, MIN_IDLE=MIN_IDLE, SHARE=SHARE, ZERO=ZERO, LOW=LOW, HIGH=HIGH),
                                                             "households": report, "moved_score_units": round(moved, 5)}, indent=1))
    print(f"wrote {a.out}: households {sorted(levels)}, rows changed {(new != old).sum()}, moves {moved:.5f} score units")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["sim", "build"], required=True)
    ap.add_argument("--base", default=str(ROOT / "optimized/v16/submission_v17s4_HF_lead_r2_Fq1_T_q1nn_F_noac.csv"))
    ap.add_argument("--out", default=str(ROOT / "optimized/v18/submission_v18a_F_timer_floor.csv"))
    a = ap.parse_args()
    if a.what == "sim":
        sim()
    else:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        build(a)
