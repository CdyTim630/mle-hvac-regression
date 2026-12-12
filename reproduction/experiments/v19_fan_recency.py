"""v19: the LATEST circulation-fan setting of a household, when the pipeline does not follow it.

Finding (2026-11-28).  The fan in rows without heating / cooling is a thermostat setting ("fan min on time": 5, 7.5, 10,
12.5 ... minutes per half hour, or fan ON = 30) that users switch on and off at arbitrary dates.  Every fan component
is a cross-sectional model (household id + weather / clock inputs, no notion of "most recent"), so for a household that
changed the setting during the training months the October-December prediction is whatever the weather analogue in
its history says: household 198 has run a 5-minute timer for the last 11 weeks of September but is predicted 0 in
60% of its idle rows (its cool months January-April had no timer); household 155 switched its timer off on
September 10 and is predicted 5 minutes again from November.

Evidence.
  * Persistence of the weekly state of "deep idle" rows (no heating / cooling in the row and both neighbours) 6-12 weeks
    ahead, by AGE of the state: timer <= 20 min 59-64% (0-1 weeks old), 71-78% (2-3), 80-82% (4-7), 86-92% (8+);
    OFF 85-87% even when 0-1 weeks old and 99.6% at 8+; "fan ON" (> 20) 36-48% when young, 100% at 8+ weeks.
  * Label-only test of the state definition below (790 cutoffs, 119 households; rows 5-13 weeks after the cutoff): the
    future median equals the latest state in 97.5% (off) / 82.5% (timer) / 92% (old fan-ON) of the cases; when the
    latest state CONFLICTS with the median of the older history it wins for OFF in 4 of 4 households (MAE 0.87 vs
    5.34) and for timers in 9 of 11 (3.70 vs 6.44; the two losers change their setting every few weeks).
  * Pipeline in the loop, forward folds with a gap (v17_fan_fold.py sims fw689 / fw578 / fw799: fit up to month M,
    predict later months; and forward September): the rule triggers rarely there (the annual inputs stay near the
    fitted range, so the pipeline follows the recent months; the Q4 reversion to an old season cannot be simulated):
    fan MAE +0.0025 / 0 / -0.0171 / -0.0021, households better 3, worse 2.

Rule (thresholds fixed before looking at any score).  For one household, from its labelled rows up to the cutoff
("deep idle" = no heating / cooling in the row and both neighbours):
  OFF          : the deep-idle rows of the last 14 days (>= 40; and >= 100 in the last 28 days) have fan < 0.5 in
                 >= 90% of the rows.  OFF is the state people return to: it holds 6-12 weeks later in 85-87% of the
                 cases even when it is only 1-2 weeks old (93% after 4 weeks, 99.6% after 8), so 14 days are enough.
  ON(v) per cell = schedule state (Home / Sleep / Away ...) x half hour of the clock hour (a "5 minutes per hour"
                 timer runs in one half hour only): the deep-idle rows of the cell in the last 28 days (>= 30) and the
                 last 14 days (>= 15) both have fan >= 2.5 in >= 80% of the rows and >= 60% of the rows within 1.25 of
                 the modal value v.  A timer level v <= 20 present in BOTH half hours qualifies at once; "fan ON"
                 levels (v > 20) and timers that run in one half hour only qualify when the two preceding 28-day
                 windows show the same cell state.  Persistence 6-12 weeks ahead by age of the state (scratch h53 /
                 h56): timers 80% after 4 weeks in the state; fan-ON 45% in the first weeks, 100% after 8+ weeks;
                 the half hour of a 5-minutes-per-hour timer flips often (same 44%, flipped 30% after 8 weeks; 72%
                 vs 16% once the state is 8+ weeks old).
  guard        : (added 2026-11-29 after Public rejected the first version: 1.48893 -> 1.49564, almost exactly household
                 190 alone, whose November "Home" rows are a hold at 67/76 F instead of the usual 69/79 F - the pipeline's
                 low fan there was a legitimate reaction to the inputs, not a stale state.)  Only prediction rows whose
                 rounded (heat, cool) setpoint pair lies within 1 F of a pair seen in the reference rows (>= 10 rows)
                 are considered, for the trigger and for the action: "the same thermostat configuration as last month".
  trigger      : in at least one calendar month of the prediction period the pipeline disagrees with the latest state
                 in >= 40% of the rows (ON: all rows of the cell, prediction < v - 1.25;  OFF: rows predicted deep
                 idle, prediction >= 2.5; months with at least 30 such rows).  Disagreement is bimodal: 112 of 150
                 timer household-months are below 2%, the stale ones above 30%.
  action       : the whole prediction period of the household (a setting that is stale in one month is stale in the
                 others; the nearer months are even more likely to keep the latest state):
                 ON  -> fan = max(prediction, v) in all rows of the cell (in timer weeks the fan is at the level in
                        96% of deep-idle rows, in 53% of idle rows next to heating, and >= level in 86% of heating rows);
                        "fan ON" levels (v > 20) only in the months that disagree themselves;
                 OFF -> fan = 0 in the rows with predicted heating = cooling = 0; rows with predicted heating or
                        cooling keep the pipeline value.

  --what fit      heating marginal of the forward-gap folds (LightGBM; run after v17_fan_fold.py --what fit --sims fw...)
  --what predict  pipeline (S10 / S11, frozen configuration) on the forward-gap folds -> results/optimization_v19/{sim}.npz
  --what sim      the rule on the forward-gap folds and on forward September
  --what build    apply to --base, write --out (--only / --skip households; --off-days N for the OFF window)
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
FAN = ROOT / "experiments/results/optimization_v17/fan"
RES = ROOT / "experiments/results/optimization_v19"
FROZEN_H = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
N28, N14, NS28, NS14, MIN_ROWS = 100, 40, 30, 15, 30          # deep-idle rows: household in 28 / 14 days, schedule state in 28 / 14 days, prediction rows per trigger
ON_SHARE, LEVEL_SHARE, OFF_SHARE, TRIGGER, MAX_LEVEL = 0.8, 0.6, 0.9, 0.4, 20.0
OFF_DAYS = 14                                                    # days that must be clearly OFF (--off-days overrides)
GUARD = True                                                     # act only on rows whose setpoint pair was seen in the reference window (--no-guard)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def deep_idle(heat, cool, hh):
    """No heating / cooling in the row and in both neighbouring rows of the same household (rows sorted by household, time)."""
    act = (np.nan_to_num(heat, nan=1.0) > 0) | (np.nan_to_num(cool, nan=1.0) > 0)
    prev_same = np.r_[False, hh[1:] == hh[:-1]]
    next_same = np.r_[hh[:-1] == hh[1:], False]
    act_prev = np.r_[True, act[:-1]] | ~prev_same
    act_next = np.r_[act[1:], True] | ~next_same
    return ~act & ~act_prev & ~act_next


def sched_str(col):
    return col.astype(object).where(col.notna(), "nan").astype(str).to_numpy().astype(str)


def setpoint_pairs(frame, min_rows=10):
    """(heat, cool) setpoint pairs, rounded to 1 F, that occur in at least `min_rows` rows of `frame`."""
    hs = frame.Indoor_HeatSetpoint.round().fillna(-99).astype(int).to_numpy()
    cs = frame.Indoor_CoolSetpoint.round().fillna(-99).astype(int).to_numpy()
    p = pd.Series(list(zip(hs, cs))).value_counts()
    return [[int(a), int(b)] for (a, b), n in p.items() if n >= min_rows]


def same_configuration(hs, cs, pairs, tol=1):
    """Rows whose rounded setpoint pair is within `tol` F (both setpoints) of a pair seen in the reference window."""
    ok = np.zeros(len(hs), dtype=bool)
    for a, b in pairs:
        ok |= (np.abs(hs - a) <= tol) & (np.abs(cs - b) <= tol)
    return ok


def window_state(f):
    """f: fan values of deep-idle rows.  ('on', v) | ('off', 0) | None"""
    if np.mean(f < 0.5) >= OFF_SHARE:
        return ("off", 0.0)
    if np.mean(f >= 2.5) >= ON_SHARE:
        v = float(pd.Series(f[f >= 2.5]).round(2).mode().iloc[0])
        if np.mean(np.abs(f - v) <= 1.25) >= LEVEL_SHARE:
            return ("on", v)
    return None


def _agree(x, y):
    return x is not None and y is not None and x[0] == y[0] and abs(x[1] - y[1]) <= 1.25


def latest_state(h, cutoff):
    """h: labelled rows of one household sorted by time, with a boolean column `deep`; cutoff: first timestamp NOT in the history.
    Returns None or {"off": bool, "levels": {schedule state: timer level}, ...}."""
    d = h[h.deep & h.fan_energy.notna() & (h.timestamp < cutoff)]
    day = pd.Timedelta(days=1)
    a = d[d.timestamp >= cutoff - 28 * day]
    b = d[d.timestamp >= cutoff - 14 * day]
    if len(a) < N28 or len(b) < N14:
        return None
    out = {"off": False, "levels": {}, "rows28": int(len(a)), "rows14": int(len(b))}
    sa, sb = window_state(a.fan_energy.to_numpy(float)), window_state(b.fan_energy.to_numpy(float))
    c = d[d.timestamp >= cutoff - OFF_DAYS * day]                      # window that must be clearly OFF
    sc = window_state(c.fan_energy.to_numpy(float)) if len(c) >= N14 else None
    out["pairs"] = {}
    if sc is not None and sc[0] == "off" and (OFF_DAYS < 28 or _agree(sa, sc)):
        out["off"] = True
        out["pairs"]["*"] = setpoint_pairs(c)
    else:
        par = (d.timestamp.dt.minute.to_numpy() // 30).astype(int)          # a "5 minutes per hour" timer runs in one half hour of each hour only
        sch = sched_str(d.Schedule)
        ts = d.timestamp
        fan = d.fan_energy.to_numpy(float)
        in28, in14 = (ts >= cutoff - 28 * day).to_numpy(), (ts >= cutoff - 14 * day).to_numpy()
        def clear_on(mask):
            if (mask & in28).sum() < NS28 or (mask & in14).sum() < NS14:
                return None
            ss = window_state(fan[mask & in28])
            return ss if (_agree(ss, window_state(fan[mask & in14])) and ss[0] == "on") else None

        def old_enough(mask, ss):                                  # the two preceding 28-day windows show the same state (>= 12 weeks in total)
            prev = [mask & (ts >= cutoff - (28 * k + 28) * day).to_numpy() & (ts < cutoff - 28 * k * day).to_numpy() for k in (1, 2)]
            return all(x.sum() >= NS28 and _agree(ss, window_state(fan[x])) for x in prev)

        for s in np.unique(sch[in28]):
            ms = sch == s
            ss = clear_on(ms)                                      # the timer runs in both half hours
            if ss is not None:
                if ss[1] <= MAX_LEVEL or old_enough(ms, ss):       # "fan ON" levels are fragile
                    out["levels"][f"{s}|0"] = out["levels"][f"{s}|1"] = ss[1]
                    out["pairs"][f"{s}|0"] = out["pairs"][f"{s}|1"] = setpoint_pairs(d[ms & in28])
                continue
            for q in (0, 1):                                       # a timer in one half hour only is fragile as well
                cell = ms & (par == q)
                sc = clear_on(cell)
                if sc is not None and old_enough(cell, sc):
                    out["levels"][f"{s}|{q}"] = sc[1]
                    out["pairs"][f"{s}|{q}"] = setpoint_pairs(d[cell & in28])
    if not out["off"] and not out["levels"]:
        return None
    out["age_days"] = {}                                                # reporting only: for how many 14-day windows has the state been the same
    for s, v in ([("*", 0.0)] if out["off"] else list(out["levels"].items())):
        dd = d if s == "*" else d[(sched_str(d.Schedule) == s.split("|")[0]) & ((d.timestamp.dt.minute // 30) == int(s.split("|")[1])).to_numpy()]
        ref, k = (("off", 0.0) if s == "*" else ("on", v)), 0
        while True:
            w = dd[(dd.timestamp >= cutoff - (14 * k + 14) * day) & (dd.timestamp < cutoff - 14 * k * day)]
            if len(w) < NS14 or not _agree(ref, window_state(w.fan_energy.to_numpy(float))):
                break
            k += 1
        out["age_days"][s] = 14 * k
    older = d[d.timestamp < cutoff - 28 * day]
    out["older_rows"] = int(len(older))
    if len(older) >= 50:
        fo = older.fan_energy.to_numpy(float)
        out["older_on_share"] = round(float(np.mean(fo >= 2.5)), 3)
        out["older_median"] = float(np.median(fo))
    return out


def apply_rule(pred, rows, pheat, pcool, states):
    """pred: pipeline fan; rows: household_id, timestamp, Schedule; pheat / pcool: predicted heating / cooling of the same
    rows; states: {household: latest_state dict}.  Returns (new prediction, report)."""
    order = np.lexsort((rows.timestamp.to_numpy(), rows.household_id.to_numpy()))      # the neighbour logic needs (household, time) order
    if not (order == np.arange(len(order))).all():
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        res, report = apply_rule(np.asarray(pred, float)[order], rows.iloc[order], np.asarray(pheat)[order], np.asarray(pcool)[order], states)
        return res[inv], report
    pred = np.asarray(pred, float)
    out = pred.copy()
    hh = rows.household_id.to_numpy()
    mon = rows.timestamp.dt.month.to_numpy()
    sched = np.char.add(np.char.add(sched_str(rows.Schedule), "|"), (rows.timestamp.dt.minute.to_numpy() // 30).astype(int).astype(str))
    deep = deep_idle(pheat, pcool, hh)
    idle_row = (np.asarray(pheat) == 0) & (np.asarray(pcool) == 0)
    hs = rows.Indoor_HeatSetpoint.round().fillna(-99).astype(int).to_numpy()
    cs = rows.Indoor_CoolSetpoint.round().fillna(-99).astype(int).to_numpy()
    report = {}
    for h, st in states.items():
        k = hh == h
        months = np.unique(mon[k])
        if st["off"]:
            k = k & (same_configuration(hs, cs, st["pairs"]["*"]) if GUARD else True)             # only thermostat configurations seen in the reference window
            dis = {int(m): float(np.mean(pred[k & (mon == m) & deep] >= 2.5)) for m in months if (k & (mon == m) & deep).sum() >= MIN_ROWS}
            if dis and max(dis.values()) >= TRIGGER:                                             # stale in one month -> the household's idle rows of every month
                idx = np.flatnonzero(k & idle_row)                                               # rows with predicted heating or cooling keep the pipeline value
                out[idx] = 0.0
                report[int(h)] = {"action": "off", "disagree": {m: round(v, 3) for m, v in dis.items()}, "rows": int((out[idx] != pred[idx]).sum())}
            continue
        for s, v in st["levels"].items():
            ks = k & (sched == s) & (same_configuration(hs, cs, st["pairs"][s]) if GUARD else True)
            dis = {int(m): float(np.mean(pred[ks & (mon == m)] < v - 1.25)) for m in months if (ks & (mon == m)).sum() >= MIN_ROWS}   # with an active timer the fan is >= v - 1.25 in ~90% of ALL rows
            if dis and max(dis.values()) >= TRIGGER:
                hit = [m for m, x in dis.items() if x >= TRIGGER] if v > MAX_LEVEL else list(months)   # "fan ON" has more structure inside the state: only the months that disagree
                idx = np.flatnonzero(ks & np.isin(mon, hit))
                out[idx] = np.maximum(out[idx], v)
                r = report.setdefault(int(h), {"action": "floor", "cells": {}, "rows": 0})
                r["cells"][s] = {"level": v, "disagree": {m: round(x, 3) for m, x in dis.items()}}
                r["rows"] += int((out[idx] != pred[idx]).sum())
    return out, report


def all_states(train, cutoff):
    t = train.sort_values(["household_id", "timestamp"])
    t = t.assign(deep=deep_idle(t.heating_energy.to_numpy(float), t.cooling_energy.to_numpy(float), t.household_id.to_numpy()))
    states = {}
    for h, g in t[t.timestamp < cutoff].groupby("household_id"):
        s = latest_state(g, cutoff)
        if s is not None:
            states[int(h)] = s
    return states


def fit(a):
    import lightgbm as lgb
    from experiments.hurdle import load_features
    from experiments.v17_fan_fold import hidden_mask, month_cap
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN_H / "manifest.json").read_text())["spec"]
    X = xtr.loc[:, spec["features"]]
    y = train.heating_energy.to_numpy(float)
    mon = train.timestamp.dt.month.to_numpy()
    params = dict(spec["parameters"], num_threads=a.threads)
    for sim in a.sims:
        D = FAN / sim
        if (D / "heat.npz").exists():
            continue
        hid = hidden_mask(train, sim)
        fitm = np.isfinite(y) & ~hid & (mon <= month_cap(sim))
        fp = fitm & (np.nan_to_num(y) > 0)
        clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fitm], (y[fitm] > 0).astype(int), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]["classifier"]))
        prob = clf.predict(X[hid], num_threads=a.threads)
        q = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=spec["categorical_features"]),
                                       num_boost_round=int(spec["rounds"][str(al)])).predict(X[hid], num_threads=a.threads) for al in spec["levels"]])
        np.savez(D / "heat.npz", pos=np.flatnonzero(hid), prob=prob, q=q)
        log(sim, "heating marginal saved; mean P(on)", round(float(prob.mean()), 4))


def predict(a):
    from experiments import v10_conditional_confidence as m
    from experiments.hurdle import mixture_median
    from experiments.v17_fan_fold import CLF_SCALE, month_cap
    parent, math = m.parent, m.math
    pooled = parent.legacy_functions()["pooled_median"]
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    mon = train.timestamp.dt.month.to_numpy()
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    lvh = json.loads((FROZEN_H / "manifest.json").read_text())["spec"]["levels"]
    RES.mkdir(parents=True, exist_ok=True)
    for sim in a.sims:
        D = FAN / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        cov = parent.COVARIATES
        fitf = train.loc[~hid & (mon <= month_cap(sim)), cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool, heat = np.load(D / "base.npz"), np.load(D / "cool.npz"), np.load(D / "heat.npz")
        assert (heat["pos"] == pos).all()
        P = np.load(D / "clf.npy")[CLF_SCALE.index(1)]
        p = P / P.sum(axis=1, keepdims=True)
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
        energy = {"cooling": (cool["pc"], cool["qc"]), "heating": (heat["prob"], heat["q"])}
        s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
        s11 = proc(m.predict(ctx, energy, fan, tables, w)[0])
        cspec = json.loads((ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly/spec.json").read_text())
        np.savez(RES / f"{sim}.npz", pos=pos, s10=s10, s11=s11, pheat=mixture_median(heat["prob"], heat["q"], lvh), pcool=mixture_median(cool["pc"], cool["qc"], cspec["levels"]))
        y = train.fan_energy.to_numpy(float)[pos]
        ok = np.isfinite(y)
        log(sim, f"rows {len(pos)}  S10 {np.abs(y - s10)[ok].mean():.4f}  S11 {np.abs(y - s11)[ok].mean():.4f}")


def sim(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    tot = []
    for name in a.sims:
        z = np.load(RES / f"{name}.npz")
        pos = z["pos"]
        rows = train.iloc[pos]
        y = rows.fan_energy.to_numpy(float)
        ok = np.isfinite(y)
        cutoff = rows.timestamp.min().normalize() if name == "fsep" else pd.Timestamp(year=2017, month=int(name[2]) + 1, day=1, tz=rows.timestamp.dt.tz)
        states = all_states(train, cutoff)
        pred = z["s11"]
        new, rep = apply_rule(pred, rows, z["pheat"], z["pcool"], states)
        hh = rows.household_id.to_numpy()
        mon = rows.timestamp.dt.month.to_numpy()
        e0, e1 = np.abs(y - pred), np.abs(y - new)
        print(f"\n{name}: cutoff {cutoff.date()}  households with a clear latest state {len(states)} (timer {sum(not s['off'] for s in states.values())}, off {sum(s['off'] for s in states.values())});"
              f"  fan MAE {e0[ok].mean():.4f} -> {e1[ok].mean():.4f}  ({(e1[ok].mean() - e0[ok].mean()):+.4f})")
        for h, r in rep.items():
            st = states[h]
            k = (hh == h) & ok
            tot.append(dict(sim=name, hh=h, state="off" if st["off"] else "on", levels=json.dumps(sorted(set(st["levels"].values()))), older_on=st.get("older_on_share"), older_median=st.get("older_median"),
                            action=r["action"], rows=r["rows"], mae_before=e0[k].mean(), mae_after=e1[k].mean(), delta=e1[k].mean() - e0[k].mean(), truth_mean=y[k].mean(), pred_mean=pred[k].mean(), new_mean=new[k].mean(), n=int(k.sum())))
    T = pd.DataFrame(tot)
    if len(T):
        pd.set_option("display.width", 250)
        pd.set_option("display.max_rows", 300)
        print(T.round(3).to_string())
        print("\nhouseholds better / worse by action:", T.groupby("state").delta.agg(better=lambda v: int((v < 0).sum()), worse=lambda v: int((v > 0).sum()), mean="mean").round(3).to_dict("index"))
        T.to_csv(RES / "rule_sim.csv", index=False)


def build(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    sub = pd.read_csv(a.base)
    assert (sub.id.to_numpy() == test.id.to_numpy()).all()
    cutoff = test.timestamp.min().normalize()
    states = all_states(train, cutoff)
    old = sub.fan_energy.to_numpy(float)
    ph, pc = sub.heating_energy.to_numpy(float), sub.cooling_energy.to_numpy(float)
    new, rep = apply_rule(old, test, ph, pc, states)
    if a.only:
        keep = np.isin(test.household_id.to_numpy(), a.only)
        new = np.where(keep, new, old)
        rep = {h: r for h, r in rep.items() if h in a.only}
    if a.skip:
        keep = ~np.isin(test.household_id.to_numpy(), a.skip)
        new = np.where(keep, new, old)
        rep = {h: r for h, r in rep.items() if h not in a.skip}
    new = np.rint(np.clip(new, 0, 30) * 4) / 4
    hh = test.household_id.to_numpy()
    summary = {}
    for h, r in rep.items():
        k = hh == h
        summary[h] = dict(state=states[h], trigger=r, moved_score_units=round(float(0.2 * np.abs(new[k] - old[k]).sum() / len(test)), 5),
                          mean_before=round(float(old[k].mean()), 3), mean_after=round(float(new[k].mean()), 3))
        print(f"household {h}: {summary[h]}")
    out = sub.copy()
    out["fan_energy"] = new
    for c in ("indoor_temperature", "cooling_energy", "heating_energy"):
        assert (out[c].to_numpy() == sub[c].to_numpy()).all()
    assert np.isfinite(new).all() and new.min() >= 0 and new.max() <= 30
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    moved = float(0.2 * np.abs(new - old).mean())
    Path(a.out).with_suffix(".json").write_text(json.dumps({"base": str(a.base), "parameters": dict(N28=N28, N14=N14, NS28=NS28, NS14=NS14, MIN_ROWS=MIN_ROWS, ON_SHARE=ON_SHARE, LEVEL_SHARE=LEVEL_SHARE, OFF_SHARE=OFF_SHARE, TRIGGER=TRIGGER, MAX_LEVEL=MAX_LEVEL),
                                                             "households": {str(k): v for k, v in summary.items()}, "moved_score_units": round(moved, 5)}, indent=1))
    print(f"wrote {a.out}: households {sorted(summary)}, rows changed {(new != old).sum()}, moves {moved:.5f} score units")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["fit", "predict", "sim", "build", "states"], required=True)
    ap.add_argument("--sims", nargs="+", default=["fw689", "fw578", "fw799"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--base", default=str(ROOT / "optimized/v18/submission_v18b_Fq1_x6_pool0_c05.csv"))
    ap.add_argument("--out", default=str(ROOT / "optimized/v19/submission_v19a_F_recency.csv"))
    ap.add_argument("--only", nargs="+", type=int, default=None)
    ap.add_argument("--skip", nargs="+", type=int, default=None)
    ap.add_argument("--off-days", type=int, default=None, help="override OFF_DAYS (window that must be clearly OFF; default 14)")
    ap.add_argument("--no-guard", action="store_true", help="v19a behaviour: ignore the setpoint configuration of the prediction rows")
    a = ap.parse_args()
    if a.off_days:
        OFF_DAYS = a.off_days
    if a.no_guard:
        GUARD = False
    if a.what == "states":
        train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
        test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
        st = all_states(train, test.timestamp.min().normalize())
        print(pd.DataFrame(st).T.to_string())
    else:
        {"fit": fit, "predict": predict, "sim": sim, "build": build}[a.what](a)
