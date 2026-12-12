"""v20: carry the household's most recent temperature level into the next month (forward September).

The temperature trees have no time input, so a household whose indoor level drifted in the last weeks (windows-open
season, a changed habit) is fitted "on average".  The IN-SAMPLE residual of the fitted model over the last days of
the training period measures that drift; this script refits the two tree models on January-August, takes each
household's mean residual over the last --days days of August and tests  prediction + c * residual  on September,
by week (the carry-over should fade).
Output: results/optimization_v20/t_level_carry_fsep.npz (pos, last-days residual per row for sp / tr)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import load_features  # noqa: E402
from experiments.v13_shift_stack import COMP, OUT, T, anchor, tree_ensemble  # noqa: E402

RES = ROOT / "experiments/results/optimization_v20"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    mon = train.timestamp.dt.month.to_numpy()
    day = train.timestamp.dt.day.to_numpy()
    y = train[T].to_numpy(float)
    fit = (mon <= 8) & ~np.isnan(y)
    ev = mon == 9
    pos = np.flatnonzero(ev)
    last = np.flatnonzero((mon == 8) & (day >= 4))                 # the last four weeks of August (in-sample rows)
    s1 = np.load(OUT / "stage1_forward_sep.npz")
    path = RES / "t_level_carry_fsep.npz"
    if path.exists():
        z = dict(np.load(path))
    else:
        z = {"pos": pos, "last": last}
        for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
            spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
            X = xtr.loc[:, spec["features"]]
            t0 = time.time()
            model = lgb.train(dict(spec["parameters"], num_threads=a.threads), lgb.Dataset(X[fit], y[fit] - anchor(X[fit], spec["anchor"]), categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]))
            z[f"{short}_last"] = model.predict(X.iloc[last], num_threads=a.threads) + anchor(X.iloc[last], spec["anchor"])
            chk = model.predict(X[ev], num_threads=a.threads) + anchor(X[ev], spec["anchor"])
            log(short, f"{time.time()-t0:.0f}s  refit reproduces the saved forward prediction: max diff {np.abs(chk - s1[short]).max():.2e}")
        np.savez(path, **z)
    hh_last, hh_ev = train.household_id.to_numpy()[last], train.household_id.to_numpy()[pos]
    d_last = day[last]
    yl, yt = y[last], y[pos]
    ok = np.isfinite(yt)
    ens_last = 0.25 * z["sp_last"] + 0.75 * z["tr_last"]
    res = yl - ens_last
    tree = tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"])
    wk = (day[pos] - 1) // 7
    mae = lambda p, k=ok: float(np.abs(yt - p)[k].mean())  # noqa: E731
    print(f"in-sample MAE of the tree mix over the last 4 weeks of August: {np.nanmean(np.abs(res)):.4f};  forward September tree ensemble: {mae(tree):.4f}")
    for days in (7, 14, 28):
        sel = np.isfinite(res) & (d_last > 31 - days)
        r_mean = pd.Series(res[sel]).groupby(hh_last[sel]).mean()
        r_med = pd.Series(res[sel]).groupby(hh_last[sel]).median()
        print(f"last {days} days: households {len(r_mean)}; SD of the household mean residual {r_mean.std():.3f} (median residual {r_med.std():.3f})")
        for name, r in (("mean", r_mean), ("median", r_med)):
            add = pd.Series(hh_ev).map(r).fillna(0).to_numpy()
            line = f"   {name:6s}"
            for c in (0.5, 1.0, 2.0, 3.0):
                line += f" | c={c}: {mae(tree + c * add):.4f}"
            print(line)
            print("          by week at c=1:", {int(k): round(mae(tree + add, ok & (wk == k)) - mae(tree, ok & (wk == k)), 4) for k in range(5)}, " at c=2:", {int(k): round(mae(tree + 2 * add, ok & (wk == k)) - mae(tree, ok & (wk == k)), 4) for k in range(5)})
        # how well does the last-days residual predict the household's forward bias?
        fb = pd.Series((yt - tree)[ok]).groupby(hh_ev[ok]).mean()
        j = pd.concat([r_mean.rename("r"), fb.rename("fb")], axis=1).dropna()
        print(f"          correlation(household residual of the last {days} days, household forward bias in September): {j.r.corr(j.fb):.3f}; regression slope {np.polyfit(j.r, j.fb, 1)[0]:.2f}")


if __name__ == "__main__":
    main()
