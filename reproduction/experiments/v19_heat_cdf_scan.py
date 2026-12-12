"""v19: the heating AMOUNT from threshold classifiers instead of pinball-loss quantile regressors (winter folds).

The hurdle predicts  median = 0 if p <= .5, else the positive-part quantile at level 1 - .5 / p,  interpolated between
three positive-only quantile regressors (levels .1 / .3 / .5).  Here the positive-part distribution is estimated the
other way round: binary classifiers P(y > t | y > 0) for a grid of thresholds t (trained on the positive rows only,
same features and parameters as the quantile models), i.e. the conditional CDF at fixed minutes, inverted at the
needed level.  Logistic loss on a threshold uses every positive row for every threshold; the pinball loss learns each
level separately and is known to be noisy for tree ensembles.

Partial-winter simulations gap / s2 / s3 (three household folds, the rows of v16_heat_stage1_lead.py); the occurrence
probability is the saved lead + r2 one, so only the amount model changes.
Output: results/optimization_v19/heat_cdf_{sim}.npz (pos, exceed [rows x thresholds]) and heat_cdf_scan.json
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
from experiments.hurdle import load_features, mixture_median  # noqa: E402
from experiments.v16_heat_stage1_lead import FROZEN, PARTIAL  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

RES = ROOT / "experiments/results/optimization_v19"
THRESHOLDS = (1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.5, 25.0, 27.5, 29.75)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cdf_median(prob, exceed, thresholds, top=30.0):
    """Median of the zero-inflated distribution: P(y > 0) = prob, P(y > t | y > 0) = exceed[:, k] at thresholds[k].
    The conditional CDF is made monotone and interpolated linearly between (0, 0), the thresholds and (top, 1)."""
    ex = np.minimum.accumulate(np.clip(exceed, 0, 1), axis=1)
    cdf = np.column_stack([np.zeros(len(prob)), 1 - ex, np.ones(len(prob))])
    grid = np.array([0.0, *thresholds, top])
    alpha = np.maximum(1 - 0.5 / np.maximum(prob, 1e-12), 0)
    out = np.zeros(len(prob))
    right = np.array([np.searchsorted(c, a, side="left") for c, a in zip(cdf, alpha)]).clip(1, len(grid) - 1)
    left = right - 1
    r = np.arange(len(prob))
    span = cdf[r, right] - cdf[r, left]
    frac = np.where(span > 1e-12, (alpha - cdf[r, left]) / np.maximum(span, 1e-12), 0.0)
    out = grid[left] + np.clip(frac, 0, 1) * (grid[right] - grid[left])
    return np.where(prob > 0.5, out, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap", "s2", "s3"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--rounds", nargs="+", type=int, default=[300, 600, 1000, 1500])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((FROZEN / "manifest.json").read_text())["spec"]
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads, objective="binary")
    X = pd.concat([xtr.loc[:, spec["features"]], lead_features(train)[HSP_LEADS]], axis=1)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    y = train.heating_energy.to_numpy(float)
    ok = ~np.isnan(y)
    join = train.groupby("household_id").timestamp.min().dt.month
    ref = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
    rows = []
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    for name in a.sims:
        joins, hidden = PARTIAL[name]
        members = np.array(sorted(join.index[join.isin(joins)]))
        perm = np.random.RandomState(20261126).permutation(members)
        fold = {int(h): i % 3 for i, h in enumerate(perm)}
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        target_rows = (hfold >= 0) & np.isin(m, hidden)
        pos = np.flatnonzero(target_rows)
        assert (ref[f"{name}_pos"] == pos).all()
        path = RES / f"heat_cdf_{name}.npz"
        if path.exists():
            E = np.load(path)["exceed"]
        else:
            E = np.zeros((len(a.rounds), len(pos), len(THRESHOLDS)))
            for k in range(3):
                hide = target_rows & (hfold == k)
                idx = np.flatnonzero(hide)
                w = np.searchsorted(pos, idx)
                fp = ok & ~hide & (np.nan_to_num(y) > 0)
                t0 = time.time()
                for j, t in enumerate(THRESHOLDS):
                    clf = lgb.train(params, lgb.Dataset(X[fp], (y[fp] > t).astype(int), categorical_feature=cats), num_boost_round=max(a.rounds))
                    for i, r in enumerate(a.rounds):
                        E[i, w, j] = clf.predict(X.iloc[idx], num_iteration=r, num_threads=a.threads)
                log(name, "fold", k, f"positive rows {int(fp.sum())}  {time.time()-t0:.0f}s")
            np.savez(path, pos=pos, exceed=E, thresholds=np.array(THRESHOLDS), rounds=np.array(a.rounds))
        yt = y[pos]
        okt = np.isfinite(yt)
        prob, q = ref[f"{name}_prob"], ref[f"{name}_q"]
        base = quant(mixture_median(prob, q, levels))
        on = okt & (base > 0)
        r0 = {"sim": name, "amount": "quantiles r2 (submitted)", "MAE": float(np.abs(yt - base)[okt].mean()), "MAE_pred_on": float(np.abs(yt - base)[on].mean())}
        rows.append(r0)
        log(json.dumps(r0))
        for i, r in enumerate(a.rounds):
            pred = quant(cdf_median(prob, E[i], THRESHOLDS))
            for wq in (0.0, 0.5):                                      # CDF alone / average with the quantile-based median
                v = quant((1 - wq) * pred + wq * base) if wq else pred
                rr = {"sim": name, "amount": f"cdf x{r}" + (" avg" if wq else ""), "MAE": float(np.abs(yt - v)[okt].mean()), "MAE_pred_on": float(np.abs(yt - v)[on].mean())}
                rows.append(rr)
                log(json.dumps(rr))
    (RES / "heat_cdf_scan.json").write_text(json.dumps(rows, indent=1))
    tab = pd.DataFrame(rows)
    print(tab.pivot_table(index="amount", columns="sim", values="MAE", sort=False).round(4).to_string())
    print(tab.pivot_table(index="amount", columns="sim", values="MAE_pred_on", sort=False).round(4).to_string())


if __name__ == "__main__":
    main()
