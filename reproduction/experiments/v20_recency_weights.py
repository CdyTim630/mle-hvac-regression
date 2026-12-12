"""v20: time-decay sample weights for a one-month-ahead forecast (forward September: fit January-August, predict September).

Every component is a cross-sectional model in which a row of January counts as much as a row of last week.  For the
month right after the training period the household's most recent behaviour should count more (regimes: circulation
timer, windows-open season, air-conditioning habits).  Weight of a training row = max(0.5 ** (age_days / halflife), floor).

  --target T    : the two indoor-temperature tree models (frozen no-annual specifications)
  --target fan  : the four-state fan classifier (rounds x1) -> clf_recency.npz in the fsep fold (evaluate with --what eval)
  --target cool : the cooling hurdle (classifier + three positive quantiles)
Output: results/optimization_v20/recency_{target}_fsep.npz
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
RES = ROOT / "experiments/results/optimization_v20"
FAN = ROOT / "experiments/results/optimization_v17/fan"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def weights(train, cap_month, halflife, floor):
    end = pd.Timestamp(year=2017, month=cap_month + 1, day=1, tz=train.timestamp.dt.tz)
    age = (end - train.timestamp).dt.total_seconds().to_numpy() / 86400.0
    return np.maximum(0.5 ** (age / halflife), floor)


def fit(a):
    import lightgbm as lgb
    from experiments.hurdle import load_features, mixture_median
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    mon = train.timestamp.dt.month.to_numpy()
    ev = mon == 9
    pos = np.flatnonzero(ev)
    path = RES / f"recency_{a.target}_fsep.npz"
    done = dict(np.load(path)) if path.exists() else {}
    done["pos"] = pos
    for hl in a.halflife:
        for fl in a.floor:
            tag = f"h{hl:g}_f{fl:g}"
            w = weights(train, 8, hl, fl)
            if a.target == "T":
                from experiments.v13_shift_stack import COMP, OUT, T, anchor, tree_ensemble
                y = train[T].to_numpy(float)
                fitm = (mon <= 8) & ~np.isnan(y)
                s1 = np.load(OUT / "stage1_forward_sep.npz")
                yt = y[pos]
                ok = np.isfinite(yt)
                for short, name in [("sp", "indoor_temperature__global_strong_physical"), ("tr", "indoor_temperature__global_thermal_residual")]:
                    key = f"{short}_{tag}"
                    if key not in done:
                        spec = json.loads((COMP / f"{name}__noannual/spec.json").read_text())
                        X = xtr.loc[:, spec["features"]]
                        t0 = time.time()
                        model = lgb.train(dict(spec["parameters"], num_threads=a.threads), lgb.Dataset(X[fitm], y[fitm] - anchor(X[fitm], spec["anchor"]), weight=w[fitm], categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]))
                        done[key] = model.predict(X[ev], num_threads=a.threads) + anchor(X[ev], spec["anchor"])
                        np.savez(path, **done)
                        log("T", short, tag, f"{time.time()-t0:.0f}s")
                    print(f"  {short} {tag}: MAE {np.abs(yt - done[key])[ok].mean():.4f}  (unweighted {np.abs(yt - s1[short])[ok].mean():.4f})", flush=True)
                e0 = tree_ensemble(s1["sp"], s1["tr"], s1["local"], s1["avail"])
                e1 = tree_ensemble(done[f"sp_{tag}"], done[f"tr_{tag}"], s1["local"], s1["avail"])
                print(f"  tree ensemble {tag}: {np.abs(yt - e1)[ok].mean():.4f}  (unweighted {np.abs(yt - e0)[ok].mean():.4f});  mean of both: {np.abs(yt - (e0 + e1) / 2)[ok].mean():.4f}", flush=True)
            elif a.target == "fan":
                HALF = ROOT / "optimized/half_hour_candidate/models"
                x2 = xtr.copy()
                x2["half_hour_slot"] = train.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
                y = train.fan_energy.to_numpy(float)
                okf = np.isfinite(y)
                cls = np.where(y == 0, 0, np.where(y == 5, 1, np.where(y == 30, 3, 2))).astype(np.int32)
                contract = json.loads((HALF / "classifier.json").read_text())["contract"]
                names = lgb.Booster(model_file=str(HALF / "classifier.txt")).feature_name()
                fitm = okf & (mon <= 8)
                key = f"clf_{tag}"
                if key not in done:
                    t0 = time.time()
                    model = lgb.train(dict(contract["parameters"], num_threads=a.threads), lgb.Dataset(x2.loc[fitm, names], cls[fitm], weight=w[fitm], categorical_feature=contract["categorical_features"]), num_boost_round=int(contract["rounds"]))
                    done[key] = model.predict(x2.loc[ev, names], num_threads=a.threads).astype(np.float32)
                    np.savez(path, **done)
                    log("fan classifier", tag, f"{time.time()-t0:.0f}s")
            elif a.target == "cool":
                COOL = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
                spec = json.loads((COOL / "spec.json").read_text())
                X = xtr.loc[:, spec["features"]]
                y = train.cooling_energy.to_numpy(float)
                fitm = np.isfinite(y) & (mon <= 8)
                params = dict(spec["parameters"], num_threads=a.threads)
                if f"p_{tag}" not in done:
                    t0 = time.time()
                    clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fitm], (y[fitm] > 0).astype(int), weight=w[fitm], categorical_feature=spec["categorical_features"]), num_boost_round=int(spec["rounds"]["classifier"]))
                    done[f"p_{tag}"] = clf.predict(X[ev], num_threads=a.threads)
                    fp = fitm & (np.nan_to_num(y) > 0)
                    done[f"q_{tag}"] = np.column_stack([lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], weight=w[fp], categorical_feature=spec["categorical_features"]),
                                                                  num_boost_round=int(spec["rounds"][str(al)])).predict(X[ev], num_threads=a.threads) for al in spec["levels"]])
                    np.savez(path, **done)
                    log("cooling hurdle", tag, f"{time.time()-t0:.0f}s")
                yt = y[pos]
                ok = np.isfinite(yt)
                z = np.load(FAN / "fsep/cool.npz")
                q4 = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
                p0 = q4(mixture_median(z["pc"], z["qc"], spec["levels"]))
                p1 = q4(mixture_median(done[f"p_{tag}"], done[f"q_{tag}"], spec["levels"]))
                print(f"  cooling hurdle {tag}: MAE {np.abs(yt - p1)[ok].mean():.4f}  (unweighted {np.abs(yt - p0)[ok].mean():.4f})", flush=True)


def evaluate_fan(a):
    from experiments import v10_conditional_confidence as m
    from experiments.v17_fan_fold import CLF_SCALE
    parent, math = m.parent, m.math
    pooled = parent.legacy_functions()["pooled_median"]
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    mon = train.timestamp.dt.month.to_numpy()
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    D = FAN / "fsep"
    pos = np.load(D / "pos.npy")
    hid = np.zeros(len(train), dtype=bool)
    hid[pos] = True
    y = train.fan_energy.to_numpy(float)[pos]
    ok = np.isfinite(y)
    hh = train.household_id.to_numpy()[pos]
    cov = parent.COVARIATES
    fitf = train.loc[~hid & (mon <= 8), cov + parent.TARGETS]
    fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
    ctx = train.loc[hid, cov].reset_index(drop=True)
    _, n, w = m.support_weights(fitf, ctx)
    base, cool, heat = np.load(D / "base.npz"), np.load(D / "cool.npz"), np.load(D / "heat.npz")
    q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
    energy = {"cooling": (cool["pc"], cool["qc"]), "heating": (heat["prob"], heat["q"])}
    S = np.load(RES / "recency_fan_fsep.npz")
    ref = np.load(D / "clf.npy")[CLF_SCALE.index(1)].astype(float)
    res = {}
    for name, P in [("unweighted (saved)", ref)] + [(k, S[k].astype(float)) for k in S.files if k.startswith("clf_")] + [("mean saved + " + k, (ref + S[k].astype(float)) / 2) for k in S.files if k.startswith("clf_")]:
        p = P / P.sum(axis=1, keepdims=True)
        fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
        s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
        s11 = proc(m.predict(ctx, energy, fan, tables, w)[0])
        res[name] = s11
        d = pd.Series((np.abs(y - s11) - np.abs(y - res["unweighted (saved)"]))[ok]).groupby(hh[ok]).mean()
        print(f"fsep fan {name:32s} S10 {np.abs(y - s10)[ok].mean():.4f}  S11 {np.abs(y - s11)[ok].mean():.4f}   households better {int((d < 0).sum())} worse {int((d > 0).sum())}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["fit", "eval"], default="fit")
    ap.add_argument("--target", choices=["T", "fan", "cool"], default="T")
    ap.add_argument("--halflife", type=float, nargs="+", default=[45.0])
    ap.add_argument("--floor", type=float, nargs="+", default=[0.25])
    ap.add_argument("--threads", type=int, default=14)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.what == "eval":
        evaluate_fan(a)
    else:
        fit(a)
