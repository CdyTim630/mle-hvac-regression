"""Standalone household-model benchmark; preserves main artifacts and submission.

Models use only labels strictly before the outer validation cutoff.  Optional
early stopping uses the final 20 percent of each household's TRAINING period,
then refits on all permitted history.  Outer validation labels only score the
resulting candidate; they never determine household gates or tree counts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_hvac as core

OWN_TARGETS = ["indoor_temperature", "cooling_energy", "fan_energy"]


def indoor_anchor(x, method):
    if method == "midpoint":
        return x.setpoint_midpoint.fillna(72).to_numpy()
    if method == "weather":
        heat = x.Indoor_HeatSetpoint.fillna(68).to_numpy()
        cool = x.Indoor_CoolSetpoint.fillna(76).to_numpy()
        weather = x.Outdoor_Temperature_mean_48.fillna(72).to_numpy()
        return np.clip(weather, np.minimum(heat, cool), np.maximum(heat, cool))
    return np.zeros(len(x))


def fit_household(hh, train_idx, valid_idx, train, valid, X, XV, columns, args):
    outputs = {}
    if len(train_idx) < args.minimum_rows:
        return hh, valid_idx, outputs, None
    xx, xp = X.loc[train_idx, columns], XV.iloc[valid_idx][columns]
    weather = train.loc[train_idx, "Outdoor_Temperature"]
    low, high = weather.quantile([0.01, 0.99])
    vw = valid.iloc[valid_idx].Outdoor_Temperature
    outside = np.maximum(np.maximum(low - vw.to_numpy(), vw.to_numpy() - high), 0)
    coverage_weight = np.clip(1 - outside / 15, 0, 1)
    coverage_weight = np.nan_to_num(coverage_weight, nan=0)
    coverage_weight *= min(1.0, len(train_idx) / 2016)
    cats = [c for c in core.CATEGORICAL if c in columns]
    params = dict(objective="regression_l1", metric="l1", learning_rate=0.05,
                  num_leaves=15, min_data_in_leaf=25, feature_fraction=0.9,
                  lambda_l2=5, max_bin=63, verbosity=-1, num_threads=1,
                  seed=20261008, deterministic=True, force_col_wise=True)
    for target in OWN_TARGETS:
        y = train.loc[train_idx, target]
        mask = y.notna()
        if mask.sum() < args.minimum_rows:
            continue
        x, y = xx.loc[mask], y.loc[mask]
        if target == "indoor_temperature":
            y = y - indoor_anchor(x, args.indoor_anchor)
        rounds = args.rounds
        # Constant TRAINING labels give a valid model for the observed regime;
        # coverage-aware blending keeps the global model outside that regime.
        if y.nunique() == 1:
            prediction = np.full(len(xp), y.iloc[0], dtype=float)
            rounds = 0
        else:
            if args.inner_validation and len(y) >= 1440:
                ordered = train.loc[y.index].sort_values("timestamp").index
                boundary = max(672, int(len(ordered) * 0.8))
                inner_fit, inner_val = ordered[:boundary], ordered[boundary:]
                dfit = lgb.Dataset(x.loc[inner_fit], label=y.loc[inner_fit], categorical_feature=cats)
                dval = lgb.Dataset(x.loc[inner_val], label=y.loc[inner_val], reference=dfit)
                fitted = lgb.train(params, dfit, num_boost_round=args.rounds,
                                   valid_sets=[dval], callbacks=[lgb.early_stopping(30, verbose=False)])
                rounds = max(10, fitted.best_iteration)
            dataset = lgb.Dataset(x, label=y, categorical_feature=cats)
            model = lgb.train(params, dataset, num_boost_round=rounds)
            prediction = model.predict(xp, num_threads=1)
        if target != "indoor_temperature":
            prediction = np.maximum(prediction, 0)
        else:
            prediction += indoor_anchor(xp, args.indoor_anchor)
        outputs[target] = (prediction, rounds, len(y))
    return hh, valid_idx, outputs, coverage_weight


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folds", nargs="+", default=["april", "september"])
    p.add_argument("--rounds", type=int, default=220)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--minimum-rows", type=int, default=672)
    p.add_argument("--inner-validation", action="store_true")
    p.add_argument("--indoor-anchor", choices=["none", "midpoint", "weather"], default="none")
    p.add_argument("--tag", default="fixed220")
    p.add_argument("--baseline-submission", type=Path, default=ROOT / "submission.csv")
    args = p.parse_args()
    out = ROOT / "experiments/results/per_household" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    train, test = core.read_data(ROOT / "ntu-115-1-ml-learning-tech-reg-game")
    cache = ROOT / "experiments/cache/train_features.pkl"
    if cache.exists():
        X = pd.read_pickle(cache)
    else:
        X, _ = core.make_features(train, test)
    columns = [c for c in X.columns if c not in ["household_id", "year_sin", "year_cos"]]
    reports = {}
    for name, start, end in [*core.FOLDS, ("test", "2017-10-01", "2018-01-01")]:
        if name not in args.folds:
            continue
        t0 = time.monotonic()
        fit_mask = train.timestamp.lt(pd.Timestamp(start, tz="UTC"))
        vm = train.timestamp.ge(pd.Timestamp(start, tz="UTC")) & train.timestamp.lt(pd.Timestamp(end, tz="UTC"))
        if name == "test":
            valid = test.reset_index(drop=True)
            XV = pd.read_pickle(ROOT / "experiments/cache/test_features.pkl")
            base_data = pd.read_csv(args.baseline_submission).set_index("id")
            baseline = base_data.loc[valid.id, core.TARGETS].to_numpy()
        else:
            valid = train.loc[vm].reset_index(drop=True)
            XV = X.loc[vm].reset_index(drop=True)
            base_data = pd.read_csv(ROOT / f"artifacts/validation_{name}.csv.gz")
            assert np.array_equal(base_data.id.to_numpy(), valid.id.to_numpy())
            baseline = base_data[[f"pred_{t}" for t in core.TARGETS]].to_numpy()
        local = baseline.copy()
        weight = np.zeros((len(valid), 4))
        available = np.zeros((len(valid), 4), dtype=bool)
        fit_groups = train.loc[fit_mask].groupby("household_id").groups
        val_groups = valid.groupby("household_id").indices
        metadata = []
        tasks = [(hh, fit_groups[hh], idx) for hh, idx in val_groups.items() if hh in fit_groups]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fit_household, hh, ti, vi, train, valid, X, XV, columns, args)
                       for hh, ti, vi in tasks]
            for k, f in enumerate(as_completed(futures), 1):
                hh, idx, outputs, coverage = f.result()
                for target, (pred, rounds, n) in outputs.items():
                    j = core.TARGETS.index(target)
                    local[idx, j] = pred
                    weight[idx, j] = coverage
                    available[idx, j] = True
                    metadata.append(dict(household_id=int(hh), target=target, rounds=int(rounds), rows=int(n)))
                if k % 20 == 0 or k == len(futures):
                    print(name, f"{k}/{len(futures)} households", f"{time.monotonic()-t0:.1f}s", flush=True)
        seen = valid.household_id.isin(fit_groups).to_numpy()
        predictions = {"global": baseline, "local": local}
        for alpha in [.25, .5, .75]:
            predictions[f"blend_{alpha}"] = baseline * (1 - alpha) + local * alpha
            predictions[f"coverage_{alpha}"] = baseline + alpha * weight * (local - baseline)
        predictions["target_blend"] = baseline + (local - baseline) * np.array([.25, .5, 0, .25])
        report = {}
        for label, pred in predictions.items():
            np.save(out / f"{name}_{label}.npy", pred)
            if name != "test":
                report[label] = {"overall": core.score(valid, pred), "seen": core.score(valid, pred, seen),
                                 "cold": core.score(valid, pred, valid.Outdoor_Temperature.lt(50))}
                print(name, label, report[label]["overall"]["weighted_mae"], report[label]["overall"]["mae"], flush=True)
            else:
                assert np.isfinite(pred).all()
                assert (pred[:, 1:] >= 0).all()
                report[label] = {"rows": len(pred), "finite": True, "hvac_nonnegative": True}
        np.save(out / f"{name}_id.npy", valid.id.to_numpy())
        np.save(out / f"{name}_coverage_weight.npy", weight)
        np.save(out / f"{name}_available.npy", available)
        pd.DataFrame(metadata).to_csv(out / f"{name}_models.csv", index=False)
        reports[name] = report
        core.save_json(out / "metrics.json", reports)
    core.save_json(out / "configuration.json", {**vars(args), "baseline_submission": str(args.baseline_submission), "features": columns,
                                                "lightgbm_version": lgb.__version__})


if __name__ == "__main__":
    main()
