"""Controlled global model experiments; never overwrite the submitted baseline."""
from __future__ import annotations
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_hvac as core

FOLDS = {"april": ("2017-04-01", "2017-05-01"),
         "september": ("2017-09-01", "2017-10-01"),
         "march": ("2017-03-01", "2017-04-01"),
         "august": ("2017-08-01", "2017-09-01")}


def config(name, threads):
    p = dict(objective="regression_l1", metric="l1", learning_rate=.04,
             num_leaves=127, min_data_in_leaf=80, feature_fraction=.9,
             bagging_fraction=.9, bagging_freq=1, lambda_l2=2,
             max_bin=255, cat_smooth=20, verbosity=-1, num_threads=threads,
             seed=20261008, deterministic=True, force_col_wise=True)
    if name == "wide_l1":
        p.update(num_leaves=255, min_data_in_leaf=100)
    elif name in ["fair", "fair_noseason"]:
        p.update(objective="fair", fair_c=.5)
    elif name == "l2":
        p.update(objective="regression")
    elif name == "baseline_long":
        p.update(num_leaves=63, max_bin=127, learning_rate=.05)
    elif name not in ["strong_l1", "strong_physical", "noseason", "catboost", "indoor_residual", "thermal_residual"]:
        raise ValueError(name)
    return p


def summary(raw, prediction, fit):
    seen = raw.household_id.isin(fit.household_id.unique())
    return {"overall": core.score(raw, prediction),
            "known_households": core.score(raw, prediction, seen),
            "new_households": core.score(raw, prediction, ~seen),
            "cold": core.score(raw, prediction, raw.Outdoor_Temperature.lt(50)),
            "heating_positive": core.score(raw, prediction, raw.heating_energy.gt(0))}


def thermal_anchor(X):
    """A finite offset is required even when thermostat covariates are missing."""
    midpoint=(X["Indoor_CoolSetpoint"]+X["Indoor_HeatSetpoint"])/2
    return X["thermal_tau72_gain10_state"].fillna(midpoint).fillna(72).to_numpy()


def run(args):
    output = ROOT / "experiments/results/global" / args.name
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    X = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl")
    if args.name in ["strong_physical", "thermal_residual"]:
        extra = pd.read_pickle(ROOT / "experiments/cache/extra_features_train.pkl")
        X = pd.concat([X, extra.loc[:, ~extra.columns.str.startswith("future_")]], axis=1)
    if args.name == "thermal_residual":
        thermal = pd.read_pickle(ROOT / "experiments/cache/thermal_features_train.pkl")
        X = pd.concat([X, thermal], axis=1)
    if args.name in ["noseason", "fair_noseason", "indoor_residual"]:
        X = X.drop(columns=["year_sin", "year_cos"])
    cats = [c for c in core.CATEGORICAL if c in X]
    parameters = config(args.name, args.threads)
    if args.name == "catboost":
        for c in cats:
            X[c] = X[c].astype(str)
    report = json.loads((output / "metrics.json").read_text()) if (output / "metrics.json").exists() else {}
    for fold in args.folds:
        start, end = FOLDS[fold]
        train_mask = raw.timestamp.lt(pd.Timestamp(start, tz="UTC"))
        valid_mask = raw.timestamp.ge(pd.Timestamp(start, tz="UTC")) & raw.timestamp.lt(pd.Timestamp(end, tz="UTC"))
        fit = raw.loc[train_mask]
        valid = raw.loc[valid_mask].reset_index(drop=True)
        Xvalid = X.loc[valid_mask]
        baseline_path = ROOT / f"artifacts/validation_{fold}.csv.gz"
        if baseline_path.exists():
            base = pd.read_csv(baseline_path)
            assert base.id.tolist() == valid.id.tolist()
            prediction = base[[f"pred_{t}" for t in core.TARGETS]].to_numpy()
        else:
            prediction = core.baseline(fit, valid)
        rounds, times = {}, {}
        for target in args.targets:
            j = core.TARGETS.index(target)
            filename = output / f"{fold}_{target}.npy"
            metadata = output / f"{fold}_{target}.json"
            if filename.exists() and metadata.exists() and not args.force:
                prediction[:,j] = np.load(filename)
                record = json.loads(metadata.read_text())
                rounds[target], times[target] = record["best_iteration"], record["seconds"]
                core.log(f"Reuse {args.name} {fold} {target}")
                continue
            t0 = time.monotonic()
            observed = train_mask & raw[target].notna()
            vobs = valid[target].notna().to_numpy()
            train_y = raw.loc[observed, target].to_numpy()
            valid_y = valid.loc[vobs, target].to_numpy()
            offset_train = np.zeros(len(train_y))
            offset_valid = np.zeros(len(valid))
            if args.name == "indoor_residual" and target == "indoor_temperature":
                def midpoint(df):
                    return ((df.Indoor_CoolSetpoint + df.Indoor_HeatSetpoint) / 2).fillna(72).to_numpy()
                offset_train, offset_valid = midpoint(raw.loc[observed]), midpoint(valid)
            elif args.name == "thermal_residual" and target == "indoor_temperature":
                offset_train = thermal_anchor(X.loc[observed])
                offset_valid = thermal_anchor(Xvalid)
            core.log(f"Fit {args.name} {fold} {target}; {observed.sum():,} rows")
            if args.name == "catboost":
                from catboost import CatBoostRegressor, Pool
                model = CatBoostRegressor(iterations=args.rounds, depth=8, learning_rate=.05,
                                          loss_function="MAE", eval_metric="MAE", random_seed=20261008,
                                          l2_leaf_reg=5, thread_count=args.threads, allow_writing_files=False,
                                          one_hot_max_size=2, early_stopping_rounds=150)
                model.fit(Pool(X.loc[observed], train_y, cat_features=cats),
                          eval_set=Pool(Xvalid.loc[vobs], valid_y, cat_features=cats), verbose=300)
                p = model.predict(Xvalid, thread_count=args.threads)
                best = int(model.get_best_iteration()+1)
                model.save_model(str(output / f"{fold}_{target}.cbm"))
                saved_parameters = model.get_params()
            else:
                dtrain = lgb.Dataset(X.loc[observed], label=train_y-offset_train, categorical_feature=cats)
                dvalid = lgb.Dataset(Xvalid.loc[vobs], label=valid_y-offset_valid[vobs], reference=dtrain)
                model = lgb.train(parameters, dtrain, num_boost_round=args.rounds,
                                  valid_sets=[dvalid], callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(500)])
                p = model.predict(Xvalid, num_threads=args.threads) + offset_valid
                best = int(model.best_iteration)
                model.save_model(str(output / f"{fold}_{target}.txt"))
                saved_parameters = parameters
                del dtrain, dvalid
            if j:
                p = np.maximum(p, 0)
            assert np.isfinite(p).all()
            prediction[:,j] = p
            elapsed = time.monotonic()-t0
            rounds[target], times[target] = best, elapsed
            record = dict(name=args.name, fold=fold, target=target, parameters=saved_parameters,
                          features=list(X.columns), best_iteration=best, seconds=elapsed,
                          max_rounds=args.rounds, mae=float(np.mean(np.abs(valid_y-p[vobs]))))
            core.save_json(metadata, record)
            np.save(filename, p)
            core.log(f"Result {args.name} {fold} {target}: {record['mae']:.6f}; {best} trees, {elapsed:.1f}s")
            del model
            gc.collect()
        report[fold] = dict(summary(valid, prediction, fit), rounds=rounds, seconds=times,
                            target_order=core.TARGETS, parameters=parameters, optimized_targets=args.targets)
        np.save(output / f"{fold}_predictions.npy", prediction)
        np.save(output / f"{fold}_ids.npy", valid.id.to_numpy())
        core.save_json(output / "metrics.json", report)
        core.log(f"{args.name} {fold} weighted MAE={report[fold]['overall']['weighted_mae']:.6f}")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--folds", nargs="+", default=["april", "september"], choices=list(FOLDS))
    p.add_argument("--targets", nargs="+", default=core.TARGETS, choices=core.TARGETS)
    p.add_argument("--rounds", type=int, default=2500)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--force", action="store_true")
    run(p.parse_args())
