"""Reproducible, target-leakage-free HVAC forecasting with LightGBM.

Run with .venv/bin/python train_hvac.py --mode all
All history features use only present/past supplied covariates, never targets.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
WEIGHTS = np.array([0.4, 0.2, 0.2, 0.2])
NUMERIC = ["Indoor_CoolSetpoint", "Indoor_HeatSetpoint", "Outdoor_Temperature", "Outdoor_Humidity"]
CATEGORICAL = ["household_id", "schedule_code", "schedule_kind"]
FOLDS = [("april", "2017-04-01", "2017-05-01"), ("september", "2017-09-01", "2017-10-01")]


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_data(data_dir):
    dtype = {c: "float32" for c in NUMERIC + TARGETS}
    dtype.update(id="int64", household_id="int16")
    train = pd.read_csv(data_dir / "train.csv", dtype=dtype)
    test = pd.read_csv(data_dir / "test.csv", dtype={c: v for c, v in dtype.items() if c not in TARGETS})
    for name, df in [("train", train), ("test", test)]:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if not df.id.is_unique or df.duplicated(["household_id", "timestamp"]).any():
            raise ValueError(f"Duplicate id or household/timestamp in {name}")
        if not np.isfinite(df[NUMERIC].to_numpy()[df[NUMERIC].notna().to_numpy()]).all():
            raise ValueError(f"Infinite covariates in {name}")
    if train.id.isin(test.id).any() or train.timestamp.max() >= test.timestamp.min():
        raise ValueError("Train/test IDs overlap or temporal ordering is invalid")
    for target in TARGETS:
        values = train[target].dropna().to_numpy()
        if not np.isfinite(values).all() or (target != TARGETS[0] and (values < 0).any()):
            raise ValueError(f"Invalid training target: {target}")
    return train, test


def data_audit(train, test):
    result = {}
    for name, df in [("train", train), ("test", test)]:
        result[name] = {
            "rows": len(df), "households": int(df.household_id.nunique()),
            "start": str(df.timestamp.min()), "end": str(df.timestamp.max()),
            "missing": {c: int(v) for c, v in df.isna().sum().items()},
            "rows_by_month": {str(k): int(v) for k, v in df.groupby(df.timestamp.dt.strftime("%Y-%m")).size().items()},
            "outdoor_temperature_mean": float(df.Outdoor_Temperature.mean()),
            "outdoor_temperature_min": float(df.Outdoor_Temperature.min()),
            "outdoor_below_50_fraction": float(df.Outdoor_Temperature.lt(50).mean()),
        }
    result["training_household_rows"] = {str(k): int(v) for k, v in train.groupby("household_id").size().items()}
    result["target_summary"] = {t: {"mean": float(train[t].mean()), "median": float(train[t].median()),
                                   "zero_fraction_among_observed": float(train[t].dropna().eq(0).mean()),
                                   "min": float(train[t].min()), "max": float(train[t].max())} for t in TARGETS}
    return result


def make_features(train, test):
    """Deterministic categories and causal covariates; preserve input row order.

    Each household is reindexed to a 30-minute grid, so gaps cannot turn shift(1)
    into an arbitrary-duration lag. Missing historical values remain missing.
    Rolling features include the current covariate, which is supplied in test.
    """
    raw = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    ts = raw.timestamp
    features = {c: raw[c].astype("float32") for c in NUMERIC}
    features["household_id"] = raw.household_id.astype("int32")
    schedule = raw.Schedule.fillna("")
    schedule_code = schedule.map({"Home": 0, "Sleep": 1, "Away": 2})
    custom = pd.to_numeric(schedule.str.extract(r"^custom_(\d+)$", expand=False), errors="coerce")
    # Deterministic mapping also handles previously unseen custom schedules.
    features["schedule_code"] = schedule_code.fillna(custom + 3).fillna(-1).astype("int32")
    features["schedule_kind"] = schedule.map({"Home": 0, "Sleep": 1, "Away": 2, "": 4}).fillna(3).astype("int32")
    hour = ts.dt.hour + ts.dt.minute / 60
    doy = ts.dt.dayofyear
    features.update(hour=hour, day_of_week=ts.dt.dayofweek, weekend=(ts.dt.dayofweek >= 5).astype(int),
                    hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
                    year_sin=np.sin(2 * np.pi * doy / 365), year_cos=np.cos(2 * np.pi * doy / 365))
    cool, heat, outdoor, humidity = [raw[c] for c in NUMERIC]
    features.update(setpoint_gap=cool - heat, setpoint_midpoint=(cool + heat) / 2,
                    inverted_setpoints=(heat > cool).astype(int), outdoor_minus_cool=outdoor-cool,
                    heat_minus_outdoor=heat-outdoor, cooling_degree=(outdoor-cool).clip(lower=0),
                    heating_degree=(heat-outdoor).clip(lower=0))
    # Simple physical interaction; humidity is retained separately as well.
    features["temperature_humidity"] = outdoor * humidity / 100
    X = pd.DataFrame(features).astype({c: "float32" for c in features if c not in CATEGORICAL})
    history_parts = []
    for _, group in raw.groupby("household_id", sort=False):
        group = group.sort_values("timestamp")
        grid = group.set_index("timestamp")[NUMERIC].asfreq("30min")
        hist = {}
        for col in NUMERIC:
            for lag in [1, 6, 48]:
                hist[f"{col}_lag_{lag}"] = grid[col].shift(lag)
            hist[f"{col}_change_1"] = grid[col] - grid[col].shift(1)
            for window in [12, 48]:
                hist[f"{col}_mean_{window}"] = grid[col].rolling(window, min_periods=1).mean()
        for col in ["Outdoor_Temperature", "Outdoor_Humidity"]:
            hist[f"{col}_mean_336"] = grid[col].rolling(336, min_periods=1).mean()
        for window in [12, 48]:
            hist[f"outdoor_min_{window}"] = grid.Outdoor_Temperature.rolling(window, min_periods=1).min()
            hist[f"outdoor_max_{window}"] = grid.Outdoor_Temperature.rolling(window, min_periods=1).max()
        h = pd.DataFrame(hist).loc[group.timestamp].set_axis(group.index).astype("float32")
        history_parts.append(h)
    history = pd.concat(history_parts).sort_index()
    X = pd.concat([X, history], axis=1)
    for window in [12, 48, 336]:
        X[f"outdoor_mean_{window}_minus_cool"] = X[f"Outdoor_Temperature_mean_{window}"] - cool
        X[f"heat_minus_outdoor_mean_{window}"] = heat - X[f"Outdoor_Temperature_mean_{window}"]
    if np.isinf(X.to_numpy()).any():
        raise ValueError("Infinite feature values")
    return X.iloc[:len(train)].reset_index(drop=True), X.iloc[len(train):].reset_index(drop=True)


def score(y, prediction, mask=None):
    mask = np.ones(len(y), dtype=bool) if mask is None else np.asarray(mask)
    per_target, counts = {}, {}
    for j, target in enumerate(TARGETS):
        valid = mask & np.isfinite(y[target].to_numpy())
        counts[target] = int(valid.sum())
        per_target[target] = float(np.mean(np.abs(y[target].to_numpy()[valid] - prediction[valid, j]))) if valid.any() else None
    weighted = float(sum(WEIGHTS[j] * per_target[t] for j, t in enumerate(TARGETS))) if all(v is not None for v in per_target.values()) else None
    return {"weighted_mae": weighted, "mae": per_target, "observed_rows": counts}


def baseline(train, valid):
    medians = train.groupby("household_id")[TARGETS].median()
    global_medians = train[TARGETS].median()
    return medians.reindex(valid.household_id).fillna(global_medians).to_numpy()


def parameters(args):
    return dict(objective="regression_l1", metric="l1", learning_rate=args.learning_rate,
                num_leaves=63, min_data_in_leaf=80, feature_fraction=0.9,
                bagging_fraction=0.9, bagging_freq=1, lambda_l2=2.0,
                max_bin=127, cat_smooth=20, verbosity=-1,
                num_threads=args.threads, seed=args.seed, deterministic=True, force_col_wise=True)


def validate(args, train, X, output):
    reports = {}
    for name, start, end in FOLDS:
        fit_mask = (train.timestamp < pd.Timestamp(start, tz="UTC")).to_numpy()
        val_mask = ((train.timestamp >= pd.Timestamp(start, tz="UTC")) & (train.timestamp < pd.Timestamp(end, tz="UTC"))).to_numpy()
        fit, valid = train.loc[fit_mask], train.loc[val_mask].reset_index(drop=True)
        if not fit_mask.any() or not val_mask.any():
            raise ValueError(f"Empty fold {name}")
        seen = valid.household_id.isin(fit.household_id.unique()).to_numpy()
        log(f"Validate {name}: {len(fit):,} train / {len(valid):,} valid; {valid.loc[~seen, 'household_id'].nunique()} new households")
        prediction = np.zeros((len(valid), len(TARGETS)))
        rounds = {}
        for j, target in enumerate(TARGETS):
            labelled = fit_mask & train[target].notna().to_numpy()
            observed_valid = valid[target].notna().to_numpy()
            dtrain = lgb.Dataset(X.loc[labelled], label=train.loc[labelled, target], categorical_feature=CATEGORICAL)
            dvalid = lgb.Dataset(X.loc[val_mask].loc[observed_valid], label=valid.loc[observed_valid, target], reference=dtrain)
            model = lgb.train(parameters(args), dtrain, num_boost_round=args.rounds,
                              valid_sets=[dvalid], valid_names=[name],
                              callbacks=[lgb.early_stopping(args.patience, verbose=False), lgb.log_evaluation(200)])
            prediction[:, j] = model.predict(X.loc[val_mask], num_threads=args.threads)
            if j:
                prediction[:, j] = np.maximum(prediction[:, j], 0)
            rounds[target] = int(model.best_iteration)
            log(f"{name} {target}: MAE={score(valid, prediction)['mae'][target]:.6f}; best_round={model.best_iteration}")
            fold_dir = output / "validation_models" / name
            fold_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(fold_dir / f"{target}.txt"))
            del dtrain, dvalid, model
            gc.collect()
        report = {"train_rows": len(fit), "valid_rows": len(valid), "train_before": start, "valid_before": end,
                  "new_households": sorted(int(v) for v in valid.loc[~seen, "household_id"].unique()),
                  "best_rounds": rounds, "overall": score(valid, prediction),
                  "baseline_household_median": score(valid, baseline(fit, valid)),
                  "seen_households": score(valid, prediction, seen),
                  "new_households_score": score(valid, prediction, ~seen),
                  "outdoor_below_50": score(valid, prediction, valid.Outdoor_Temperature.lt(50)),
                  "outdoor_50_to_70": score(valid, prediction, valid.Outdoor_Temperature.ge(50) & valid.Outdoor_Temperature.lt(70)),
                  "outdoor_at_least_70": score(valid, prediction, valid.Outdoor_Temperature.ge(70)),
                  "positive_heating_rows": score(valid, prediction, valid.heating_energy.gt(0))}
        per_household = []
        for hh in valid.household_id.unique():
            hs = score(valid, prediction, valid.household_id.eq(hh))
            if hs["weighted_mae"] is not None:
                per_household.append(hs["weighted_mae"])
        report["equal_household_weighted_mae"] = float(np.mean(per_household))
        val_output = valid[["id", "timestamp", "household_id"] + TARGETS].copy()
        for j, target in enumerate(TARGETS):
            val_output[f"pred_{target}"] = prediction[:, j]
        val_output.to_csv(output / f"validation_{name}.csv.gz", index=False)
        reports[name] = report
        save_json(output / "validation_metrics.json", reports)
        log(f"{name}: weighted MAE={report['overall']['weighted_mae']:.6f}, baseline={report['baseline_household_median']['weighted_mae']:.6f}")
    return reports


def train_final(args, train, X, output, reports):
    # Heating uses the colder April fold to avoid zero-heavy September choosing
    # too few trees. Other targets use the larger, more recent September fold.
    selected_folds = {t: ("april" if t == "heating_energy" else "september") for t in TARGETS}
    rounds = {t: int(reports[selected_folds[t]]["best_rounds"][t]) for t in TARGETS}
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    importances = []
    for target in TARGETS:
        observed = train[target].notna()
        log(f"Train full {target}: {observed.sum():,} rows, {rounds[target]} rounds")
        dtrain = lgb.Dataset(X.loc[observed], label=train.loc[observed, target], categorical_feature=CATEGORICAL)
        model = lgb.train(parameters(args), dtrain, num_boost_round=rounds[target])
        model.save_model(str(model_dir / f"{target}.txt"))
        importances.append(pd.DataFrame({"target": target, "feature": X.columns, "gain": model.feature_importance("gain")}))
        del model, dtrain
        gc.collect()
    pd.concat(importances).to_csv(output / "feature_importance.csv", index=False)
    manifest = {"features": list(X.columns), "categorical_features": CATEGORICAL, "targets": TARGETS,
                "target_weights": dict(zip(TARGETS, WEIGHTS.tolist())), "rounds": rounds,
                "round_selection_folds": selected_folds, "parameters": parameters(args),
                "training_rows": len(train), "python": platform.python_version(),
                "packages": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(output / "model_manifest.json", manifest)


def predict(args, test, X, output):
    manifest = json.loads((output / "model_manifest.json").read_text())
    if list(X.columns) != manifest["features"]:
        raise ValueError("Saved model feature schema does not match current features")
    prediction = np.empty((len(test), len(TARGETS)))
    for j, target in enumerate(TARGETS):
        log(f"Predict {target}")
        model = lgb.Booster(model_file=str(output / "models" / f"{target}.txt"))
        prediction[:, j] = model.predict(X, num_threads=args.threads)
    prediction[:, 1:] = prediction[:, 1:].clip(min=0)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite predictions")
    predicted = pd.DataFrame(prediction, columns=TARGETS, index=pd.Index(test.id, name="id"))
    sample = pd.read_csv(args.data_dir / "sample_submission.csv")
    if list(sample.columns) != ["id"] + TARGETS or not sample.id.is_unique:
        raise ValueError("Invalid sample submission schema")
    if len(sample) != len(test) or set(sample.id) != set(test.id):
        raise ValueError("Sample and test IDs differ")
    submission = predicted.reindex(sample.id).reset_index()
    destination = args.submission
    destination.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(destination, index=False, float_format="%.8f")
    # Read the actual deliverable back, not just the in-memory dataframe.
    saved = pd.read_csv(destination)
    assert list(saved.columns) == list(sample.columns)
    assert saved.id.equals(sample.id)
    assert np.isfinite(saved[TARGETS].to_numpy()).all()
    assert (saved[TARGETS[1:]].to_numpy() >= 0).all()
    save_json(output / "submission_checks.json", {
        "path": str(destination.resolve()), "rows": len(saved), "columns": list(saved.columns),
        "id_order_matches_sample": True, "all_finite": True, "hvac_nonnegative": True,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "prediction_summary": saved[TARGETS].describe().to_dict(),
    })
    log(f"Saved and verified {destination} ({len(saved):,} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["all", "validate", "train", "predict"], default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "ntu-115-1-ml-learning-tech-reg-game")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--submission", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--rounds", type=int, default=700)
    parser.add_argument("--patience", type=int, default=70)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    if min(args.rounds, args.patience, args.threads) < 1 or args.learning_rate <= 0:
        parser.error("rounds, patience, threads and learning-rate must be positive")
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log("Read data")
    train, test = read_data(args.data_dir)
    save_json(args.output_dir / "data_audit.json", data_audit(train, test))
    log("Build causal covariate features")
    X_train, X_test = make_features(train, test)
    log(f"Features: {X_train.shape}; test: {X_test.shape}")
    if args.mode in ["all", "validate"]:
        reports = validate(args, train, X_train, args.output_dir)
    if args.mode in ["all", "train"]:
        if args.mode == "train":
            reports = json.loads((args.output_dir / "validation_metrics.json").read_text())
        train_final(args, train, X_train, args.output_dir, reports)
    if args.mode in ["all", "train", "predict"]:
        predict(args, test, X_test, args.output_dir)
    log(f"Completed in {(time.monotonic() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
