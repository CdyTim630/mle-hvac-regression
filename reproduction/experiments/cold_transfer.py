"""Retrospective seasonal backcast stress test; this is NOT forward validation.

Fit exclusively April 1 through September 30 labels and evaluate February.
Round counts are declared before reading evaluation errors; no February stopping.
"""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import gc
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/cold_transfer"
CATS = ["household_id", "schedule_code", "schedule_kind"]


def native(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=native, allow_nan=False))


def metrics(valid, prediction, target, fit):
    y = valid[target].to_numpy()
    observed = np.isfinite(y)
    cold_history = fit.assign(cold=fit.Outdoor_Temperature.lt(50)).groupby("household_id").cold.sum()
    positive_history = fit.assign(positive=fit.heating_energy.gt(0)).groupby("household_id").positive.sum()
    slices = {"overall": np.ones(len(valid), dtype=bool),
              "outdoor_le_30": valid.Outdoor_Temperature.le(30),
              "outdoor_30_to_50": valid.Outdoor_Temperature.gt(30) & valid.Outdoor_Temperature.lt(50),
              "outdoor_ge_50": valid.Outdoor_Temperature.ge(50),
              "heating_positive": valid.heating_energy.gt(0),
              "no_positive_heating_fit": valid.household_id.map(positive_history).eq(0),
              "fewer_100_cold_rows_fit": valid.household_id.map(cold_history).lt(100)}
    result = {}
    for name, mask in slices.items():
        mask = np.asarray(mask) & observed
        result[name] = {"rows": int(mask.sum()),
                        "mae": float(np.mean(np.abs(y[mask] - prediction[mask]))) if mask.any() else None,
                        "truth_mean": float(np.mean(y[mask])) if mask.any() else None,
                        "prediction_mean": float(np.mean(prediction[mask])) if mask.any() else None}
    return result


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    X = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl")
    train_mask = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
    valid_mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    fit = raw.loc[train_mask]
    valid = raw.loc[valid_mask].reset_index(drop=True)
    assert valid.household_id.isin(fit.household_id).all()
    assert not raw.loc[train_mask, "timestamp"].lt(pd.Timestamp("2017-04-01", tz="UTC")).any()
    manifest = {"description": "Retrospective seasonal holdout/backcast stress diagnostic, NOT forward validation",
                "fit_period": ["2017-04-01", "2017-09-30"],
                "evaluation_period": ["2017-02-01", "2017-02-28"],
                "fit_rows": len(fit), "evaluation_rows": len(valid),
                "evaluation_households": int(valid.household_id.nunique()),
                "all_evaluation_households_seen_in_fit": True,
                "selection": "Fixed rounds predeclared: baseline heating 30/fan 700; candidate fair no annual 700 each. No February early stopping or model selection.",
                "candidate_rounds": args.rounds, "threads": args.threads,
                "caution": "Covariates are causal, but fitting labels occur after evaluation. Scores must not be averaged into an honest forward-validation score."}
    save(OUT / "manifest.json", manifest)
    valid[["id", "timestamp", "household_id", "Outdoor_Temperature", "heating_energy", "fan_energy"]].to_csv(OUT / "february_rows.csv.gz", index=False)
    params_base = dict(objective="regression_l1", metric="l1", learning_rate=.05,
                       num_leaves=63, min_data_in_leaf=80, feature_fraction=.9,
                       bagging_fraction=.9, bagging_freq=1, lambda_l2=2.,
                       max_bin=127, cat_smooth=20, verbosity=-1,
                       num_threads=args.threads, seed=20261008, deterministic=True, force_col_wise=True)
    report = {}
    for target in ["heating_energy", "fan_energy"]:
        for variant in ["baseline", "fair_noseason"]:
            key = f"{variant}_{target}"
            metadata = OUT / f"{key}.json"
            if metadata.exists() and not args.force:
                report[key] = json.loads(metadata.read_text())
                print("Reuse", key, flush=True)
                continue
            params = params_base.copy()
            features = list(X.columns)
            rounds = 30 if target == "heating_energy" else 700
            if variant == "fair_noseason":
                params.update(objective="fair", fair_c=.5, learning_rate=.04,
                              num_leaves=127, max_bin=255)
                features = [c for c in features if c not in ["year_sin", "year_cos"]]
                rounds = args.rounds
            observed = train_mask & raw[target].notna()
            begin = time.monotonic()
            print(f"Fit {key}: {observed.sum():,} labels, {rounds} fixed rounds", flush=True)
            train_set = lgb.Dataset(X.loc[observed, features], label=raw.loc[observed, target], categorical_feature=CATS)
            model = lgb.train(params, train_set, num_boost_round=rounds)
            prediction = np.maximum(model.predict(X.loc[valid_mask, features], num_threads=args.threads), 0)
            np.save(OUT / f"{key}_predictions.npy", prediction)
            model.save_model(str(OUT / f"{key}.txt"))
            threshold = 2.0 if target == "heating_energy" else 4.0
            processed = np.where(prediction < threshold, 0, prediction)
            hh_median = valid.household_id.map(fit.groupby("household_id")[target].median()).to_numpy()
            record = {"variant": variant, "target": target, "rounds": rounds,
                      "seconds": time.monotonic() - begin, "parameters": params,
                      "features": features, "raw": metrics(valid, prediction, target, fit),
                      "predeclared_threshold": threshold,
                      "thresholded": metrics(valid, processed, target, fit),
                      "zero_baseline": metrics(valid, np.zeros(len(valid)), target, fit),
                      "household_fit_median": metrics(valid, hh_median, target, fit)}
            save(metadata, record)
            report[key] = record
            save(OUT / "metrics.json", report)
            print(f"Result {key}: MAE {record['raw']['overall']['mae']:.6f}, thresholded {record['thresholded']['overall']['mae']:.6f}, {record['seconds']:.1f}s", flush=True)
            del train_set, model
            gc.collect()
    save(OUT / "metrics.json", report)
    # Explicitly exploratory blend diagnostic, evaluated only after the fixed
    # model comparisons above. It does not select or overwrite any model.
    blends = []
    cold = valid.Outdoor_Temperature.le(30).to_numpy()
    for target in ["heating_energy", "fan_energy"]:
        first = np.load(OUT / f"baseline_{target}_predictions.npy")
        second = np.load(OUT / f"fair_noseason_{target}_predictions.npy")
        truth = valid[target].to_numpy()
        for weight in [0, .1, .25, .5, .75, 1]:
            prediction = (1 - weight) * first + weight * second
            for kind in ["raw", "thresholded"]:
                processed = prediction if kind == "raw" else np.where(prediction < (2 if target == "heating_energy" else 4), 0, prediction)
                error = np.abs(truth - processed)
                blends.append({"target": target, "fair_weight": weight, "postprocessing": kind,
                               "mae": float(np.nanmean(error)), "le30_mae": float(np.nanmean(error[cold]))})
    pd.DataFrame(blends).to_csv(OUT / "exploratory_blends.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--rounds", type=int, default=700)
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
