"""Blocked-week OOF device descriptors, with outer-fit-only validation profiles."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import gc
import json
import sys
import time
import unittest
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_hvac as core
OUT = ROOT / "experiments/results/household_profiles"


def blocks(frame):
    """Hold out whole seven-day blocks, deterministically assigned to five groups."""
    return ((frame.timestamp - pd.Timestamp("2017-01-01", tz="UTC")).dt.days // 7 % 5).to_numpy()


def profile_features(source, rows, shrinkage=100.0):
    """Only source labels are read. Rows contribute household identity only."""
    ids = rows.household_id
    cold = source.Outdoor_Temperature.lt(50)
    hot = source.Outdoor_Temperature.ge(75)
    cool = source.cooling_energy.gt(0)
    heat = source.heating_energy.gt(0)
    idle = source.cooling_energy.eq(0) & source.heating_energy.eq(0)
    finite_fan = source.fan_energy.notna()
    specs = {
        "idle_fan_mean": (source.fan_energy.where(idle), "mean"),
        "idle_fan_on_fraction": (source.fan_energy.gt(0).astype(float).where(idle & finite_fan), "mean"),
        "cool_positive_mean": (source.cooling_energy.where(cool), "mean"),
        "cool_capacity_q90": (source.cooling_energy.where(cool), "q90"),
        "heat_positive_mean": (source.heating_energy.where(heat), "mean"),
        "heat_capacity_q90": (source.heating_energy.where(heat), "q90"),
        "fan_per_cooling": ((source.fan_energy / source.cooling_energy.where(cool)).clip(0, 20), "median"),
        "fan_per_heating": ((source.fan_energy / source.heating_energy.where(heat)).clip(0, 20), "median"),
        "cold_heating_on_fraction": (heat.astype(float).where(cold & source.heating_energy.notna()), "mean"),
        "hot_cooling_on_fraction": (cool.astype(float).where(hot & source.cooling_energy.notna()), "mean"),
        "cold_indoor_heat_offset": ((source.indoor_temperature - source.Indoor_HeatSetpoint).where(cold), "median"),
        "hot_indoor_cool_offset": ((source.indoor_temperature - source.Indoor_CoolSetpoint).where(hot), "median"),
    }
    result = {}
    for name, (values, aggregate) in specs.items():
        grouped = values.groupby(source.household_id)
        count = grouped.count()
        if aggregate == "q90":
            estimate, prior = grouped.quantile(.9), values.quantile(.9)
        elif aggregate == "median":
            estimate, prior = grouped.median(), values.median()
        else:
            estimate, prior = grouped.mean(), values.mean()
        prior = 0.0 if pd.isna(prior) else float(prior)
        weight = count / (count + shrinkage)
        shrunk = (weight * estimate.fillna(prior) + (1 - weight) * prior)
        result["profile_" + name] = ids.map(shrunk).fillna(prior).to_numpy()
        result["profile_" + name + "_log_count"] = np.log1p(ids.map(count).fillna(0).to_numpy())
    for name, mask in [("cold_exposure", cold), ("hot_exposure", hot), ("observed", source.Outdoor_Temperature.notna())]:
        counts = mask.groupby(source.household_id).sum()
        result["profile_" + name + "_log_count"] = np.log1p(ids.map(counts).fillna(0).to_numpy())
    minimum = source.groupby("household_id").Outdoor_Temperature.min()
    fallback = source.Outdoor_Temperature.min()
    result["profile_min_outdoor"] = ids.map(minimum).fillna(50.0 if pd.isna(fallback) else fallback).to_numpy()
    return pd.DataFrame(result, index=rows.index).astype("float32")


def oof_profile_features(fit, shrinkage=100.0):
    assignment = blocks(fit)
    pieces = []
    for block in np.unique(assignment):
        held = assignment == block
        pieces.append(profile_features(fit.loc[~held], fit.loc[held], shrinkage))
    return pd.concat(pieces).reindex(fit.index)


class ProfileLeakageTests(unittest.TestCase):
    @staticmethod
    def fixture():
        rows = []
        for week in range(10):
            for hh in [1, 2]:
                for mode in range(3):
                    rows.append(dict(timestamp=pd.Timestamp("2017-01-02", tz="UTC") + pd.Timedelta(days=7*week, hours=mode),
                                     household_id=hh, Outdoor_Temperature=[35., 80., 65.][mode],
                                     Indoor_HeatSetpoint=65., Indoor_CoolSetpoint=75.,
                                     indoor_temperature=70. + hh, cooling_energy=10. if mode == 1 else 0.,
                                     heating_energy=5. if mode == 0 else 0., fan_energy=float(3*hh+mode)))
        return pd.DataFrame(rows)

    def test_held_block_labels_cannot_change_own_profiles(self):
        source = self.fixture()
        held = blocks(source) == 2
        original = oof_profile_features(source)
        changed = source.copy()
        changed.loc[held, core.TARGETS] = [100., 20., 20., 30.]
        alternate = oof_profile_features(changed)
        pd.testing.assert_frame_equal(original.loc[held], alternate.loc[held])
        self.assertFalse(original.loc[~held].equals(alternate.loc[~held]))

    def test_outer_validation_labels_are_never_read(self):
        source = self.fixture()
        rows = source.iloc[:4].copy()
        original = profile_features(source, rows)
        rows[core.TARGETS] = np.nan
        pd.testing.assert_frame_equal(original, profile_features(source, rows))

    def test_unknown_household_has_finite_shrunk_prior_and_zero_counts(self):
        result = profile_features(self.fixture(), pd.DataFrame({"household_id": [999]}))
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue(result.filter(like="log_count").eq(0).all().all())


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    X = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl")
    params = dict(objective="regression_l1", metric="l1", learning_rate=.05,
                  num_leaves=63, min_data_in_leaf=80, feature_fraction=.9,
                  bagging_fraction=.9, bagging_freq=1, lambda_l2=2., max_bin=127,
                  cat_smooth=20, verbosity=-1, num_threads=args.threads,
                  seed=20261008, deterministic=True, force_col_wise=True)
    config = {"parameters": params, "rounds_max": args.rounds, "early_stopping_rounds": 100,
              "shrinkage_observations": args.shrinkage,
              "training_encoding": "OOF: timestamp week index modulo 5; excludes ALL source labels in a row's held-out group of whole weeks",
              "validation_encoding": "Only outer-training labels; no validation label or self label",
              "note": "Device profiles are fitted offline, so OOF source weeks can lie later than an encoded fitting row. This is not an online lag feature."}
    core.save_json(OUT / "configuration.json", config)
    report = {}
    for fold, start, end in core.FOLDS:
        if fold not in args.folds:
            continue
        fitting = raw.timestamp.lt(pd.Timestamp(start, tz="UTC"))
        validation = raw.timestamp.ge(pd.Timestamp(start, tz="UTC")) & raw.timestamp.lt(pd.Timestamp(end, tz="UTC"))
        fit, valid = raw.loc[fitting], raw.loc[validation]
        fpath, vpath = OUT / f"{fold}_oof_profiles.pkl", OUT / f"{fold}_validation_profiles.pkl"
        if fpath.exists() and vpath.exists() and not args.force:
            fit_p, valid_p = pd.read_pickle(fpath), pd.read_pickle(vpath)
        else:
            core.log(f"Build {fold} blocked-week OOF profiles from {len(fit):,} rows")
            fit_p = oof_profile_features(fit, args.shrinkage)
            valid_p = profile_features(fit, valid, args.shrinkage)
            fit_p.to_pickle(fpath); valid_p.to_pickle(vpath)
        assert fit_p.index.equals(fit.index) and valid_p.index.equals(valid.index)
        np.save(OUT / f"{fold}_ids.npy", valid.id.to_numpy())
        for target in args.targets:
            for variant in ["control", "profiles"]:
                key = f"{fold}_{target}_{variant}"
                metadata = OUT / f"{key}.json"
                if metadata.exists() and not args.force:
                    report[key] = json.loads(metadata.read_text())
                    continue
                xfit, xvalid = X.loc[fitting], X.loc[validation]
                if variant == "profiles":
                    xfit = pd.concat([xfit, fit_p], axis=1)
                    xvalid = pd.concat([xvalid, valid_p], axis=1)
                observed, observed_valid = fit[target].notna(), valid[target].notna()
                train_set = lgb.Dataset(xfit.loc[observed], label=fit.loc[observed, target], categorical_feature=core.CATEGORICAL)
                valid_set = lgb.Dataset(xvalid.loc[observed_valid], label=valid.loc[observed_valid, target], reference=train_set)
                begin = time.monotonic()
                core.log(f"Fit {key}: {observed.sum():,} labels, {xfit.shape[1]} features")
                model = lgb.train(params, train_set, num_boost_round=args.rounds,
                                  valid_sets=[valid_set], callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
                prediction = np.maximum(model.predict(xvalid, num_threads=args.threads), 0)
                np.save(OUT / f"{key}.npy", prediction)
                model.save_model(str(OUT / f"{key}.txt"))
                threshold = 2 if target == "heating_energy" else 4
                processed = np.where(prediction < threshold, 0, prediction)
                truth = valid[target].to_numpy()
                record = {"fold": fold, "target": target, "variant": variant,
                          "best_iteration": int(model.best_iteration), "seconds": time.monotonic() - begin,
                          "mae": float(np.nanmean(np.abs(truth-prediction))),
                          "thresholded_mae": float(np.nanmean(np.abs(truth-processed))),
                          "threshold": threshold, "features": list(xfit.columns)}
                for name, mask in {"cold_lt50": valid.Outdoor_Temperature.lt(50),
                                   "known_households": valid.household_id.isin(fit.household_id),
                                   "new_households": ~valid.household_id.isin(fit.household_id)}.items():
                    record[name + "_mae"] = float(np.nanmean(np.abs(truth[mask]-prediction[mask]))) if mask.any() else None
                core.save_json(metadata, record)
                report[key] = record
                core.save_json(OUT / "metrics.json", report)
                core.log(f"Result {key}: MAE {record['mae']:.6f}; threshold {record['thresholded_mae']:.6f}; {record['best_iteration']} rounds, {record['seconds']:.1f}s")
                pd.DataFrame({"feature": xfit.columns, "gain": model.feature_importance("gain")}).sort_values("gain", ascending=False).to_csv(OUT / f"{key}_importance.csv", index=False)
                del train_set, valid_set, model, xfit, xvalid
                gc.collect()
        del fit_p, valid_p
        gc.collect()
    core.save_json(OUT / "metrics.json", report)
    columns = ["fold", "target", "variant", "mae", "thresholded_mae", "cold_lt50_mae",
               "known_households_mae", "new_households_mae", "best_iteration", "seconds"]
    pd.DataFrame([{c: row[c] for c in columns} for row in report.values()]).to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--shrinkage", type=float, default=100.)
    parser.add_argument("--folds", nargs="+", default=["april", "september"])
    parser.add_argument("--targets", nargs="+", default=["fan_energy", "heating_energy"], choices=["fan_energy", "heating_energy"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=[sys.argv[0]], exit=True)
    else:
        run(args)
