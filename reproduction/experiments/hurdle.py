"""Zero-mass mixture median for nonnegative HVAC targets.

If p = P(Y > 0 | X) <= 0.5 the mixture median is zero. Otherwise it
is positive-distribution quantile 1 - 0.5 / p. Predict that conditional
quantile by interpolation between positive-only quantile regressors.
No label is used as an input feature, and all training precedes each cutoff.
"""
from __future__ import annotations

import argparse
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


def mixture_median(probability, quantiles, levels):
    """Rows contain conditional positive quantiles in ascending level order."""
    # Quantile regressors are fitted independently and can cross; sorting gives
    # a monotone interpolation curve without any use of validation labels.
    quantiles = np.sort(np.maximum(quantiles, 0), axis=1)
    alpha = np.maximum(1 - .5 / np.maximum(probability, 1e-12), 0)
    levels = np.array([0, *levels], dtype=float)
    q = np.column_stack([np.zeros(len(probability)), quantiles])
    right = np.searchsorted(levels, alpha, side="right").clip(1, len(levels) - 1)
    left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left])
    rows = np.arange(len(alpha))
    return q[rows, left] * (1 - fraction) + q[rows, right] * fraction


def params(args, objective):
    return dict(objective=objective, learning_rate=.05, num_leaves=63,
                min_data_in_leaf=80, feature_fraction=.9,
                bagging_fraction=.9, bagging_freq=1, lambda_l2=2,
                max_bin=127, cat_smooth=20, verbosity=-1,
                num_threads=args.threads, seed=20261008,
                deterministic=True, force_col_wise=True)


def ensure_cache(feature_set):
    """Allow standalone reruns after generated caches have been removed."""
    cache = ROOT / "experiments/cache"
    required = ["train.pkl", "test.pkl", "train_features.pkl", "test_features.pkl"]
    if feature_set in ["physical", "thermal"]:
        required += ["extra_features_train.pkl", "extra_features_test.pkl"]
    if feature_set == "thermal":
        required += ["thermal_features_train.pkl", "thermal_features_test.pkl"]
    if all((cache / name).exists() for name in required):
        return
    cache.mkdir(parents=True, exist_ok=True)
    train, test = core.read_data(ROOT / "ntu-115-1-ml-learning-tech-reg-game")
    train.to_pickle(cache / "train.pkl")
    test.to_pickle(cache / "test.pkl")
    if not all((cache / f"{split}_features.pkl").exists() for split in ["train", "test"]):
        a, b = core.make_features(train, test)
        a.to_pickle(cache / "train_features.pkl")
        b.to_pickle(cache / "test_features.pkl")
        del a, b
    if feature_set in ["physical", "thermal"] and not all((cache / f"extra_features_{split}.pkl").exists() for split in ["train", "test"]):
        from experiments.feature_search import extra_features
        a, b = extra_features(train, test)
        a.to_pickle(cache / "extra_features_train.pkl")
        b.to_pickle(cache / "extra_features_test.pkl")
        del a, b
    if feature_set == "thermal" and not all((cache / f"thermal_features_{split}.pkl").exists() for split in ["train", "test"]):
        from experiments.feature_search import thermal_features
        a, b = thermal_features(train, test)
        a.to_pickle(cache / "thermal_features_train.pkl")
        b.to_pickle(cache / "thermal_features_test.pkl")


def load_features(split, feature_set, noannual=False, drop_year_sin=False):
    cache = ROOT / "experiments/cache"
    x = pd.read_pickle(cache / f"{split}_features.pkl")
    if feature_set in ["physical", "thermal"]:
        extra = pd.read_pickle(cache / f"extra_features_{split}.pkl")
        extra = extra.loc[:, ~extra.columns.str.startswith("future_")]
        assert extra.index.equals(x.index)
        x = pd.concat([x, extra], axis=1)
    if feature_set == "thermal":
        thermal = pd.read_pickle(cache / f"thermal_features_{split}.pkl")
        assert thermal.index.equals(x.index)
        x = pd.concat([x, thermal], axis=1)
    assert x.columns.is_unique and not x.columns.str.startswith("future_").any()
    if noannual:
        x = x.drop(columns=["year_sin", "year_cos"])
    elif drop_year_sin:
        x = x.drop(columns=["year_sin"])
    return x


def calendar_diagnostic(args, train, x, out):
    """Frozen-model sensitivity only: this is not a December MAE estimate."""
    if args.noannual or args.drop_year_sin:
        raise ValueError("Annual-free models have no annual coordinates to perturb")
    ids = np.load(out / "cold_transfer_id.npy")
    positions = train.reset_index().set_index("id").loc[ids, "index"].to_numpy()
    original = x.loc[positions].copy()
    december = original.copy()
    dates = train.loc[positions, "timestamp"]
    fake_doy = 334 + dates.dt.day.to_numpy()
    december["year_sin"] = np.sin(2 * np.pi * fake_doy / 365)
    december["year_cos"] = np.cos(2 * np.pi * fake_doy / 365)
    sin_only = original.copy()
    sin_only["year_sin"] = december["year_sin"]
    cos_only = original.copy()
    cos_only["year_cos"] = december["year_cos"]
    reports = {"interpretation": "Counterfactual encoding sensitivity on the SAME February covariates; not observed December performance or December MAE", "rows": len(ids)}
    for target in args.targets:
        results = {}
        arrays = {}
        for label, frame in [("original_February_encoding", original), ("December_sin_only", sin_only), ("December_cos_only", cos_only), ("December_encoding", december)]:
            classifier = lgb.Booster(model_file=str(out / "models/cold_transfer" / f"{target}_classifier.txt"))
            probability = classifier.predict(frame, num_threads=args.threads)
            q = np.column_stack([lgb.Booster(model_file=str(out / "models/cold_transfer" / f"{target}_q{alpha}.txt")).predict(frame, num_threads=args.threads) for alpha in [.1, .3, .5]])
            pred = mixture_median(probability, q, [.1, .3, .5])
            arrays[label] = pred
            results[label] = dict(mean_probability=float(probability.mean()),
                                   mean_energy=float(pred.mean()), positive_fraction=float((pred > 0).mean()))
        results["mean_absolute_prediction_change"] = float(np.abs(arrays["original_February_encoding"] - arrays["December_encoding"]).mean())
        reports[target] = results
    core.save_json(out / "calendar_sensitivity.json", reports)
    print(json.dumps(reports, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", default=["heating_energy", "fan_energy"])
    parser.add_argument("--folds", nargs="+", default=["april"])
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=70)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--tag", default="base")
    parser.add_argument("--feature-set", choices=["base", "physical", "thermal"], default="base")
    parser.add_argument("--noannual", action="store_true")
    parser.add_argument("--drop-year-sin", action="store_true")
    parser.add_argument("--calendar-diagnostic", action="store_true")
    parser.add_argument("--rounds-source", type=Path)
    args = parser.parse_args()
    if args.noannual and args.drop_year_sin:
        parser.error("Use either --noannual or --drop-year-sin")
    if args.rounds_source is None:
        source_tag = args.feature_set + ("_noannual" if args.noannual else "_cosonly" if args.drop_year_sin else "")
        args.rounds_source = ROOT / f"experiments/results/hurdle/{source_tag}/metrics.json"
    out = ROOT / "experiments/results/hurdle" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    if (out / "configuration.json").exists():
        prior_config = json.loads((out / "configuration.json").read_text())
        if prior_config.get("feature_set", "base") != args.feature_set:
            raise ValueError("Use a separate --tag for a different feature set")
        if prior_config.get("noannual", False) != args.noannual:
            raise ValueError("Use a separate --tag for annual-feature ablation")
        if prior_config.get("drop_year_sin", False) != args.drop_year_sin:
            raise ValueError("Use a separate --tag for annual-sine ablation")
    ensure_cache(args.feature_set)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    X = load_features("train", args.feature_set, args.noannual, args.drop_year_sin)
    if args.calendar_diagnostic:
        calendar_diagnostic(args, train, X, out)
        return
    reports = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").exists() else {}
    levels = [.1, .3, .5]
    extra_folds = [("cold_transfer", "2017-02-01", "2017-03-01"), ("test", "2017-10-01", "2018-01-01")]
    for name, start, end in [*core.FOLDS, *extra_folds]:
        if name not in args.folds:
            continue
        frozen = None
        if name == "test":
            mask = pd.Series(True, index=train.index)
            source = json.loads(args.rounds_source.read_text())
            frozen = {t: source["april" if t == "heating_energy" else "september"]["rounds"][t]
                      for t in args.targets}
        elif name == "cold_transfer":
            mask = train.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC"))
            frozen = json.loads(args.rounds_source.read_text())["april"]["rounds"]
        else:
            mask = train.timestamp.lt(pd.Timestamp(start, tz="UTC"))
        vm = train.timestamp.ge(pd.Timestamp(start, tz="UTC")) & train.timestamp.lt(pd.Timestamp(end, tz="UTC"))
        if name == "cold_transfer":
            vm &= train.household_id.isin(train.loc[mask, "household_id"].unique())
        if name == "test":
            valid = pd.read_pickle(ROOT / "experiments/cache/test.pkl").reset_index(drop=True)
            XV = load_features("test", args.feature_set, args.noannual, args.drop_year_sin)
            baseline_file = pd.read_csv(ROOT / "submission.csv").set_index("id")
            prediction = baseline_file.loc[valid.id, core.TARGETS].to_numpy()
        else:
            valid = train.loc[vm].reset_index(drop=True)
            XV = X.loc[vm]
        if name in ["april", "september"]:
            baseline_file = pd.read_csv(ROOT / f"artifacts/validation_{name}.csv.gz")
            assert np.array_equal(valid.id.to_numpy(), baseline_file.id.to_numpy())
            prediction = baseline_file[[f"pred_{t}" for t in core.TARGETS]].to_numpy()
        elif name == "cold_transfer":
            # Only requested targets are evaluated in this retrospective test.
            # Keep unused targets at training-only household-median baselines.
            prediction = core.baseline(train.loc[mask], valid)
        baseline = prediction.copy()
        existing_prediction = out / f"{name}_prediction.npy"
        if existing_prediction.exists():
            previous_ids = out / f"{name}_id.npy"
            if previous_ids.exists():
                assert np.array_equal(np.load(previous_ids), valid.id.to_numpy())
            prediction = np.load(existing_prediction).astype(float)
            assert prediction.shape == baseline.shape
        previous = reports.get(name, {})
        rounds = dict(previous.get("rounds", {}))
        details = dict(previous.get("details", {}))
        models = out / "models" / name
        models.mkdir(parents=True, exist_ok=True)
        for target in args.targets:
            t0 = time.monotonic()
            assert target in core.TARGETS[1:]
            observed = mask & train[target].notna()
            vo = valid[target].notna().to_numpy() if name != "test" else None
            train_pos = train.loc[observed, target].gt(0).astype(int)
            valid_pos = valid.loc[vo, target].gt(0).astype(int) if name != "test" else None
            print(name, target, "classifier", int(train_pos.sum()), "positive train", flush=True)
            ds = lgb.Dataset(X.loc[observed], label=train_pos, categorical_feature=core.CATEGORICAL)
            if frozen is None:
                vs = lgb.Dataset(XV.iloc[vo], label=valid_pos, reference=ds)
                classifier = lgb.train(params(args, "binary"), ds, num_boost_round=args.rounds,
                                       valid_sets=[vs], callbacks=[lgb.early_stopping(args.patience, verbose=False)])
                classifier_rounds = classifier.best_iteration
            else:
                classifier_rounds = frozen[target]["classifier"]
                classifier = lgb.train(params(args, "binary"), ds, num_boost_round=classifier_rounds)
            probability = classifier.predict(XV, num_threads=args.threads)
            classifier.save_model(str(models / f"{target}_classifier.txt"))
            rounds[target] = {"classifier": classifier_rounds}
            np.save(out / f"{name}_{target}_probability.npy", probability)
            q_preds = []
            positive = observed & train[target].gt(0)
            positive_val = valid[target].gt(0).to_numpy() if name != "test" else None
            for alpha in levels:
                par = params(args, "quantile")
                par["alpha"] = alpha
                ds = lgb.Dataset(X.loc[positive], label=train.loc[positive, target], categorical_feature=core.CATEGORICAL)
                if frozen is None:
                    vs = lgb.Dataset(XV.iloc[positive_val], label=valid.loc[positive_val, target], reference=ds)
                    model = lgb.train(par, ds, num_boost_round=args.rounds,
                                      valid_sets=[vs], callbacks=[lgb.early_stopping(args.patience, verbose=False)])
                    selected_rounds = model.best_iteration
                else:
                    selected_rounds = frozen[target][str(alpha)]
                    model = lgb.train(par, ds, num_boost_round=selected_rounds)
                q_preds.append(model.predict(XV, num_threads=args.threads))
                model.save_model(str(models / f"{target}_q{alpha}.txt"))
                rounds[target][str(alpha)] = selected_rounds
                print(name, target, "quantile", alpha, "rounds", selected_rounds,
                      "elapsed", round(time.monotonic() - t0, 1), flush=True)
            q_preds = np.column_stack(q_preds)
            np.save(out / f"{name}_{target}_quantiles.npy", q_preds)
            pred = mixture_median(probability, q_preds, levels)
            j = core.TARGETS.index(target)
            prediction[:, j] = pred
            if name == "test":
                assert np.isfinite(pred).all() and (pred >= 0).all()
                details[target] = dict(rows=len(pred), mean=float(pred.mean()),
                                       predicted_positive_fraction=float(np.mean(pred > 0)))
            else:
                true = valid.loc[vo, target].to_numpy()
                brier = np.mean((probability[vo] - (true > 0)) ** 2)
                clipped = probability[vo].clip(1e-12, 1 - 1e-12)
                logloss = -np.mean((true > 0) * np.log(clipped) + (true == 0) * np.log1p(-clipped))
                details[target] = dict(mae=float(np.mean(np.abs(true - pred[vo]))),
                                       baseline_mae=float(np.mean(np.abs(true - baseline[vo, j]))),
                                       brier=float(brier), binary_logloss=float(logloss),
                                       predicted_positive_fraction=float(np.mean(pred > 0)))
            print(name, target, details[target], flush=True)
            np.save(out / f"{name}_prediction.npy", prediction)
        seen = valid.household_id.isin(train.loc[mask, "household_id"].unique()).to_numpy()
        if name == "test":
            reports[name] = dict(details=details, rounds=rounds, requested_targets=list(details),
                                 selection="April_heating_rounds; September_cooling_and_fan_rounds")
        else:
            reports[name] = dict(overall=core.score(valid, prediction), baseline=core.score(valid, baseline),
                             seen=core.score(valid, prediction, seen),
                             cold=core.score(valid, prediction, valid.Outdoor_Temperature.lt(50)),
                             baseline_cold=core.score(valid, baseline, valid.Outdoor_Temperature.lt(50)),
                             details=details, rounds=rounds,
                             requested_targets=[t for t in core.TARGETS if t in details],
                             baseline_kind=("training_household_median" if name == "cold_transfer" else "original_global_lightgbm"),
                             selection=("frozen_April_rounds; February_labels_used_only_for_evaluation" if frozen is not None else "forward_validation_early_stopping"))
        np.save(out / f"{name}_id.npy", valid.id.to_numpy())
        core.save_json(out / "metrics.json", reports)
        if name != "test":
            print(name, "weighted", reports[name]["overall"]["weighted_mae"], flush=True)
    core.save_json(out / "configuration.json", {**vars(args), "rounds_source": str(args.rounds_source), "levels": levels, "features": list(X.columns),
                                                "lightgbm_version": lgb.__version__})


if __name__ == "__main__":
    main()
