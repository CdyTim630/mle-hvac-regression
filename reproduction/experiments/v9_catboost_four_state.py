"""One fixed CatBoost four-state classifier; all v7 downstream pieces unchanged.

Only April/September development in this runner. No evaluation set, early
stopping, temperature fitting, probability blend or round/weight search.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v7_fan_four_mass as four
import catboost
from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd

OUT = ROOT / "experiments/results/optimization_v9/catboost_four_state"
FOLDS = {"april": 4, "september": 9}
PARAMETERS = dict(iterations=1000, depth=6, learning_rate=.05, l2_leaf_reg=5,
    loss_function="MultiClass", boosting_type="Plain", bootstrap_type="Bernoulli",
    subsample=.9, random_seed=20261015, thread_count=3, allow_writing_files=False,
    one_hot_max_size=2, nan_mode="Min", use_best_model=False)


def transform(X, features, categorical):
    assert list(X.columns) == features
    result = X.copy()
    for name in categorical:
        # The pre-existing codes are deterministic exogenous category identities.
        # String conversion includes a fixed 'nan' token when a code is missing.
        result[name] = result[name].astype(object).map(lambda value: "nan" if pd.isna(value) else str(value)).astype(object)
    numeric = result.drop(columns=categorical)
    assert not np.isinf(numeric.to_numpy()).any(), "Do not silently replace infinities"
    assert all(result[name].map(type).eq(str).all() for name in categorical)
    return result


def selfcheck():
    X = pd.DataFrame({"household_id": pd.Categorical([1, 2, None]), "x": [1., np.nan, 2.]})
    before = X.copy(deep=True)
    Z = transform(X, list(X), ["household_id"])
    assert Z.household_id.tolist() == ["1", "2", "nan"] and np.isnan(Z.x.iloc[1])
    pd.testing.assert_frame_equal(X, before)
    assert all(four.development_gates(dict(april=-.005, september=-.005)).values())
    assert not all(four.development_gates(dict(april=1e-8, september=-.1)).values())
    return {"categorical_missing_fixed_token": True, "numeric_nan_preserved": True,
        "transform_does_not_mutate_source": True, "development_boundaries": True}


def prepare():
    old = four.read(four.OUT / "plan.json")
    assert four.read(four.OUT / "development/selection.json")["passed"]
    four.verify(old["source_sha256"])
    inventory = dict(old["source_sha256"])
    paths = [Path(__file__), four.OUT / "plan.json", four.OUT / "development/selection.json",
        ROOT / "experiments/v7_fan_four_mass.py"]
    paths += [p for p in (four.OUT / "development").rglob("*") if p.is_file()]
    for path in paths:
        name = str(path.relative_to(ROOT)); digest = four.sha(path)
        if name in inventory: assert inventory[name] == digest
        inventory[name] = digest
    plan = {"hypothesis": "A symmetric-tree CatBoost four-state classifier may improve fan probabilities beyond LightGBM's leafwise classifier.",
        "candidate_count": 1, "baseline": "Same-fold accepted v7 four-state final fan arrays, not v6.",
        "features": old["features"], "categorical_features": old["categorical_features"],
        "parameters": PARAMETERS, "class_order": ["zero", "five", "other_interior", "thirty"],
        "training_labels": "Exactly finite fan labels in timestamps strictly before evaluation month; no auxiliary target labels.",
        "transform": {"categorical": "astype(object), then str(value) with explicit missing -> nan string, retain object dtype; original deterministic category codes",
            "numeric": "Unchanged dtype/values including NaN; reject infinity", "feature_order": "Exact v7 141 features"},
        "unchanged": "All v7 five conditional quantiles, legacy base, four_mass_median, .25/.75 weights, clip0..30 and quarter rounding.",
        "weights": {"base": .25, "four_mass": .75}, "early_stopping": False, "eval_set": None,
        "development": FOLDS, "development_gate": {"both_fan_deltas_le": 0, "mean_equal_month_weighted_delta_le": -.001},
        "failure_policy": "Complete both development folds; reject failing candidate without changed settings, extensions or CSV.",
        "confirmation_policy": "Only after development passes and a separately frozen runner: same 1000 rounds/depth6, March/May/July/August mean fan delta<0, >=3/4 improve, every delta<=.01, retrospective winter<=0; then same winter-model Q1.",
        "cost_note": "1000 symmetric vector-leaf trees is not an exact tree/leaf budget match to LightGBM 432x4 scalar trees; compare this complete fixed architecture.",
        "maximum_own_heavy_processes": 1, "threads": 3, "no_test_or_submission": True,
        "source_sha256": inventory, "versions": {"catboost": catboost.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "selfcheck": selfcheck()}
    path = OUT / "plan.json"
    if path.exists():
        plan["declared_utc"] = four.read(path)["declared_utc"]; assert four.read(path) == plan
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        four.immutable(path, plan); shutil.copy2(Path(__file__), OUT / "source.py")
    print(json.dumps({"plan_sha256": four.sha(path), "source_sha256": four.sha(Path(__file__)), "no_fit_or_candidate_score": True}), flush=True)


def control(fold, fit, valid, plan):
    folder = four.OUT / "development" / fold
    metadata = four.read(folder / "metrics.json")
    assert metadata["fit_ids_sha256"] == four.array_sha(fit.id.to_numpy())
    assert metadata["fit_labels_sha256"] == four.array_sha(fit.fan_energy.to_numpy())
    assert metadata["evaluation_ids_sha256"] == four.array_sha(valid.id.to_numpy())
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    p, q, base = [np.load(folder / f"{name}.npy") for name in ["probability", "quantiles", "base"]]
    baseline = four.processed(.25 * base + .75 * four.four_mass_median(p, q))
    np.testing.assert_array_equal(baseline, np.load(folder / "candidate_fan.npy"))
    return q, base, baseline


def predict(fold, fit, valid_ids, X, XV, plan, directory, predict_only=False):
    observed = np.isfinite(fit.fan_energy.to_numpy())
    labels = four.classes(fit.loc[observed, "fan_energy"].to_numpy())
    assert list(X.columns) == list(XV.columns) == plan["features"]
    contract = {"plan_sha256": four.sha(OUT / "plan.json"), "parameters": plan["parameters"],
        "transform": plan["transform"], "features": plan["features"], "categorical_features": plan["categorical_features"],
        "fit_ids_sha256": four.array_sha(fit.id.to_numpy()), "fit_fan_labels_sha256": four.array_sha(fit.fan_energy.to_numpy()),
        "head_fit_ids_sha256": four.array_sha(fit.loc[observed, "id"].to_numpy()), "class_labels_sha256": four.array_sha(labels),
        "evaluation_ids_sha256": four.array_sha(valid_ids), "class_counts": np.bincount(labels, minlength=4).tolist(),
        "training_rows": int(observed.sum()), "no_validation_dataset": True, "catboost": catboost.__version__}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "classifier.cbm"; meta_path = directory / "classifier.json"; pred_path = directory / "first_probability.npy"
    V = transform(XV, plan["features"], plan["categorical_features"])
    eval_pool = Pool(V, cat_features=plan["categorical_features"])
    if meta_path.exists():
        metadata = four.read(meta_path); assert metadata["contract"] == contract
        assert four.sha(path) == metadata["model_sha256"] and four.sha(pred_path) == metadata["prediction_sha256"]
        model = CatBoostClassifier(); model.load_model(str(path))
    else:
        assert not predict_only, "Predict-only cannot train a missing model"
        assert not path.exists() and not pred_path.exists(), "Preserve incomplete head without silently overwriting"
        T = transform(X.loc[observed], plan["features"], plan["categorical_features"])
        train_pool = Pool(T, labels, cat_features=plan["categorical_features"])
        print(f"Fit CatBoost four-state/{fold}: {len(labels):,} rows, fixed1000/depth6,3threads", flush=True)
        start = time.monotonic(); model = CatBoostClassifier(**plan["parameters"])
        model.fit(train_pool, verbose=200)
        first = model.predict_proba(eval_pool, thread_count=3)
        model.save_model(str(path)); del model, train_pool, T; gc.collect()
        model = CatBoostClassifier(); model.load_model(str(path))
        np.testing.assert_array_equal(first, model.predict_proba(eval_pool, thread_count=3))
        four.immutable(pred_path, first)
        metadata = {"contract": contract, "model_sha256": four.sha(path), "prediction_sha256": four.sha(pred_path),
            "save_reload_max_absolute_difference": 0., "seconds": time.monotonic()-start,
            "actual_all_parameters": model.get_all_params()}
        four.immutable(meta_path, metadata)
    assert model.feature_names_ == plan["features"] and model.tree_count_ == PARAMETERS["iterations"]
    np.testing.assert_array_equal(model.classes_, np.arange(4))
    result = model.predict_proba(eval_pool, thread_count=3)
    np.testing.assert_array_equal(result, np.load(pred_path))
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    np.testing.assert_allclose(result.sum(1), 1, rtol=0, atol=1e-12)
    del model, eval_pool, V; gc.collect()
    return result, metadata


def run(predict_only=False):
    plan = four.read(OUT / "plan.json"); four.verify(plan["source_sha256"])
    assert four.sha(Path(__file__)) == four.sha(OUT / "source.py")
    assert plan["versions"] == {"catboost": catboost.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    if predict_only:
        def forbidden(*args, **kwargs): raise RuntimeError("Predict-only forbids training")
        CatBoostClassifier.fit = forbidden
        catboost.train = forbidden
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    features = four.load_features("train", "thermal")
    assert raw.index.equals(features.index) and list(features.columns) == plan["features"]
    reports = {}
    for fold, month in FOLDS.items():
        fm = raw.timestamp.dt.month.lt(month); vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm].drop(columns=["indoor_temperature", "cooling_energy", "heating_energy"]).reset_index(drop=True)
        valid = raw.loc[vm].drop(columns=["indoor_temperature", "cooling_energy", "heating_energy"]).reset_index(drop=True)
        X = features.loc[fm].reset_index(drop=True); XV = features.loc[vm].reset_index(drop=True)
        directory = OUT / "development" / fold
        if predict_only: four.verify(four.read(directory / "integrity.json")["files_sha256"])
        q, base, baseline = control(fold, fit, valid, plan)
        p, meta = predict(fold, fit, valid.id.to_numpy(), X, XV, plan, directory / "models", predict_only)
        component = four.four_mass_median(p, q); candidate = four.processed(.25*base + .75*component)
        masks = four.original.slices(fit, valid)
        masks.update(truth_five=valid.fan_energy.eq(5).to_numpy(), outdoor_le30=valid.Outdoor_Temperature.le(30).to_numpy())
        y = valid.fan_energy.to_numpy(dtype=float)
        before, after = [four.score_slices(y, z, masks) for z in [baseline, candidate]]
        delta = after["overall"]["mae"] - before["overall"]["mae"]
        report = {"fold": fold, "plan_sha256": four.sha(OUT / "plan.json"), "classifier": meta,
            "baseline": before, "candidate": after, "fan_delta": delta, "weighted_delta": .2*delta,
            "bootstrap": four.bootstrap(valid, baseline, candidate, seed=20261015, repetitions=2000),
            "baseline_v7_reconstruction_exact": True, "other_targets_never_read": True}
        for name, value in [("ids", valid.id.to_numpy()), ("probability", p), ("quantiles", q), ("base", base),
                            ("baseline_fan", baseline), ("component", component), ("candidate_fan", candidate)]:
            four.immutable(directory / f"{name}.npy", value)
        four.immutable(directory / "metrics.json", report)
        inventory = {str(path.relative_to(ROOT)): four.sha(path) for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "integrity.json"}
        four.immutable(directory / "integrity.json", {"files_sha256": inventory})
        reports[fold] = report
        print(json.dumps({"fold": fold, "baseline": before["overall"], "candidate": after["overall"], "fan_delta": delta}), flush=True)
        del fit, valid, X, XV; gc.collect()
    deltas = {fold: report["fan_delta"] for fold, report in reports.items()}
    gates = four.development_gates(deltas)
    selection = {"passed": all(gates.values()), "gates": gates, "deltas": deltas,
        "mean_weighted_delta": float(np.mean(list(deltas.values())))*.2,
        "plan_sha256": four.sha(OUT / "plan.json"), "all_inputs_unchanged": True,
        "confirmation_scored": False, "next_action": "Freeze separate confirmation protocol" if all(gates.values()) else "REJECT; no confirmation or rescued settings"}
    four.verify(plan["source_sha256"])
    four.immutable(OUT / "development/selection.json", selection)
    if predict_only:
        four.immutable(OUT / "predict_only_audit.json", {"passed": True, "training_calls": 0,
            "both_models_and_all_arrays_metrics_exact": True, "source_sha256": four.sha(Path(__file__)),
            "plan_sha256": four.sha(OUT / "plan.json"), "selection_sha256": four.sha(OUT / "development/selection.json")})
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selfcheck", action="store_true"); group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--development", action="store_true"); group.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.selfcheck: print(json.dumps(selfcheck(), indent=2))
    elif args.prepare_only: prepare()
    else: run(args.predict_only)
