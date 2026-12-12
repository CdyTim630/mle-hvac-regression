"""Audit final CSV, mandatory independent replay, and all required model files.

Model/data checks are read-only. Only audit reports are written. No fitting,
prediction, cache rebuilding, or test-accuracy estimation occurs here.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_optimized as runner

BASELINE_SHA256 = "ef4c2976bbb43895fcb875c77a0970f2b297f5976cf0cca54716663a53a8505c"
FEATURE_SOURCES = ["ntu-115-1-ml-learning-tech-reg-game/train.csv",
                   "ntu-115-1-ml-learning-tech-reg-game/test.csv",
                   "train_hvac.py", "experiments/feature_search.py", "experiments/global_search.py"]
RUN_SOURCES = ["train_optimized.py", "train_hvac.py", "experiments/hurdle.py",
               "experiments/per_household.py", "experiments/global_search.py", "experiments/feature_search.py"]
NEURAL_SOURCES = ["experiments/neural_baseline.py", "experiments/neural_frozen.py"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    require(path.is_file(), f"Missing required file: {path}")
    return json.loads(path.read_text())


def vector_hash(values):
    return hashlib.sha256(values.to_numpy().tobytes()).hexdigest()


def frame_hash(frame, columns):
    """The persisted neural manifest's dtype-aware, ordered training-row hash."""
    h = hashlib.sha256(json.dumps([(c, str(frame[c].dtype)) for c in columns]).encode())
    for start in range(0, len(frame), 32768):
        h.update(pd.util.hash_pandas_object(frame.iloc[start:start+32768][columns], index=False).to_numpy().tobytes())
    return h.hexdigest()


def readonly_signature():
    current = {name: runner.file_digest(ROOT / name) for name in FEATURE_SOURCES}
    cached = read_json(ROOT / "experiments/cache/frozen_runner_cache_manifest.json")
    require(cached == current, "Feature-cache source signature is stale; audit will not rebuild it")
    return current


def protect_baseline():
    originals = [ROOT / "submission.csv", ROOT / "experiments/baseline_public_1.87264/submission.csv"]
    report = {}
    for path in originals:
        require(path.is_file(), f"Missing protected baseline: {path}")
        digest = runner.file_digest(path)
        require(digest == BASELINE_SHA256, f"Original Public 1.87264 submission changed: {path}")
        report[str(path.relative_to(ROOT))] = digest
    # Preserve every archived baseline artifact; extra new reports are harmless.
    archive = ROOT / "experiments/baseline_public_1.87264/artifacts"
    require(archive.is_dir(), "Missing baseline artifact archive")
    for backup in sorted(archive.rglob("*")):
        if not backup.is_file():
            continue
        original = ROOT / "artifacts" / backup.relative_to(archive)
        require(original.is_file(), f"Protected baseline artifact was removed: {original}")
        digest = runner.file_digest(backup)
        require(runner.file_digest(original) == digest, f"Protected baseline artifact changed: {original}")
        report[str(original.relative_to(ROOT))] = digest
        report[str(backup.relative_to(ROOT))] = digest
    return report


def verify_booster(path, features, rounds, inventory, role, objective=None, alpha=None):
    require(path.is_file(), f"Missing required model: {path}")
    model = lgb.Booster(model_file=str(path))
    require(model.feature_name() == features, f"Model feature schema mismatch: {path}")
    require(model.num_trees() == int(rounds), f"Model tree-count mismatch: {path}: {model.num_trees()} != {rounds}")
    if objective is not None:
        require(str(model.params.get("objective", "")).split(" ", 1)[0] == objective,
                f"Model objective mismatch: {path}")
    if alpha is not None:
        require(np.isclose(float(model.params.get("alpha", np.nan)), alpha), f"Wrong quantile level: {path}")
    inventory.append({"path": str(path), "role": role, "features": len(features), "trees": model.num_trees()})
    del model


def verify_models(folder, recipe, fit, test, ids, signature):
    required, inventory, local_summary = set(), [], {}
    fit_ids_hash = vector_hash(fit.id)
    used = [member["component"] for cfg in recipe["targets"].values() for member in cfg["members"]]
    require(set(used) == set(recipe["components"]), "Recipe contains missing or unused components")
    for key, spec in recipe["components"].items():
        directory = folder / "models" / spec["target"] / key
        manifest_path = directory / "manifest.json"
        manifest = read_json(manifest_path)
        require(manifest["spec"] == spec and manifest["feature_signature"] == signature, f"Stale component manifest: {key}")
        require(manifest["fit_ids_sha256"] == fit_ids_hash, f"Wrong training IDs: {key}")
        require(manifest["fit_labels_sha256"] == vector_hash(fit[spec["target"]]), f"Wrong training labels: {key}")
        require(manifest["lightgbm"] == lgb.__version__, f"LightGBM version differs: {key}")
        required.update([manifest_path, directory / "prediction_ids.npy", directory / "predictions.npy"])
        np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), ids)
        component_prediction = np.load(directory / "predictions.npy")
        require(component_prediction.shape == (len(ids),) and np.isfinite(component_prediction).all(), f"Invalid component predictions: {key}")
        model_paths = []
        if spec["kind"] == "lgb":
            model_path = directory / "model.txt"
            verify_booster(model_path, spec["features"], spec["rounds"], inventory, key)
            model_paths.append(model_path)
        elif spec["kind"] == "hurdle":
            model_path = directory / "classifier.txt"
            verify_booster(model_path, spec["features"], spec["rounds"]["classifier"], inventory, key, "binary")
            model_paths.append(model_path)
            for alpha in spec["levels"]:
                model_path = directory / f"q{alpha}.txt"
                verify_booster(model_path, spec["features"], spec["rounds"][str(alpha)], inventory, key, "quantile", alpha)
                model_paths.append(model_path)
            probability = np.load(directory / "probability.npy")
            quantiles = np.load(directory / "quantiles.npy")
            require(probability.shape == (len(ids),) and np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all(), f"Invalid classifier probabilities: {key}")
            require(quantiles.shape == (len(ids), len(spec["levels"])) and np.isfinite(quantiles).all(), f"Invalid quantile predictions: {key}")
            required.update([directory / "probability.npy", directory / "quantiles.npy"])
        else:
            raise ValueError(f"Unsupported component kind: {spec['kind']}")
        required.update(model_paths)
        # Prefitted stable weights must remain byte-identical even after replay
        # regenerates prediction arrays and reformats compatible manifests.
        prefit_path = directory / "prefit_checks.json"
        if prefit_path.exists():
            prefit = read_json(prefit_path)
            for path in model_paths:
                require(runner.file_digest(path) == prefit["artifact_sha256"][path.name], f"Prefitted weight file changed: {path}")

    for target, cfg in recipe["targets"].items():
        if not cfg.get("local_weight", 0):
            continue
        base_names = list(pd.read_pickle(ROOT / "experiments/cache/train_features.pkl").columns)
        features = [name for name in base_names if name not in ["household_id", "year_sin", "year_cos"]]
        parameters = dict(objective="regression_l1", metric="l1", learning_rate=.05, num_leaves=15,
                          min_data_in_leaf=25, feature_fraction=.9, lambda_l2=5, max_bin=63, verbosity=-1,
                          num_threads=1, seed=20261008, deterministic=True, force_col_wise=True)
        expected = {"fit_ids_sha256": fit_ids_hash, "fit_labels_sha256": vector_hash(fit[target]),
                    "parameters": parameters, "features": features, "rounds": 220,
                    "minimum_rows": 672, "feature_signature": signature}
        directory = folder / "models" / target / "local" / runner.digest(expected)[:12]
        require(read_json(directory / "manifest.json") == expected, f"Local manifest mismatch: {target}")
        required.add(directory / "manifest.json")
        eligible, fallback, constant = [], [], []
        for household in sorted(test.household_id.unique()):
            y = fit.loc[fit.household_id.eq(household) & fit[target].notna(), target]
            if len(y) < expected["minimum_rows"]:
                fallback.append(int(household))
                continue
            eligible.append(int(household))
            if y.nunique() == 1:
                path = directory / f"{household}.json"
                require(read_json(path)["constant"] == float(y.iloc[0]), f"Local constant mismatch: {household}")
                constant.append(int(household))
            else:
                path = directory / f"{household}.txt"
                verify_booster(path, features, expected["rounds"], inventory, f"local_{target}_{household}")
            required.add(path)
        local_summary[target] = {"eligible_households": eligible, "fallback_households": fallback,
                                 "constant_households": constant, "minimum_observed_rows": expected["minimum_rows"]}

    neural_summary = None
    if recipe.get("neural"):
        directory = folder / "models/neural"
        manifest = read_json(directory / "manifest.json")
        spec = recipe["neural"]["spec"]
        spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        require(manifest["spec_sha256"] == spec_hash and read_json(directory / "spec.json") == spec, "Neural specification mismatch")
        require(manifest["feature_signature"] == signature, "Stale neural feature signature")
        source_hashes = {name: runner.file_digest(ROOT / name) for name in NEURAL_SOURCES}
        require(manifest["source_sha256"] == source_hashes, "Neural source hash mismatch")
        require(manifest["fit_sha256"] == frame_hash(fit, ["id", "timestamp", "household_id", *runner.core.TARGETS]), "Neural training rows/labels differ")
        require(manifest["training_rows"] == int(fit[runner.core.TARGETS].notna().all(axis=1).sum()), "Neural training-row count mismatch")
        require(manifest["scaler_rows"] == len(fit) and manifest["epochs"] == spec["epochs"], "Neural scaler rows/epochs differ")
        require(manifest["validation_used_for_fitting"] is False, "Neural fit reports validation usage")
        expected_files = {"model.pt", "preprocessing.npz", "vocabulary.json", "spec.json", "training_history.json"}
        require(set(manifest["artifact_sha256"]) == expected_files, "Neural artifact manifest is incomplete")
        for name, expected_hash in manifest["artifact_sha256"].items():
            path = directory / name
            require(path.is_file() and runner.file_digest(path) == expected_hash, f"Neural artifact missing/corrupt: {path}")
            required.add(path)
        required.add(directory / "manifest.json")
        history = read_json(directory / "training_history.json")
        require([item["epoch"] for item in history] == list(range(1, spec["epochs"] + 1)), "Neural epoch history mismatch")
        require([item["learning_rate"] for item in history] == spec["learning_rates"], "Neural learning-rate history mismatch")
        neural_summary = {"epochs": spec["epochs"], "required_artifacts_verified": sorted(expected_files),
                          "validation_used_for_fitting": False}
    return required, inventory, local_summary, neural_summary


def audit(args):
    require(args.replay is not None, "An independent predict-only replay is required")
    require(args.replay.resolve() != args.submission.resolve(), "Replay must use a separate CSV path")
    protected = protect_baseline()
    folder = args.run_dir / "test"
    recipe = read_json(args.recipe)
    require(read_json(folder / "recipe.json") == recipe, "Saved recipe differs from requested recipe")
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv")
    test = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/test.csv", usecols=["id", "timestamp", "household_id", "Outdoor_Temperature"])
    saved = pd.read_csv(args.submission)
    targets = runner.core.TARGETS
    require(list(saved.columns) == list(sample.columns) == ["id", *targets], "Submission schema mismatch")
    require(saved.id.is_unique and test.id.is_unique and sample.id.is_unique, "Duplicate IDs")
    require(len(saved) == len(test) == len(sample) == 883200, "Submission row-count mismatch")
    np.testing.assert_array_equal(saved.id, sample.id)
    np.testing.assert_array_equal(np.sort(saved.id), np.sort(test.id))
    values = saved[targets].to_numpy()
    require(np.isfinite(values).all() and (values[:, 1:] >= 0).all(), "Non-finite/negative submission targets")
    for column, target in enumerate(targets[1:], 1):
        require((values[:, column] <= recipe["targets"][target]["cap"]).all(), f"Target exceeds recorded cap: {target}")
    if recipe.get("energy_quantum") is not None:
        quantum = float(recipe["energy_quantum"])
        require(np.isfinite(quantum) and quantum > 0, "Invalid energy quantum")
        ticks = values[:, 1:] / quantum
        np.testing.assert_array_equal(ticks, np.rint(ticks))

    ids = np.load(folder / "ids.npy")
    np.testing.assert_array_equal(ids, test.id)
    prediction = np.load(folder / "predictions.npy")
    require(prediction.shape == (len(ids), 4) and np.isfinite(prediction).all(), "Invalid saved final prediction matrix")
    prediction = pd.DataFrame(prediction, index=ids, columns=targets).loc[saved.id].to_numpy()
    maximum_csv_error = float(np.max(np.abs(values - prediction)))
    require(maximum_csv_error <= 5.1e-9, f"CSV roundtrip mismatch: {maximum_csv_error}")
    signature = readonly_signature()
    completed = read_json(folder / "run_train.json")
    record = read_json(folder / "run_predict.json")
    expected_sources = RUN_SOURCES + (NEURAL_SOURCES if recipe.get("neural") else [])
    current_sources = {name: runner.file_digest(ROOT / name) for name in expected_sources}
    fit = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    for mode, provenance in [("train", completed), ("predict", record)]:
        require(provenance["status"] == "complete" and provenance["mode"] == mode and provenance["fold"] == "test", f"Incomplete {mode} run")
        require(provenance["recipe_sha256"] == runner.digest(recipe), f"{mode} recipe mismatch")
        require(provenance["feature_signature"] == signature and provenance["sources_sha256"] == current_sources, f"Stale {mode} source/data signatures")
        require(provenance["training_rows"] == len(fit) and provenance["prediction_rows"] == len(test), f"Wrong {mode} row counts")
        require(provenance["training_before"] == "2017-10-01", f"Wrong {mode} training cutoff")
    require(record["versions"] == completed["versions"], "Train/replay software versions differ")
    require(datetime.fromisoformat(record["started_utc"]) >= datetime.fromisoformat(completed["completed_utc"]), "Replay predates the completed final run")
    snapshot = args.run_dir / "source_snapshots" / runner.digest(current_sources)[:12]
    for name, expected_hash in current_sources.items():
        path = snapshot / name
        require(path.is_file() and runner.file_digest(path) == expected_hash, f"Source snapshot missing/corrupt: {name}")

    replay = pd.read_csv(args.replay)
    require(list(replay.columns) == list(saved.columns), "Replay schema differs")
    np.testing.assert_array_equal(replay.id, saved.id)
    np.testing.assert_array_equal(replay[targets].to_numpy(), values)
    replay_hash = runner.file_digest(args.replay)
    csv_record = read_json(folder / "submission_checks.json")
    require(csv_record["sha256"] == replay_hash and csv_record["recipe_sha256"] == runner.digest(recipe), "Latest CSV check does not match the replay")
    required, inventory, local_summary, neural_summary = verify_models(folder, recipe, fit, test, ids, signature)
    del fit

    ordered_test = test.set_index("id").loc[saved.id].reset_index()
    month = pd.to_datetime(ordered_test.timestamp, utc=True).dt.strftime("%Y-%m")
    rows = []
    for period in sorted(month.unique()):
        mask = month.eq(period).to_numpy()
        for column, target in enumerate(targets):
            x = values[mask, column]
            rows.append({"month": period, "target": target, "rows": len(x), "mean": float(x.mean()),
                         "minimum": float(x.min()), "p01": float(np.quantile(x, .01)), "p50": float(np.median(x)),
                         "p99": float(np.quantile(x, .99)), "maximum": float(x.max()),
                         "zero_fraction": float(np.mean(x == 0)),
                         "cap_fraction": float(np.mean(x == recipe["targets"][target].get("cap", np.inf)))})
    hashes = {str(path.relative_to(args.run_dir)): runner.file_digest(path) for path in sorted(required)}
    report = {"recipe_sha256": runner.digest(recipe), "auditor_source_sha256": runner.file_digest(Path(__file__)),
              "submission": str(args.submission), "submission_sha256": runner.file_digest(args.submission),
              "rows": len(saved), "all_ids_exactly_once_in_sample_order": True, "all_finite": True,
              "energy_nonnegative_within_recorded_caps": True, "energy_quantum": recipe.get("energy_quantum"),
              "maximum_csv_roundtrip_error": maximum_csv_error,
              "original_submission_unchanged_sha256": BASELINE_SHA256, "protected_baseline_artifact_sha256": protected,
              "saved_model_replay": {"path": str(args.replay), "all_values_exactly_equal": True, "sha256": replay_hash},
              "model_artifact_sha256": hashes, "booster_inventory": inventory,
              "local_models": local_summary, "neural_model": neural_summary,
              "source_snapshot_verified": str(snapshot), "cache_rebuilt_by_audit": False,
              "test_accuracy_available": False}
    pd.DataFrame(rows).to_csv(folder / "monthly_prediction_summary.csv", index=False)
    runner.core.save_json(folder / "final_audit.json", report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"model_artifact_sha256", "booster_inventory", "protected_baseline_artifact_sha256"}}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--submission", type=Path, default=ROOT / "submission_optimized.csv")
    parser.add_argument("--replay", type=Path, required=True)
    audit(parser.parse_args())
