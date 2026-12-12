"""Gated full-data fan75 capacity builder: one new fixed classifier head.

--prepare-only does no fitting or prediction. --fit requires accepted frozen
capacity confirmation. --predict-only never trains and rejects missing or
changed models. All prior sources/models/submissions are read-only.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features, mixture_median
from experiments.fan_three_mass import three_mass_median
from experiments.v6_distribution_blend import sha, array_sha, processed, write_json
from experiments import v6_confirm_classifier_capacity as confirmation

RESULT = ROOT / "experiments/results/optimization_v6/fan_classifier_capacity/confirmation"
FAN75 = ROOT / "experiments/results/optimization_v6/distribution_blend"
OUT = ROOT / "optimized/fan75_capacity_candidate"
V5 = ROOT / "optimized/three_mass_candidate"
V4 = ROOT / "optimized/frozen_v4"
OLD_KEY = "fan_energy__fan_three_mass_thermal"
NEW_KEY = "fan_energy__fan_three_mass_capacity241"
BASE_KEY = "fan_energy__hurdle_base"
OLD_MODEL = V5 / "test/models/fan_energy" / OLD_KEY
MODEL = OUT / "test/models/fan_energy" / NEW_KEY
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
COLUMNS = ["id", *TARGETS]
HEADS = ["classifier", "0.1", "0.3", "0.5", "0.7", "0.9"]
SUBMISSION = ROOT / "submission_v6_fan75_capacity.csv"
SOURCE_CSV = ROOT / "submission_v6_fan75.csv"


def read(path):
    return json.loads(Path(path).read_text())


def filename(head):
    return "classifier.txt" if head == "classifier" else f"q{head}.txt"


def verify(mapping, root=ROOT):
    for name, expected in mapping.items():
        if sha(root / name) != expected:
            raise ValueError(f"Changed or corrupt required artifact: {root / name}")


def immutable_json(path, value):
    if path.exists():
        if read(path) != value: raise ValueError(f"Existing immutable JSON differs: {path}")
    else:
        write_json(path, value)


def prepare():
    candidate = read(RESULT / "candidate_recipe.json")
    current = read(FAN75 / "candidate_recipe.json")
    oldspec, newspec = current["components"][OLD_KEY], candidate["components"][NEW_KEY]
    assert newspec["rounds"]["classifier"] == 241 and oldspec["rounds"]["classifier"] == 432
    assert newspec["kind"] == "fan_three_mass_head_specific"
    assert newspec["classifier_parameters"] == read(RESULT / "plan.json")["classifier_parameters"]
    assert newspec["parameters"] == oldspec["parameters"]
    restored = copy.deepcopy(candidate)
    del restored["components"][NEW_KEY]
    restored["components"][OLD_KEY] = oldspec
    restored["description"] = current["description"]
    for member in restored["targets"]["fan_energy"]["members"]:
        if member["component"] == NEW_KEY: member["component"] = OLD_KEY
    assert restored == current
    for key in set(oldspec) | set(newspec):
        if key not in {"source", "rounds", "kind", "classifier_parameters", "classifier_rounds_selected_on"}:
            assert oldspec.get(key) == newspec.get(key)
    assert [h for h in oldspec["rounds"] if oldspec["rounds"][h] != newspec["rounds"][h]] == ["classifier"]
    prior = read(V5 / "full_audit.json")
    assert prior["status"] == "passed" and prior["byte_for_byte_equal_to_independent_predict_only_replay"]
    verify(prior["all_checkpoint_files_unchanged_by_replay"], V5)
    v4audit = read(V4 / "test/final_audit.json")
    base_hashes = {name: value for name, value in v4audit["model_artifact_sha256"].items() if f"/{BASE_KEY}/" in name}
    assert len(base_hashes) == 9
    verify(base_hashes, V4)
    fan75audit = read(FAN75 / "candidate_build/candidate_audit.json")
    fan75replay = read(FAN75 / "candidate_build/replay_audit.json")
    assert sha(SOURCE_CSV) == fan75audit["submission_sha256"] == fan75replay["submission_sha256"]
    assert fan75replay["byte_for_byte_equal_to_separate_build"]
    old_contract = read(V5 / "pipeline_contract.json")
    paths = [Path(__file__), ROOT / "experiments/v6_confirm_classifier_capacity.py", ROOT / "experiments/v6_fan75_q5_combo.py", ROOT / "experiments/v6_distribution_blend.py",
             ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py", RESULT / "plan.json",
             RESULT / "candidate_recipe.json", RESULT.parent / "selection.json", FAN75 / "candidate_recipe.json",
             FAN75 / "candidate_build/candidate_audit.json", FAN75 / "candidate_build/replay_audit.json",
             V5 / "full_audit.json", V5 / "pipeline_contract.json", V4 / "test/final_audit.json", SOURCE_CSV]
    mapping = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    mapping.update({str((V5 / name).relative_to(ROOT)): value for name, value in prior["all_checkpoint_files_unchanged_by_replay"].items()})
    mapping.update({str((V4 / name).relative_to(ROOT)): value for name, value in base_hashes.items()})
    for key in ["experiments/cache/train.pkl", "experiments/cache/test.pkl", "experiments/cache/train_features.pkl", "experiments/cache/test_features.pkl",
                "experiments/cache/extra_features_train.pkl", "experiments/cache/extra_features_test.pkl", "experiments/cache/thermal_features_train.pkl", "experiments/cache/thermal_features_test.pkl",
                "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv"]:
        mapping[key] = old_contract["inputs"][key]
    mapping.update(old_contract["sources"])
    mapping.update(old_contract["protected_files"])
    verify(mapping)
    plan = {"purpose": "Prospective capacity-only fan75 builder; prepare does not fit or run test inference; original five quantiles, no q5 extension",
            "new_head": {"objective": "multiclass", "num_class": 3, "rounds": 241, "trees": 723, "threads": 3},
            "unchanged_heads": ["0.1", "0.3", "0.5", "0.7", "0.9"],
            "full_training": "All observed original fan training labels; classes0 for zero,1 for interior,2 for30; no early stopping or validation labels",
            "gates": "Must pass frozen development plus all5 capacity confirmations, recalculated from immutable metrics, before --fit or --predict-only",
            "csv": "Replace only final fan field in source CSV bytes; preserve ID and first3 target raw fields and round-trip numeric values",
            "predict_only": "Existing complete model integrity required; never train; replay new classifier only and reuse audited original quantile arrays; CSV byte equality to separate build",
            "original_quantile_provenance": "Reuse previously independently replay-audited model bytes and arrays with exact manifest/fit-label/test-ID/hash checks; no repeat quantile inference",
            "new_spec": newspec, "old_spec": oldspec, "feature_signature": old_contract["feature_signature"],
            "source_sha256": mapping, "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    path = OUT / "production_plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert plan == read(path)
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, plan)
        shutil.copy2(Path(__file__), OUT / "builder_source.py")
        shutil.copy2(RESULT / "candidate_recipe.json", OUT / "recipe.json")
    print(path, flush=True)


def acceptance_contract(plan):
    assert confirmation.development_gate() == 241
    accepted = read(RESULT / "acceptance.json")
    assert accepted["passed"] and all(accepted["gates"].values())
    assert accepted["plan_sha256"] == sha(RESULT / "plan.json")
    assert accepted["candidate_recipe_sha256"] == sha(RESULT / "candidate_recipe.json")
    confirm_plan = read(RESULT / "plan.json")
    assert confirm_plan["acceptance"] == {"mean_forward_fan_delta_lt": 0., "minimum_improving_forward_folds": 3, "maximum_each_forward_fan_delta_le": .01, "winter_fan_delta_le": .01}
    verify(confirm_plan["source_sha256"])
    deltas = {}
    metric_hashes = {}
    for fold in ["march", "may", "july", "august", "winter"]:
        path = RESULT / fold / "metrics.json"
        met = read(path)
        delta = met["candidate"]["overall"]["mae"] - met["baseline"]["overall"]["mae"]
        assert delta == met["fan_delta"] == accepted["deltas"][fold]
        assert abs(.2 * delta - met["weighted_delta"]) < 1e-12
        deltas[fold] = delta
        assert sha(path) == accepted["metrics_sha256"][fold]
        assert met["classifier"]["contract"]["plan_sha256"] == sha(RESULT / "plan.json")
        assert met["classifier"]["contract"]["rounds"] == 241
        metric_hashes[str(path.relative_to(ROOT))] = sha(path)
    forward = [deltas[f] for f in ["march", "may", "july", "august"]]
    assert np.mean(forward) < 0 and sum(d < 0 for d in forward) >= 3 and max(forward) <= .01 and deltas["winter"] <= .01
    return {"production_plan_sha256": sha(OUT / "production_plan.json"), "confirmation_acceptance_sha256": sha(RESULT / "acceptance.json"),
            "confirmation_metrics_sha256": metric_hashes,
            "recipe_sha256": sha(RESULT / "candidate_recipe.json"), "new_spec": plan["new_spec"], "lightgbm": lgb.__version__}


def expected_manifest(spec, train, signature):
    return {"spec": spec, "fit_ids_sha256": array_sha(train.id.to_numpy()), "fit_labels_sha256": array_sha(train.fan_energy.to_numpy()),
            "lightgbm": lgb.__version__, "feature_signature": signature}


def strict_integrity(expected):
    integrity = read(MODEL / "model_integrity.json")
    assert read(MODEL / "manifest.json") == expected
    assert integrity["manifest_sha256"] == sha(MODEL / "manifest.json")
    for head in HEADS:
        assert sha(MODEL / filename(head)) == integrity["model_sha256"][filename(head)]
    for name, value in integrity["support_sha256"].items():
        assert sha(MODEL / name) == value
    return integrity


def fit_one_head(plan, train, xx, xv, old_q):
    MODEL.mkdir(parents=True, exist_ok=True)
    for head in plan["unchanged_heads"]:
        source, destination = OLD_MODEL / filename(head), MODEL / filename(head)
        if destination.exists(): assert sha(destination) == sha(source)
        else: shutil.copy2(source, destination)
    path, metadata = MODEL / "classifier.txt", MODEL / "classifier_fit.json"
    if metadata.exists():
        info = read(metadata)
        assert sha(path) == info["model_sha256"] and info["pipeline_contract_sha256"] == sha(OUT / "pipeline_contract.json")
        assert sha(MODEL / "classifier_first_probability.npy") == info["first_prediction_sha256"]
        return info
    if path.exists(): raise ValueError("Unverified partial classifier exists; refusing implicit replacement")
    spec = plan["new_spec"]
    take = train.fan_energy.notna()
    raw_labels = train.loc[take, "fan_energy"].to_numpy()
    labels = confirmation.states(raw_labels)
    assert set(np.unique(labels)) == {0, 1, 2}
    parameters = copy.deepcopy(spec["classifier_parameters"])
    assert parameters["num_threads"] == 3 and parameters["num_leaves"] == 127 and parameters["max_bin"] == 255
    assert parameters["objective"] == "multiclass" and parameters["num_class"] == 3
    print(f"Fit ONLY classifier: {int(take.sum()):,} full-data observed labels,241 fixed rounds,3 threads", flush=True)
    data = lgb.Dataset(xx.loc[take, spec["features"]], label=labels, categorical_feature=spec["categorical_features"])
    model = lgb.train(parameters, data, num_boost_round=241)
    assert model.current_iteration() == 241 and model.num_trees() == 723 and model.num_model_per_iteration() == 3
    model.save_model(str(path))
    saved = lgb.Booster(model_file=str(path))
    first = model.predict(xv.loc[:, spec["features"]], num_threads=3)
    final = saved.predict(xv.loc[:, spec["features"]], num_threads=3)
    np.testing.assert_array_equal(first, final)
    np.save(MODEL / "classifier_first_probability.npy", final)
    info = {"new_head_only": "classifier", "rounds": 241, "trees": 723, "observed_fit_rows": int(take.sum()),
            "observed_fit_ids_sha256": array_sha(train.loc[take, "id"].to_numpy()),
            "observed_fit_labels_sha256": array_sha(raw_labels), "fit_classes_sha256": array_sha(labels),
            "early_stopping": False, "validation_labels_used": False,
            "pipeline_contract_sha256": sha(OUT / "pipeline_contract.json"), "model_sha256": sha(path),
            "save_load_prediction_exact": True, "first_prediction_sha256": sha(MODEL / "classifier_first_probability.npy")}
    write_json(metadata, info)
    return info


def predict_heads(plan, test, xv, old_p, old_q):
    spec = plan["new_spec"]
    for head in plan["unchanged_heads"]:
        assert sha(MODEL / filename(head)) == sha(OLD_MODEL / filename(head))
    model = lgb.Booster(model_file=str(MODEL / "classifier.txt"))
    assert model.feature_name() == spec["features"] and model.current_iteration() == 241
    assert model.num_trees() == 723 and model.num_model_per_iteration() == 3
    assert model.params["objective"] == "multiclass" and model.params["num_class"] == 3
    p = model.predict(xv.loc[:, spec["features"]], num_threads=3)
    assert p.shape == (len(test), 3) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-14)
    assert sha(MODEL / "classifier_first_probability.npy") == read(MODEL / "classifier_fit.json")["first_prediction_sha256"]
    np.testing.assert_array_equal(p, np.load(MODEL / "classifier_first_probability.npy"))
    q = old_q.copy()
    prediction = three_mass_median(p, q)
    for name, value in [("probability", p), ("quantiles", q), ("predictions", prediction), ("prediction_ids", test.id.to_numpy())]:
        path = MODEL / f"{name}.npy"
        if path.exists(): np.testing.assert_array_equal(np.load(path), value)
        else: np.save(path, value)
    return prediction


def csv_with_preserved_fields(test, newfan, oldfan, predict_only, expected_rows=883200):
    source = pd.read_csv(SOURCE_CSV, float_precision="round_trip")
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv")
    assert list(source.columns) == list(sample.columns) == COLUMNS and len(source) == len(sample) == len(test) == expected_rows
    assert source.id.is_unique and sample.id.is_unique and test.id.is_unique
    np.testing.assert_array_equal(source.id.to_numpy(), sample.id.to_numpy())
    assert set(test.id) == set(sample.id)
    baseline = pd.Series(oldfan, index=test.id).loc[sample.id].to_numpy()
    changed = pd.Series(newfan, index=test.id).loc[sample.id].to_numpy()
    np.testing.assert_array_equal(baseline, source.fan_energy.to_numpy())
    destination = OUT / "submission_replay.csv" if predict_only else SUBMISSION
    tmp = destination.with_suffix(".tmp.csv")
    if tmp.exists(): raise ValueError("Unexpected partial output CSV exists")
    with SOURCE_CSV.open("rb") as original, tmp.open("wb") as result:
        header = original.readline()
        assert header.rstrip(b"\r\n").decode() == ",".join(COLUMNS)
        result.write(header)
        count = 0
        for count, (line, value) in enumerate(zip(original, changed, strict=True), 1):
            prefix = line.rstrip(b"\r\n").rsplit(b",", 1)[0]
            assert prefix.count(b",") == 3
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            result.write(prefix + b"," + format(float(value), ".17g").encode() + ending)
        assert count == expected_rows
    output = pd.read_csv(tmp, float_precision="round_trip")
    np.testing.assert_array_equal(output.id.to_numpy(), sample.id.to_numpy())
    np.testing.assert_array_equal(output[TARGETS[:3]].to_numpy(), source[TARGETS[:3]].to_numpy())
    np.testing.assert_array_equal(output.fan_energy.to_numpy(), changed)
    with SOURCE_CSV.open("rb") as original, tmp.open("rb") as result:
        assert original.readline() == result.readline()
        for a, b in zip(original, result, strict=True): assert a.rsplit(b",", 1)[0] == b.rsplit(b",", 1)[0]
    values = output[TARGETS].to_numpy()
    assert np.isfinite(values).all() and (values[:, 1:] >= 0).all()
    assert (values[:, 1:3] <= 60).all() and (values[:, 3] <= 30).all()
    assert np.equal(values[:, 1:] * 4, np.round(values[:, 1:] * 4)).all()
    if destination.exists():
        assert sha(destination) == sha(tmp), "Refusing to overwrite different output CSV"
        tmp.unlink()
    else: tmp.replace(destination)
    if predict_only: assert sha(destination) == sha(SUBMISSION)
    return destination


def selfcheck():
    """Small corruption/CSV tests: no LightGBM fit, inference, or real-file write."""
    global ROOT, OUT, MODEL, SUBMISSION, SOURCE_CSV
    previous = ROOT, OUT, MODEL, SUBMISSION, SOURCE_CSV
    try:
        with tempfile.TemporaryDirectory(prefix="fan75_capacity_selfcheck_") as tmp:
            ROOT = Path(tmp)
            OUT = ROOT / "output"
            OUT.mkdir()
            MODEL = OUT / "models"
            MODEL.mkdir()
            SUBMISSION = ROOT / "candidate.csv"
            SOURCE_CSV = ROOT / "prior.csv"
            SOURCE_CSV.write_bytes((",".join(COLUMNS)+"\n13,7.01e1,2.250000,0.0000,0\n10,70.000000000000000,0,1.2500,1\n11,69.500000,0.250000,0,30\n").encode())
            sample = pd.read_csv(SOURCE_CSV)
            (ROOT / "ntu-115-1-ml-learning-tech-reg-game").mkdir()
            sample.to_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv", index=False)
            test = pd.DataFrame({"id": [10, 11, 13]})
            old = np.array([1., 30., 0.])
            new = np.array([1.25, 29.75, .25])
            csv_with_preserved_fields(test, new, old, False, expected_rows=3)
            csv_with_preserved_fields(test, new, old, True, expected_rows=3)
            assert sha(SUBMISSION) == sha(OUT / "submission_replay.csv")
            manifest = {"fixture": "strict complete manifest"}
            write_json(MODEL / "manifest.json", manifest)
            for head in HEADS: (MODEL / filename(head)).write_text(f"model bytes for {head}\n")
            (MODEL / "support.json").write_text('{"support":true}\n')
            integrity = {"manifest_sha256": sha(MODEL / "manifest.json"),
                         "model_sha256": {filename(head): sha(MODEL / filename(head)) for head in HEADS},
                         "support_sha256": {"support.json": sha(MODEL / "support.json")}}
            write_json(MODEL / "model_integrity.json", integrity)
            strict_integrity(manifest)
            qpath = MODEL / "q0.5.txt"
            original = qpath.read_bytes()
            qpath.write_bytes(original + b"\n")
            try: strict_integrity(manifest)
            except AssertionError: pass
            else: raise AssertionError("Corrupt model was not rejected")
            qpath.write_bytes(original)
            (MODEL / "support.json").unlink()
            try: strict_integrity(manifest)
            except FileNotFoundError: pass
            else: raise AssertionError("Missing supporting artifact was not rejected")
    finally:
        ROOT, OUT, MODEL, SUBMISSION, SOURCE_CSV = previous
    result = {"raw_noncanonical_numeric_fields_preserved": True, "round_trip_other_targets_exact": True,
              "shuffled_test_ID_alignment": True, "independent_CSV_replay_bytes_equal": True,
              "strict_model_corruption_rejection": True, "missing_support_rejection": True,
              "no_model_fit_or_prediction": True}
    print(json.dumps(result, indent=2), flush=True)


def execute(predict_only=False):
    plan = read(OUT / "production_plan.json")
    verify(plan["source_sha256"])
    assert sha(OUT / "recipe.json") == sha(RESULT / "candidate_recipe.json")
    assert sha(OUT / "builder_source.py") == sha(Path(__file__))
    contract = acceptance_contract(plan)
    marker = OUT / "pipeline_contract.json"
    if predict_only and not marker.exists(): raise ValueError("Predict-only requires an existing complete pipeline")
    immutable_json(marker, contract)
    # Reject missing/corrupt bundles before allocating feature matrices.
    if predict_only:
        integrity = read(MODEL / "model_integrity.json")
        for name, value in integrity["model_sha256"].items(): assert sha(MODEL / name) == value
        for name, value in integrity["support_sha256"].items(): assert sha(MODEL / name) == value
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    expected = expected_manifest(plan["new_spec"], train, plan["feature_signature"])
    assert read(OLD_MODEL / "manifest.json") == expected_manifest(plan["old_spec"], train, plan["feature_signature"])
    np.testing.assert_array_equal(np.load(OLD_MODEL / "prediction_ids.npy"), test.id.to_numpy())
    p, q = np.load(OLD_MODEL / "probability.npy"), np.load(OLD_MODEL / "quantiles.npy")
    oldvalue = three_mass_median(p, q)
    np.testing.assert_array_equal(oldvalue, np.load(OLD_MODEL / "predictions.npy"))
    base_folder = V4 / "test/models/fan_energy" / BASE_KEY
    recipe = read(RESULT / "candidate_recipe.json")
    assert read(base_folder / "manifest.json") == expected_manifest(recipe["components"][BASE_KEY], train, plan["feature_signature"])
    np.testing.assert_array_equal(np.load(base_folder / "prediction_ids.npy"), test.id.to_numpy())
    base = np.load(base_folder / "predictions.npy")
    np.testing.assert_array_equal(base, mixture_median(np.load(base_folder / "probability.npy"), np.load(base_folder / "quantiles.npy"), [.1, .3, .5]))
    xv = load_features("test", "thermal")
    assert list(xv.columns) == plan["new_spec"]["features"] and test.index.equals(xv.index)
    if predict_only:
        strict_integrity(expected)
    else:
        if (MODEL / "model_integrity.json").exists(): strict_integrity(expected)
        else:
            xx = load_features("train", "thermal")
            assert list(xx.columns) == plan["new_spec"]["features"] and train.index.equals(xx.index)
            fit_one_head(plan, train, xx, xv, q)
            del xx
            immutable_json(MODEL / "manifest.json", expected)
            write_json(MODEL / "model_integrity.json", {"manifest_sha256": sha(MODEL / "manifest.json"),
                       "model_sha256": {filename(head): sha(MODEL / filename(head)) for head in HEADS},
                       "support_sha256": {name: sha(MODEL / name) for name in ["classifier_fit.json", "classifier_first_probability.npy"]}})
    newvalue = predict_heads(plan, test, xv, p, q)
    oldfan, newfan = processed(.25 * base + .75 * oldvalue), processed(.25 * base + .75 * newvalue)
    destination = csv_with_preserved_fields(test, newfan, oldfan, predict_only)
    verify(plan["source_sha256"])
    assert acceptance_contract(plan) == contract
    audit = {"status": "passed", "mode": "predict_only" if predict_only else "fit_one_classifier_head", "rows": len(test),
             "submission": str(destination.relative_to(ROOT)), "submission_sha256": sha(destination),
             "pipeline_contract_sha256": sha(marker), "recipe_sha256": sha(RESULT / "candidate_recipe.json"),
             "original_five_quantile_models_and_saved_arrays_preserved_exact": True,
             "protected_base_preserved_and_reconstructed_exact": True,
             "old_fan75_reconstructed_exact": True, "other_three_csv_fields_bytes_and_round_trip_values_exact": True,
             "sample_ID_order_exact": True, "finite_caps_quarter_grid": True,
             "classifier_fit": read(MODEL / "classifier_fit.json"), "new_model_sha256": read(MODEL / "model_integrity.json"),
             "test_accuracy_unknown": True}
    if predict_only: audit["independent_replay_CSV_byte_equal"] = True
    write_json(OUT / ("replay_audit.json" if predict_only else "fit_audit.json"), audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--fit", action="store_true")
    group.add_argument("--predict-only", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck: selfcheck()
    elif args.prepare_only: prepare()
    else: execute(predict_only=args.predict_only)
