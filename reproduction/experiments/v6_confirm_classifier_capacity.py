"""Fixed, head-specific capacity confirmation: one classifier per fold.

Never refits the original five interior quantiles or the base fan model.
Preparation hashes inputs only. Confirmation uses 241 fixed iterations and no
validation labels in model fitting; winter is a retrospective seasonal check.
"""
from __future__ import annotations
import argparse
import copy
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
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v6_distribution_blend as blend
from experiments import v6_fan75_q5_combo as sources
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import load_features, mixture_median

DEV = ROOT / "experiments/results/optimization_v6/fan_classifier_capacity"
OUT = DEV / "confirmation"
FAN75 = blend.OUT
OLD_KEY = sources.OLD_KEY
BASE_KEY = sources.BASE_KEY
NEW_KEY = "fan_energy__fan_three_mass_capacity241"
FOLDS = {"winter": 2, "march": 3, "may": 5, "july": 7, "august": 8}
FORWARD = ["march", "may", "july", "august"]
sha, ahash, save = blend.sha, blend.array_sha, blend.write_json


def read(path):
    return json.loads(Path(path).read_text())


def verify(mapping):
    for name, expected in mapping.items():
        assert sha(ROOT / name) == expected, f"Frozen source changed: {name}"


def save_exact(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Existing result differs: {path}"
    elif path.suffix == ".npy": np.save(path, value)
    else: save(path, value)


def development_gate():
    selection = read(DEV / "selection.json")
    assert selection["development_passed"] is True
    assert selection["plan_sha256"] == sha(DEV / "plan.json")
    values = []
    for fold in ["april", "september"]:
        result = read(DEV / fold / "metrics.json")
        delta = result["candidate"]["overall"]["mae"] - result["baseline"]["overall"]["mae"]
        assert delta == result["fan_mae_delta"] == selection["fan_deltas"][fold]
        values.append(delta)
        head = read(DEV / fold / "classifier.json")
        assert head == result["classifier"] and head["saved_reload_exact"]
        assert sha(DEV / fold / "classifier.txt") == head["sha256"]
    assert max(values) <= 0 and .2 * float(np.mean(values)) <= -.001
    assert .2 * float(np.mean(values)) == selection["mean_weighted_delta"]
    rounds = read(DEV / "september/classifier.json")["selected_rounds"]
    assert rounds == 241
    return rounds


def candidate_recipe(original, parameters, rounds):
    candidate = copy.deepcopy(original)
    old = original["components"][OLD_KEY]
    spec = copy.deepcopy(old)
    spec.update(kind="fan_three_mass_head_specific", source="optimization_v6/fan_classifier_capacity",
        classifier_parameters=copy.deepcopy(parameters), classifier_rounds_selected_on="september")
    spec["rounds"]["classifier"] = rounds
    assert spec["parameters"] == old["parameters"]
    candidate["components"][NEW_KEY] = spec
    del candidate["components"][OLD_KEY]
    for member in candidate["targets"]["fan_energy"]["members"]:
        if member["component"] == OLD_KEY: member["component"] = NEW_KEY
    candidate["description"] = "Unaccepted fixed241 capacity classifier with explicit head parameters; original quantiles and fan75 weights unchanged. Requires head-specific runner."
    return candidate


def prepare():
    rounds = development_gate()
    devplan = read(DEV / "plan.json")
    verify(devplan["source_sha256"])
    recipe = read(FAN75 / "candidate_recipe.json")
    assert recipe["targets"]["fan_energy"]["members"] == [
        {"component": BASE_KEY, "weight": .25}, {"component": OLD_KEY, "weight": .75}]
    old = recipe["components"][OLD_KEY]
    parameters = copy.deepcopy(devplan["classifier_parameters"])
    assert parameters["num_leaves"] == 127 and parameters["max_bin"] == 255
    assert parameters["objective"] == "multiclass" and parameters["num_class"] == 3
    assert devplan["features"] == old["features"] and devplan["categorical_features"] == old["categorical_features"]
    assert old["parameters"]["num_leaves"] == 63 and old["parameters"]["max_bin"] == 127
    candidate = candidate_recipe(recipe, parameters, rounds)
    paths = [Path(__file__), ROOT / "experiments/v6_fan75_q5_combo.py",
        ROOT / "experiments/v6_distribution_blend.py", ROOT / "experiments/hurdle.py",
        ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/v6_fan_classifier_capacity.py",
        DEV / "plan.json", DEV / "selection.json", FAN75 / "candidate_recipe.json",
        FAN75 / "confirmation/plan.json", FAN75 / "confirmation/acceptance.json",
        ROOT / "optimized/three_mass_candidate/pipeline_contract.json",
        ROOT / "experiments/cache/frozen_runner_cache_manifest.json"]
    for fold in ["april", "september"]:
        paths += [DEV / fold / name for name in ["classifier.txt", "classifier.json", "metrics.json", "probability.npy", "ids.npy"]]
    cache_paths = [ROOT / "experiments/cache" / name for name in
        ["train.pkl", "train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl"]]
    cache = {str(p.relative_to(ROOT)): sha(p) for p in cache_paths}
    production = read(ROOT / "optimized/three_mass_candidate/pipeline_contract.json")
    for name, value in cache.items(): assert production["inputs"][name] == value
    paths += cache_paths
    locations = {}
    for fold in FOLDS:
        base, mass = sources.old_locations(fold, recipe)
        locations[fold] = {"base": str(base.relative_to(ROOT)) if base else None, "mass": str(mass.relative_to(ROOT))}
        for directory in [base, mass]:
            if directory is not None: paths += [p for p in directory.iterdir() if p.is_file()]
        paths += [FAN75 / "confirmation" / fold / name for name in ["ids.npy", "candidate_fan.npy"]]
    legacy = ROOT / "experiments/results/hurdle/cold_transfer"
    paths += [legacy / name for name in ["cold_transfer_id.npy", "cold_transfer_prediction.npy",
        "cold_transfer_fan_energy_probability.npy", "cold_transfer_fan_energy_quantiles.npy", "configuration.json", "metrics.json"]]
    paths += sorted((legacy / "models/cold_transfer").glob("fan_energy_*.txt"))
    plan = {"hypothesis": "Confirm the selected larger multiclass boundary model with all five original interior quantiles and base fan unchanged.",
        "development_source": str(DEV.relative_to(ROOT)), "development_selection_sha256": sha(DEV / "selection.json"),
        "candidate_recipe_canonical_sha256": sources.digest(candidate),
        "fixed_classifier_rounds": rounds, "classifier_parameters": parameters,
        "features": old["features"], "categorical_features": old["categorical_features"],
        "old_spec": old, "base_spec": recipe["components"][BASE_KEY], "locations": locations,
        "head_specific": "Only classifier uses num_leaves127/max_bin255; original quantile parameters, counts, arrays and model bytes are unchanged. No generic shared-parameter helper may fit this spec.",
        "blend": {"base": .25, "three_mass": .75}, "postprocess": "Clip 0..30 then nearest .25 after mixing component medians",
        "folds": FOLDS, "forward_folds": FORWARD,
        "split": "Each forward fit is timestamps before the named month, evaluated only that month. Winter fits Apr1-Sep30 and evaluates February: retrospective seasonal holdout, not forward validation.",
        "winter_baseline_limit": "Preserve original saved raw April-selected-count hurdle base; three-mass quantile heads use fixed September counts. This is the same existing fan75 seasonal diagnostic.",
        "development_caveat": "Overall development passes, but September cold<50 fan MAE regresses approximately .0768 and unseen households .1051; April cold regresses .0090. Winter is evaluated first. Slice findings motivate the unchanged declared seasonal gate, not tuning.",
        "acceptance": {"mean_forward_fan_delta_lt": 0., "minimum_improving_forward_folds": 3,
            "maximum_each_forward_fan_delta_le": .01, "winter_fan_delta_le": .01},
        "no_confirmation_tuning": True, "no_june_or_test_scoring": True,
        "fit_labels": "Only observed fan labels in the fitting period; no valid_sets, early stopping, validation scheduler, or confirmation-dependent parameter/weight/count selection",
        "other_targets": "Fan-only comparison; indoor/cooling/heating artifacts never read for replacement or modified",
        "runtime": {"threads": 3, "maximum_training_processes": 1, "root_slot_release_required": True},
        "actual_cache_sha256": cache, "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
        "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    path = OUT / "plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert read(path) == plan, "Frozen confirmation plan changed"
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        save(path, plan)
        shutil.copy2(Path(__file__), OUT / "source.py")
    save_exact(OUT / "candidate_recipe.json", candidate)
    print(json.dumps({"prepared": str(path), "plan_sha256": sha(path), "source_sha256": sha(Path(__file__)), "no_training_or_confirmation_scoring": True}), flush=True)


def check_model(path, spec, head):
    model = lgb.Booster(model_file=str(path))
    assert model.feature_name() == spec["features"]
    if head == "classifier":
        assert model.params["objective"] == "multiclass" and model.num_model_per_iteration() == 3
        assert model.num_trees() == 3 * spec["rounds"][head]
    else:
        assert model.params["objective"] == "quantile" and model.params["alpha"] == float(head)
        assert model.num_trees() == spec["rounds"][head]
    del model


def old_arrays(fold, fit, valid, plan):
    mass_dir = ROOT / plan["locations"][fold]["mass"]
    signature = read(ROOT / "experiments/cache/frozen_runner_cache_manifest.json")
    mass, p, q = sources.component(mass_dir, plan["old_spec"], fit, valid, signature)
    for head in ["classifier", ".1", ".3", ".5", ".7", ".9"]:
        head = head if head == "classifier" else str(float(head))
        check_model(mass_dir / ("classifier.txt" if head == "classifier" else f"q{head}.txt"), plan["old_spec"], head)
    base_path = plan["locations"][fold]["base"]
    if base_path is None:
        legacy = ROOT / "experiments/results/hurdle/cold_transfer"
        np.testing.assert_array_equal(np.load(legacy / "cold_transfer_id.npy"), valid.id.to_numpy())
        base = np.load(legacy / "cold_transfer_prediction.npy")[:, 3]
        rebuilt = mixture_median(np.load(legacy / "cold_transfer_fan_energy_probability.npy"),
            np.load(legacy / "cold_transfer_fan_energy_quantiles.npy"), [.1, .3, .5])
        np.testing.assert_allclose(base, rebuilt, rtol=1e-7, atol=1e-5)
    else:
        base, _, _ = sources.component(ROOT / base_path, plan["base_spec"], fit, valid, signature)
    baseline = blend.processed(.25 * base + .75 * mass)
    np.testing.assert_array_equal(np.load(FAN75 / "confirmation" / fold / "ids.npy"), valid.id.to_numpy())
    np.testing.assert_array_equal(baseline, np.load(FAN75 / "confirmation" / fold / "candidate_fan.npy"))
    assert p.shape == (len(valid), 3) and q.shape == (len(valid), 5)
    return base, p, q, baseline


def states(y):
    assert np.isfinite(y).all() and ((y >= 0) & (y <= 30)).all()
    return np.where(y == 0, 0, np.where(y == 30, 2, 1)).astype(np.int32)


def train_head(fold, fit, valid, x, xv, plan, replay):
    observed = fit.fan_energy.notna().to_numpy()
    y = fit.loc[observed, "fan_energy"].to_numpy()
    labels = states(y)
    assert set(np.unique(labels)) == {0, 1, 2}
    contract = {"plan_sha256": sha(OUT / "plan.json"), "fold": fold,
        "fit_ids_sha256": ahash(fit.id.to_numpy()), "fit_labels_sha256": ahash(fit.fan_energy.to_numpy()),
        "observed_fit_ids_sha256": ahash(fit.loc[observed, "id"].to_numpy()),
        "observed_fit_labels_sha256": ahash(y), "fit_classes_sha256": ahash(labels),
        "evaluation_ids_sha256": ahash(valid.id.to_numpy()),
        "fit_timestamp_min": str(fit.timestamp.min()), "fit_timestamp_max": str(fit.timestamp.max()),
        "evaluation_timestamp_min": str(valid.timestamp.min()), "evaluation_timestamp_max": str(valid.timestamp.max()),
        "parameters": plan["classifier_parameters"], "features": plan["features"],
        "categorical_features": plan["categorical_features"], "rounds": plan["fixed_classifier_rounds"],
        "actual_cache_sha256": plan["actual_cache_sha256"], "validation_labels_used_for_training": False}
    directory = OUT / fold
    directory.mkdir(parents=True, exist_ok=True)
    model_path, record_path = directory / "classifier.txt", directory / "classifier.json"
    if record_path.exists():
        record = read(record_path)
        assert record["contract"] == contract and sha(model_path) == record["model_sha256"]
        model = lgb.Booster(model_file=str(model_path))
        prediction = model.predict(xv, num_threads=3)
        np.testing.assert_array_equal(prediction, np.load(directory / "probability.npy"))
    else:
        assert not replay, "Replay cannot train a missing model"
        assert not model_path.exists() and not (directory / "probability.npy").exists(), "Inspect partial output first"
        started = time.monotonic()
        print(f"{fold}: fitting only classifier241, {len(labels):,} observed labels", flush=True)
        dataset = lgb.Dataset(x.loc[observed], label=labels, categorical_feature=plan["categorical_features"])
        model = lgb.train(plan["classifier_parameters"], dataset, num_boost_round=plan["fixed_classifier_rounds"])
        prediction = model.predict(xv, num_threads=3)
        model.save_model(str(model_path))
        loaded = lgb.Booster(model_file=str(model_path))
        np.testing.assert_array_equal(prediction, loaded.predict(xv, num_threads=3))
        record = {"contract": contract, "model_sha256": sha(model_path), "saved_reload_exact": True,
            "iterations": loaded.current_iteration(), "trees": loaded.num_trees(), "seconds": time.monotonic() - started,
            "trained_heads": ["classifier"], "quantile_training_calls": 0,
            "class_counts": {str(i): int((labels == i).sum()) for i in range(3)}}
        save(record_path, record)
        np.save(directory / "probability.npy", prediction)
        del loaded, dataset
    assert model.feature_name() == plan["features"] and model.params["objective"] == "multiclass"
    assert model.current_iteration() == 241 and model.num_trees() == 723 and model.num_model_per_iteration() == 3
    assert prediction.shape == (len(valid), 3) and np.isfinite(prediction).all()
    np.testing.assert_allclose(prediction.sum(axis=1), 1, rtol=0, atol=1e-14)
    del model
    return prediction, record


def run(replay=False):
    plan = read(OUT / "plan.json")
    verify(plan["source_sha256"])
    assert sources.digest(read(OUT / "candidate_recipe.json")) == plan["candidate_recipe_canonical_sha256"]
    assert development_gate() == plan["fixed_classifier_rounds"]
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    features = load_features("train", "thermal")
    assert raw.timestamp.dt.year.eq(2017).all()
    assert features.index.equals(raw.index) and list(features.columns) == plan["features"]
    reports = {}
    for fold, month in FOLDS.items():
        fm = raw.timestamp.dt.month.ge(4) if fold == "winter" else raw.timestamp.dt.month.lt(month)
        vm = raw.timestamp.dt.month.eq(month)
        assert not (fm & vm).any()
        fit, valid = [raw.loc[mask].reset_index(drop=True) for mask in [fm, vm]]
        assert fit.id.is_unique and valid.id.is_unique and not fit.id.isin(valid.id).any()
        if fold == "winter": assert fit.timestamp.dt.month.between(4, 9).all()
        else: assert fit.timestamp.max() < valid.timestamp.min()
        base, old_p, q, baseline = old_arrays(fold, fit, valid, plan)
        x, xv = [features.loc[mask].reset_index(drop=True) for mask in [fm, vm]]
        p, record = train_head(fold, fit, valid, x, xv, plan, replay)
        component = three_mass_median(p, q)
        candidate = blend.processed(.25 * base + .75 * component)
        masks = sources.slices(fit, valid)
        masks["known_household"] = valid.household_id.isin(fit.household_id).to_numpy()
        y = valid.fan_energy.to_numpy(dtype=float)
        a, b = [blend.score_slices(y, value, masks) for value in [baseline, candidate]]
        delta = b["overall"]["mae"] - a["overall"]["mae"]
        result = {"fold": fold, "baseline": a, "candidate": b, "fan_delta": delta, "weighted_delta": .2 * delta,
            "id_sha256": ahash(valid.id.to_numpy()), "classifier": record,
            "original_quantiles_sha256": ahash(q), "base_fan_sha256": ahash(base),
            "fan75_baseline_exact": True, "all_original_quantiles_and_base_unchanged": True,
            "scope": "fan only; other three targets unchanged by construction",
            "winter_is_retrospective": fold == "winter",
            "bootstrap": blend.bootstrap(valid, baseline, candidate, seed=20261011, repetitions=2000)}
        directory = OUT / fold
        for name, value in [("ids", valid.id.to_numpy()), ("probability", p), ("quantiles", q),
                            ("component", component), ("baseline_fan", baseline), ("candidate_fan", candidate)]:
            save_exact(directory / f"{name}.npy", value)
        save_exact(directory / "metrics.json", result)
        reports[fold] = result
        print(json.dumps({"fold": fold, "fan_delta": delta, "weighted_delta": .2 * delta,
            "baseline": a["overall"]["mae"], "candidate": b["overall"]["mae"]}), flush=True)
        del x, xv, fit, valid, p, q, candidate, component, base, old_p
        gc.collect()
    forward = [reports[f]["fan_delta"] for f in FORWARD]
    gates = {"mean_forward_lt0": float(np.mean(forward)) < 0,
        "at_least3of4_forward_improve": sum(d < 0 for d in forward) >= 3,
        "each_forward_le_point01": all(d <= .01 for d in forward),
        "winter_le_point01": reports["winter"]["fan_delta"] <= .01}
    verify(plan["source_sha256"])
    acceptance = {"passed": all(gates.values()), "gates": gates, "deltas": {f: r["fan_delta"] for f, r in reports.items()},
        "mean_forward_delta": float(np.mean(forward)), "plan_sha256": sha(OUT / "plan.json"),
        "candidate_recipe_sha256": sha(OUT / "candidate_recipe.json"),
        "classifier_rounds": 241, "unchanged_quantile_heads": ["0.1", "0.3", "0.5", "0.7", "0.9"],
        "metrics_sha256": {f: sha(OUT / f / "metrics.json") for f in FOLDS},
        "source_hashes_unchanged": True, "no_confirmation_retuning": True, "no_public_score_selection": True}
    save_exact(OUT / "acceptance.json", acceptance)
    print(json.dumps(acceptance, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.prepare: prepare()
    else: run(replay=args.replay)
