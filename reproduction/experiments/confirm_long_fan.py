"""Confirm an isolated, pre-frozen longer thermal fan model without retuning.

Forward folds fit only its changed quantile models. Winter compares September
stopping counts on the same warm-only fit, using exact boosting prefixes for
the shorter model and the existing April-count base-fan winter predictions.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import gc
import hashlib
import json
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_optimized as runner

OLD_KEY = "fan_energy__hurdle_thermal"
NEW_KEY = "fan_energy__hurdle_thermal_long"
OLD_ROUNDS = {"classifier": 600, "0.1": 456, "0.3": 1000, "0.5": 999}
NEW_ROUNDS = {"classifier": 600, "0.1": 456, "0.3": 1782, "0.5": 2000}


def save(path, value):
    runner.core.save_json(path, value)


def hash_paths(paths):
    return {str(p.relative_to(ROOT)): runner.file_digest(p) for p in paths}


def expected_manifest(spec, fit, signature):
    return {"spec": spec,
            "fit_ids_sha256": hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest(),
            "fit_labels_sha256": hashlib.sha256(fit.fan_energy.to_numpy().tobytes()).hexdigest(),
            "lightgbm": lgb.__version__, "feature_signature": signature}


def freeze(base, recipe_path, output):
    old = base["components"][OLD_KEY]
    assert old["rounds"] == OLD_ROUNDS
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text())
        assert recipe["components"][NEW_KEY]["rounds"] == NEW_ROUNDS
    else:
        new = runner.freeze_component("hurdle/thermal_long", "fan_energy", "september")
        assert new["rounds"] == NEW_ROUNDS
        for key in old.keys() - {"source", "rounds"}:
            assert new[key] == old[key], key
        source = ROOT / "experiments/results/hurdle/thermal_long"
        paths = [source / "metrics.json", source / "configuration.json"]
        counts = {}
        for key in NEW_ROUNDS:
            path = source / "models/september" / ("fan_energy_classifier.txt" if key == "classifier" else f"fan_energy_q{key}.txt")
            model = lgb.Booster(model_file=str(path))
            assert model.feature_name() == new["features"]
            assert model.num_trees() == NEW_ROUNDS[key]
            counts[key] = model.num_trees()
            paths.append(path)
        recipe = copy.deepcopy(base)
        recipe["description"] = "Isolated frozen v3 fan extension; base fan weight, all other targets, NN, caps and rounding unchanged."
        recipe["components"].pop(OLD_KEY)
        recipe["components"][NEW_KEY] = new
        members = recipe["targets"]["fan_energy"]["members"]
        assert members == [{"component": "fan_energy__hurdle_base", "weight": .5}, {"component": OLD_KEY, "weight": .5}]
        members[1]["component"] = NEW_KEY
        recipe_path.parent.mkdir(parents=True, exist_ok=True)
        save(recipe_path, recipe)
        save(output / "freeze_provenance.json", {
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "base_recipe_sha256": runner.digest(base), "frozen_recipe_sha256": runner.digest(recipe),
            "source_file_sha256": hash_paths(paths), "verified_model_tree_counts": counts,
            "no_confirmation_fold_labels_used_for_recipe_selection": True})
    normalized = copy.deepcopy(recipe)
    normalized["description"] = base["description"]
    normalized["components"].pop(NEW_KEY)
    normalized["components"][OLD_KEY] = old
    normalized["targets"]["fan_energy"]["members"][1]["component"] = OLD_KEY
    assert normalized == base
    return recipe


def fit_component(spec, fit, valid, x, xv, destination, signature, threads, reuse=None, reuse_spec=None):
    """Fit fixed counts; exact unchanged per-model artifacts may be copied."""
    destination.mkdir(parents=True, exist_ok=True)
    manifest = expected_manifest(spec, fit, signature)
    manifest_path = destination / "manifest.json"
    compatible = manifest_path.exists() and json.loads(manifest_path.read_text()) == manifest
    if not compatible:
        manifest_path.unlink(missing_ok=True)
    if reuse is not None:
        assert json.loads((reuse / "manifest.json").read_text()) == expected_manifest(reuse_spec, fit, signature)
        for key in spec.keys() - {"source", "rounds"}:
            assert spec[key] == reuse_spec[key], key
        np.testing.assert_array_equal(valid.id.to_numpy(), np.load(reuse / "prediction_ids.npy"))
    observed = fit.fan_energy.notna().to_numpy()
    positive = observed & fit.fan_energy.gt(0).to_numpy()
    xx, xp = x.loc[:, spec["features"]], xv.loc[:, spec["features"]]
    parameters = dict(spec["parameters"], num_threads=threads)
    copied, trained, outputs = {}, [], {}
    for key in ["classifier", *map(str, spec["levels"])]:
        filename = "classifier.txt" if key == "classifier" else f"q{key}.txt"
        path = destination / filename
        if compatible and path.exists():
            model = lgb.Booster(model_file=str(path))
        elif reuse is not None and spec["rounds"][key] == reuse_spec["rounds"][key]:
            original = reuse / filename
            model = lgb.Booster(model_file=str(original))
            assert model.num_trees() == spec["rounds"][key]
            assert model.feature_name() == spec["features"]
            shutil.copy2(original, path)
            copied[key] = {"source": str(original.relative_to(ROOT)), "sha256": runner.file_digest(original)}
        else:
            runner.core.log(f"Fixed fan {destination.parent.parent.name}/{key}: {spec['rounds'][key]} rounds")
            take = observed if key == "classifier" else positive
            labels = fit.loc[take, "fan_energy"].gt(0).astype(int) if key == "classifier" else fit.loc[take, "fan_energy"]
            par = dict(parameters, objective="binary") if key == "classifier" else dict(parameters, objective="quantile", alpha=float(key))
            ds = lgb.Dataset(xx.loc[take], label=labels, categorical_feature=spec["categorical_features"])
            model = lgb.train(par, ds, num_boost_round=spec["rounds"][key])
            model.save_model(str(path))
            trained.append(key)
            del ds
        assert model.num_trees() == spec["rounds"][key]
        outputs[key] = model.predict(xp, num_threads=threads)
        del model
        gc.collect()
    probability = outputs["classifier"]
    quantiles = np.column_stack([outputs[str(alpha)] for alpha in spec["levels"]])
    prediction = runner.mixture_median(probability, quantiles, spec["levels"])
    assert np.isfinite(prediction).all()
    np.save(destination / "probability.npy", probability)
    np.save(destination / "quantiles.npy", quantiles)
    np.save(destination / "predictions.npy", prediction)
    np.save(destination / "prediction_ids.npy", valid.id.to_numpy())
    save(manifest_path, manifest)
    save(destination / "fit_provenance.json", {"copied_exact_models": copied, "newly_trained_models": trained,
         "threads": threads, "frozen_rounds": spec["rounds"], "validation_labels_used_for_fit": False,
         "model_file_sha256": hash_paths([destination / "classifier.txt", *[destination / f"q{a}.txt" for a in spec["levels"]]])})
    return prediction


def forward(fold, raw, x, signature, base, recipe, args):
    start, end = (pd.Timestamp(s, tz="UTC") for s in runner.FOLDS[fold])
    train_mask, valid_mask = raw.timestamp.lt(start), raw.timestamp.ge(start) & raw.timestamp.lt(end)
    fit, xx = (frame.loc[train_mask].reset_index(drop=True) for frame in [raw, x])
    valid, xv = (frame.loc[valid_mask].reset_index(drop=True) for frame in [raw, x])
    ids = valid.id.to_numpy()
    tree_dir, reference_dir = ROOT / "optimized/frozen_v2" / fold, ROOT / "optimized/frozen_v3" / fold
    neural_dir = ROOT / "experiments/results/neural/frozen_v1"
    old_dir = tree_dir / "models/fan_energy" / OLD_KEY
    base_dir = tree_dir / "models/fan_energy/fan_energy__hurdle_base"
    for path in [tree_dir / "ids.npy", reference_dir / "ids.npy", neural_dir / f"{fold}_ids.npy", base_dir / "prediction_ids.npy"]:
        np.testing.assert_array_equal(ids, np.load(path))
    assert all(json.loads((tree_dir / "recipe.json").read_text())[k] == base[k] for k in ["components", "targets"])
    assert json.loads((neural_dir / fold / "spec.json").read_text()) == base["neural"]["spec"]
    tree = np.load(tree_dir / "predictions.npy").copy()
    neural = np.load(neural_dir / f"{fold}_predictions.npy")
    reference = np.load(reference_dir / "predictions.npy")
    np.testing.assert_array_equal(runner.finalize_prediction(tree, base, neural), reference)
    base_fan = np.load(base_dir / "predictions.npy")
    old_fan = np.load(old_dir / "predictions.npy")
    np.testing.assert_array_equal(tree[:, 3], (.5 * base_fan + .5 * old_fan).clip(0, 30))
    destination = args.output_dir / fold
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "recipe.json", recipe)
    spec = recipe["components"][NEW_KEY]
    new_fan = fit_component(spec, fit, valid, xx, xv, destination / "models/fan_energy" / NEW_KEY,
                            signature, args.threads, old_dir, base["components"][OLD_KEY])
    # Establish prefix equivalence on forward folds where independently fitted
    # old quantile outputs already exist, before using prefixes in winter.
    component_dir = destination / "models/fan_energy" / NEW_KEY
    old_quantiles = np.load(old_dir / "quantiles.npy")
    prefix_differences = {}
    for j, alpha in enumerate(spec["levels"]):
        model = lgb.Booster(model_file=str(component_dir / f"q{alpha}.txt"))
        prefix = model.predict(xv.loc[:, spec["features"]], num_iteration=OLD_ROUNDS[str(alpha)], num_threads=args.threads)
        prefix_differences[str(alpha)] = float(np.max(np.abs(prefix-old_quantiles[:, j])))
        np.testing.assert_allclose(prefix, old_quantiles[:, j], rtol=0, atol=1e-10)
    prefix_differences["classifier"] = float(np.max(np.abs(np.load(component_dir / "probability.npy")-np.load(old_dir / "probability.npy"))))
    assert prefix_differences["classifier"] <= 1e-10
    tree[:, 3] = (.5 * base_fan + .5 * new_fan).clip(0, 30)
    prediction = runner.finalize_prediction(tree, recipe, neural)
    np.testing.assert_array_equal(prediction[:, :3], reference[:, :3])
    np.save(destination / "predictions.npy", prediction)
    np.save(destination / "ids.npy", ids)
    seen = valid.household_id.isin(fit.household_id.unique())
    masks = {"overall": np.ones(len(valid), bool), "seen": seen,
             "new_households": ~seen, "cold": valid.Outdoor_Temperature.lt(50)}
    report = {"recipe_sha256": runner.digest(recipe), "fixed_rounds_no_validation_selection": True,
              "only_component_replaced": NEW_KEY, "frozen_rounds": spec["rounds"],
              "total_rows": len(valid), "observed_fan_rows": int(valid.fan_energy.notna().sum()),
              "all_ids_verified": True, "unmodified_targets_bitwise_preserved": True,
              "reference_reassembled_bitwise": True, "old_quantile_prefix_max_absolute_differences": prefix_differences,
              "old_quantile_prefix_absolute_tolerance": 1e-10, "slices": {}}
    for name, mask in masks.items():
        old_score, new_score = runner.core.score(valid, reference, mask), runner.core.score(valid, prediction, mask)
        report["slices"][name] = {"reference_v3": old_score, "candidate": new_score,
                                  "weighted_delta": new_score["weighted_mae"] - old_score["weighted_mae"]}
    report["source_prediction_sha256"] = hash_paths([tree_dir / "predictions.npy", base_dir / "predictions.npy",
        old_dir / "predictions.npy", neural_dir / f"{fold}_predictions.npy", reference_dir / "predictions.npy"])
    report["prediction_sha256"] = runner.file_digest(destination / "predictions.npy")
    save(destination / "metrics.json", report)
    runner.core.log(f"{fold} fixed fan confirmation: {report['slices']['overall']}")


def winter(raw, x, signature, base, recipe, args):
    train_mask = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
    valid_mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    valid_mask &= raw.household_id.isin(raw.loc[train_mask, "household_id"].unique())
    fit, xx = (frame.loc[train_mask].reset_index(drop=True) for frame in [raw, x])
    valid, xv = (frame.loc[valid_mask].reset_index(drop=True) for frame in [raw, x])
    ids = valid.id.to_numpy()
    reference_ids = pd.read_csv(ROOT / "experiments/results/cold_transfer/february_rows.csv.gz").id.to_numpy()
    np.testing.assert_array_equal(ids, reference_ids)
    base_dir = ROOT / "experiments/results/hurdle/cold_transfer"
    np.testing.assert_array_equal(ids, np.load(base_dir / "cold_transfer_id.npy"))
    base_fan = np.load(base_dir / "cold_transfer_prediction.npy")[:, 3]
    base_counts = json.loads((base_dir / "metrics.json").read_text())["cold_transfer"]["rounds"]["fan_energy"]
    destination = args.output_dir / "winter"
    destination.mkdir(parents=True, exist_ok=True)
    long_dir, old_dir = destination / "models/thermal_long", destination / "models/thermal_original"
    new_spec, old_spec = recipe["components"][NEW_KEY], base["components"][OLD_KEY]
    new = fit_component(new_spec, fit, valid, xx, xv, long_dir, signature, args.threads)
    old_dir.mkdir(parents=True, exist_ok=True)
    old_quantiles, xp = [], xv.loc[:, old_spec["features"]]
    probability = np.load(long_dir / "probability.npy")
    shutil.copy2(long_dir / "classifier.txt", old_dir / "classifier.txt")
    for alpha in old_spec["levels"]:
        key = str(alpha)
        model = lgb.Booster(model_file=str(long_dir / f"q{key}.txt"))
        old_quantiles.append(model.predict(xp, num_iteration=old_spec["rounds"][key], num_threads=args.threads))
        model.save_model(str(old_dir / f"q{key}.txt"), num_iteration=old_spec["rounds"][key])
    old_quantiles = np.column_stack(old_quantiles)
    old = runner.mixture_median(probability, old_quantiles, old_spec["levels"])
    np.testing.assert_array_equal(old_quantiles[:, 0], np.load(long_dir / "quantiles.npy")[:, 0])
    np.save(old_dir / "probability.npy", probability)
    np.save(old_dir / "quantiles.npy", old_quantiles)
    np.save(old_dir / "predictions.npy", old)
    np.save(old_dir / "prediction_ids.npy", ids)
    save(old_dir / "manifest.json", expected_manifest(old_spec, fit, signature))
    save(old_dir / "fit_provenance.json", {"method": "Exact deterministic fixed-learning-rate boosting prefixes of long model; identical fit/features/parameters; no early stopping",
         "frozen_rounds": old_spec["rounds"], "source_model_sha256": hash_paths([long_dir / "classifier.txt", *[long_dir / f"q{a}.txt" for a in old_spec["levels"]]])})
    variants = {"thermal_original_raw": old, "thermal_long_raw": new}
    for name, component in [("original", old), ("long", new)]:
        mixed = (.5 * base_fan + .5 * component).clip(0, 30)
        variants[f"ensemble_{name}_capped"] = mixed
        variants[f"ensemble_{name}_rounded"] = np.round(mixed / recipe["energy_quantum"]) * recipe["energy_quantum"]
    y = valid.fan_energy.to_numpy()
    masks = {"overall": np.isfinite(y), "outdoor_lt_50": np.isfinite(y) & valid.Outdoor_Temperature.lt(50).to_numpy(),
             "outdoor_le_30": np.isfinite(y) & valid.Outdoor_Temperature.le(30).to_numpy()}
    report = {"interpretation": "Retrospective warm-to-winter fan stress check. Thermal variants use frozen September final counts; shared base-fan component retains its previously frozen April counts. No tuning on February.",
              "thermal_original_rounds": OLD_ROUNDS, "thermal_long_rounds": NEW_ROUNDS, "shared_base_fan_april_rounds": base_counts,
              "shared_base_fan_weight": .5, "thermal_fan_weight": .5, "nn_fan_weight": 0,
              "cap": 30, "energy_quantum": recipe["energy_quantum"], "fit_rows": len(fit), "total_rows": len(valid),
              "all_ids_verified": True, "source_prediction_sha256": hash_paths([base_dir / "cold_transfer_prediction.npy", base_dir / "cold_transfer_id.npy"]),
              "scores": {}}
    for name, prediction in variants.items():
        assert np.isfinite(prediction).all()
        np.save(destination / f"{name}.npy", prediction)
        report["scores"][name] = {slice_name: {"rows": int(mask.sum()), "fan_mae": float(np.abs(prediction[mask] - y[mask]).mean())}
                                 for slice_name, mask in masks.items()}
    np.save(destination / "ids.npy", ids)
    save(destination / "recipe.json", recipe)
    save(destination / "metrics.json", report)
    runner.core.log(f"Winter fixed fan confirmation: {report['scores']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3.json")
    parser.add_argument("--recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3_long_fan.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/long_confirmation_fan")
    parser.add_argument("--folds", nargs="+", choices=["march", "august", "winter"], default=["march", "august", "winter"])
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3: parser.error("Use 1–3 threads for this isolated confirmation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads(args.base_recipe.read_text())
    recipe = freeze(base, args.recipe, args.output_dir)
    signature = runner.checked_cache()
    sources = [ROOT / name for name in ["experiments/confirm_long_fan.py", "train_optimized.py", "experiments/hurdle.py", "train_hvac.py"]]
    provenance = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started", "folds": args.folds,
                  "recipe_sha256": runner.digest(recipe), "base_recipe_sha256": runner.digest(base), "feature_signature": signature,
                  "threads": args.threads, "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__},
                  "source_file_sha256": hash_paths(sources)}
    save(args.output_dir / "run.json", provenance)
    snapshot = args.output_dir / "source_snapshots" / runner.digest(provenance["source_file_sha256"])[:12]
    for source in sources:
        destination = snapshot / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    x = runner.load_features("train", "thermal")
    for fold in args.folds:
        if fold == "winter": winter(raw, x, signature, base, recipe, args)
        else: forward(fold, raw, x, signature, base, recipe, args)
    assert runner.digest(json.loads(args.base_recipe.read_text())) == runner.digest(base)
    provenance.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    save(args.output_dir / "run.json", provenance)


if __name__ == "__main__":
    main()
