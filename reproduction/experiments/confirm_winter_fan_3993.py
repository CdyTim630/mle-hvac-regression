"""One pre-frozen winter q0.5=3993 fit, with exact 2000/999 prefixes.

The previous 2000-count confirmation was stopped after saving its first three
winter heads. Those artifacts are immutable inputs; no February labels choose
weights, counts, features, or learning rates.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import gc
import json
import shutil
import sys
import platform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_optimized as runner
from experiments.confirm_long_fan import expected_manifest, hash_paths, OLD_KEY, NEW_KEY, OLD_ROUNDS, NEW_ROUNDS
from experiments.winter_indoor_check import split_data

FINAL_KEY = "fan_energy__hurdle_thermal_q50_3993"
RECIPE = ROOT / "experiments/recipes/frozen_v3_fan_q50_3993.json"
OUTPUT = ROOT / "optimized/fan_q50_3993_winter"
PREVIOUS = ROOT / "optimized/long_confirmation_fan"


def freeze():
    previous_path = ROOT / "experiments/recipes/frozen_v3_long_fan.json"
    previous = json.loads(previous_path.read_text())
    source = ROOT / "experiments/results/hurdle/thermal_fan_q50_4000"
    old_spec = previous["components"][NEW_KEY]
    assert old_spec["rounds"] == NEW_ROUNDS
    spec = runner.freeze_component("hurdle/thermal_fan_q50_4000", "fan_energy", "september")
    assert spec["rounds"] == {**NEW_ROUNDS, "0.5": 3993}
    for key in old_spec.keys() - {"source", "rounds"}:
        assert spec[key] == old_spec[key], key
    model_path = source / "fan_energy_q0.5.txt"
    model = lgb.Booster(model_file=str(model_path))
    assert model.num_trees() == 3993 and model.feature_name() == spec["features"]
    recipe = copy.deepcopy(previous)
    recipe["description"] = "Isolated frozen v3 fan q0.5=3993 extension; other fan heads, base-fan weight, other targets, NN, caps and rounding unchanged."
    recipe["components"].pop(NEW_KEY)
    recipe["components"][FINAL_KEY] = spec
    recipe["targets"]["fan_energy"]["members"][1]["component"] = FINAL_KEY
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if RECIPE.exists():
        assert json.loads(RECIPE.read_text()) == recipe
    else:
        runner.core.save_json(RECIPE, recipe)
        runner.core.save_json(OUTPUT / "freeze_provenance.json", {
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
            "recipe_sha256": runner.digest(recipe), "previous_recipe_sha256": runner.digest(previous),
            "source_file_sha256": hash_paths([previous_path, source / "metrics.json", source / "configuration.json", source / "fit.json", model_path]),
            "frozen_before_winter_scores": True, "source_q05_verified_trees": model.num_trees()})
    return previous, recipe


def persist_variant(name, spec, fit, valid, signature, models, xp, probabilities, output, threads):
    output.mkdir(parents=True, exist_ok=True)
    quantiles, audits = [], {}
    classifier_path = output / "classifier.txt"
    if classifier_path.resolve() != models["classifier"].resolve():
        shutil.copy2(models["classifier"], classifier_path)
    for alpha in spec["levels"]:
        key, count = str(alpha), spec["rounds"][str(alpha)]
        model = lgb.Booster(model_file=str(models[key]))
        assert model.num_trees() >= count and model.feature_name() == spec["features"]
        prediction = model.predict(xp, num_iteration=count, num_threads=threads)
        target_path = output / f"q{key}.txt"
        if target_path.resolve() != models[key].resolve():
            if model.num_trees() == count:
                shutil.copy2(models[key], target_path)
            else:
                model.save_model(str(target_path), num_iteration=count)
        restored = lgb.Booster(model_file=str(target_path))
        assert restored.num_trees() == count
        replay = restored.predict(xp, num_threads=threads)
        difference = float(np.max(np.abs(prediction - replay)))
        assert difference == 0
        audits[key] = {"count": count, "saved_prefix_reload_max_absolute_difference": difference}
        quantiles.append(prediction)
    quantiles = np.column_stack(quantiles)
    prediction = runner.mixture_median(probabilities, quantiles, spec["levels"])
    np.save(output / "probability.npy", probabilities)
    np.save(output / "quantiles.npy", quantiles)
    np.save(output / "predictions.npy", prediction)
    np.save(output / "prediction_ids.npy", valid.id.to_numpy())
    manifest = expected_manifest(spec, fit, signature)
    if (output / "manifest.json").exists():
        assert json.loads((output / "manifest.json").read_text()) == manifest
    else:
        runner.core.save_json(output / "manifest.json", manifest)
    runner.core.save_json(output / "prefix_provenance.json", {
        "variant": name, "method": "Shared exact classifier and fixed-learning-rate boosting prefixes on identical fit rows/features/parameters; no validation selection",
        "prefix_reload_audits": audits, "source_model_sha256": hash_paths(list(models.values())),
        "saved_model_sha256": hash_paths([classifier_path, *[output / f"q{a}.txt" for a in spec["levels"]]])})
    return prediction, quantiles, audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3: parser.error("Use 1–3 threads")
    previous, recipe = freeze()
    assert recipe["energy_quantum"] == .25 and recipe["targets"]["fan_energy"]["cap"] == 30
    assert recipe["neural"]["weights"][3] == 0
    assert [m["weight"] for m in recipe["targets"]["fan_energy"]["members"]] == [.5, .5]
    if args.freeze_only:
        print(f"Frozen {RECIPE}; key={FINAL_KEY}; sha256={runner.digest(recipe)}", flush=True)
        return
    fit, valid, x, xv, signature = split_data()
    spec = recipe["components"][FINAL_KEY]
    partial = PREVIOUS / "winter/models/thermal_long"
    prior_run = json.loads((PREVIOUS / "run.json").read_text())
    assert prior_run["feature_signature"] == signature
    assert prior_run["recipe_sha256"] == runner.digest(previous)
    assert prior_run["source_file_sha256"]["experiments/confirm_long_fan.py"] == runner.file_digest(ROOT / "experiments/confirm_long_fan.py")
    source_models = {"classifier": partial / "classifier.txt", "0.1": partial / "q0.1.txt", "0.3": partial / "q0.3.txt"}
    for key, path in source_models.items():
        model = lgb.Booster(model_file=str(path))
        assert model.num_trees() == spec["rounds"][key] and model.feature_name() == spec["features"]
    source_files = [ROOT / "experiments/confirm_winter_fan_3993.py", ROOT / "experiments/confirm_long_fan.py",
                    ROOT / "train_optimized.py", ROOT / "experiments/winter_indoor_check.py", ROOT / "experiments/hurdle.py"]
    run = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started", "threads": args.threads,
           "recipe_sha256": runner.digest(recipe), "feature_signature": signature,
           "source_file_sha256": hash_paths(source_files), "reused_head_sha256": hash_paths(list(source_models.values())),
           "prior_interrupted_run_sha256": runner.file_digest(PREVIOUS / "run.json"),
           "interruption_reason": "Parent approved the already selected September q0.5=3993 candidate before winter scores. The 2000-count process was stopped after q0.3=1782 saved to avoid a duplicate q0.5 fit. Its unchanged source snapshot, recipe and completed forward results are preserved.",
           "fit_rows": len(fit), "evaluation_rows": len(valid), "fit_manifest": expected_manifest(spec, fit, signature),
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__}}
    runner.core.save_json(OUTPUT / "run.json", run)
    snapshot = OUTPUT / "source_snapshots" / runner.digest(run["source_file_sha256"])[:12]
    for path in source_files:
        dest = snapshot / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
    destination = OUTPUT / "models/thermal_q50_3993"
    destination.mkdir(parents=True, exist_ok=True)
    for key, path in source_models.items():
        name = "classifier.txt" if key == "classifier" else f"q{key}.txt"
        shutil.copy2(path, destination / name)
    q50_path = destination / "q0.5.txt"
    positive = fit.fan_energy.notna() & fit.fan_energy.gt(0)
    parameters = dict(spec["parameters"], num_threads=args.threads, objective="quantile", alpha=.5)
    runner.core.log(f"Winter fan q0.5 only: fixed3993, {int(positive.sum()):,} positive rows; other heads reused exactly")
    ds = lgb.Dataset(x.loc[positive, spec["features"]], label=fit.loc[positive, "fan_energy"], categorical_feature=spec["categorical_features"])
    model = lgb.train(parameters, ds, num_boost_round=3993)
    assert model.num_trees() == 3993
    model.save_model(str(q50_path))
    del ds, model
    gc.collect()
    source_models["0.5"] = q50_path
    xp = xv.loc[:, spec["features"]]
    probability = lgb.Booster(model_file=str(source_models["classifier"])).predict(xp, num_threads=args.threads)
    original = json.loads((ROOT / "experiments/recipes/frozen_v3.json").read_text())
    specifications = {"original": original["components"][OLD_KEY], "long2000": previous["components"][NEW_KEY], "q50_3993": spec}
    output_dirs = {"original": PREVIOUS / "winter/models/thermal_original", "long2000": partial, "q50_3993": destination}
    components, quantiles, audits = {}, {}, {}
    for name, item in specifications.items():
        components[name], quantiles[name], audits[name] = persist_variant(name, item, fit, valid, signature,
                    source_models, xp, probability, output_dirs[name], args.threads)
    # Same first three heads for long2000 vs3993; original differs in q0.3 too.
    np.testing.assert_array_equal(quantiles["long2000"][:, :2], quantiles["q50_3993"][:, :2])
    np.testing.assert_array_equal(quantiles["original"][:, 0], quantiles["q50_3993"][:, 0])
    base_dir = ROOT / "experiments/results/hurdle/cold_transfer"
    np.testing.assert_array_equal(valid.id.to_numpy(), np.load(base_dir / "cold_transfer_id.npy"))
    base_fan = np.load(base_dir / "cold_transfer_prediction.npy")[:, 3]
    base_counts = json.loads((base_dir / "metrics.json").read_text())["cold_transfer"]["rounds"]["fan_energy"]
    y = valid.fan_energy.to_numpy()
    masks = {"overall": np.isfinite(y), "outdoor_lt_50": np.isfinite(y) & valid.Outdoor_Temperature.lt(50).to_numpy(),
             "outdoor_le_30": np.isfinite(y) & valid.Outdoor_Temperature.le(30).to_numpy()}
    scores = {}
    for name, component in components.items():
        mixed = (.5 * base_fan + .5 * component).clip(0, 30)
        variants = {"thermal_raw": component, "mixture_capped": mixed, "mixture_rounded": np.round(mixed / .25) * .25}
        scores[name] = {}
        for variant, prediction in variants.items():
            assert np.isfinite(prediction).all()
            np.save(OUTPUT / f"{name}_{variant}.npy", prediction)
            scores[name][variant] = {label: {"rows": int(take.sum()), "fan_mae": float(np.abs(prediction[take]-y[take]).mean())}
                                     for label, take in masks.items()}
    report = {"interpretation": "Retrospective warm-to-winter stress only. All three thermal count recipes fixed before reading winter errors. Shared base-fan component uses prior April counts, not September counts. No February-based tuning.",
              "fit_start": str(fit.timestamp.min()), "fit_end": str(fit.timestamp.max()), "fit_rows": len(fit), "evaluation_rows": len(valid),
              "thermal_rounds": {name: item["rounds"] for name, item in specifications.items()},
              "shared_base_fan_april_rounds": base_counts, "shared_base_weight": .5, "thermal_weight": .5,
              "nn_fan_weight": recipe["neural"]["weights"][3], "cap": 30, "energy_quantum": .25,
              "all_ids_verified": True, "prefix_reload_audits": audits, "long2000_vs3993_shared_q01_q03_exact": True,
              "original_q03_prefix_previously_verified_on_march_and_august_max_difference": 0.0,
              "source_base_prediction_sha256": hash_paths([base_dir / "cold_transfer_prediction.npy", base_dir / "cold_transfer_id.npy"]), "scores": scores}
    np.save(OUTPUT / "ids.npy", valid.id.to_numpy())
    runner.core.save_json(OUTPUT / "recipe.json", recipe)
    runner.core.save_json(OUTPUT / "metrics.json", report)
    runner.core.save_json(PREVIOUS / "winter/recipe.json", previous)
    np.save(PREVIOUS / "winter/ids.npy", valid.id.to_numpy())
    runner.core.save_json(PREVIOUS / "winter/completion_via_q3993_prefix.json", {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "report": str((OUTPUT / "metrics.json").relative_to(ROOT)),
        "original_run_and_recipe_preserved": True, "method": "Complete original fixed2000 confirmation using exact prefixes of one fixed3993 fit", "scores": {k: scores[k] for k in ["original", "long2000"]}})
    run.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    runner.core.save_json(OUTPUT / "run.json", run)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
