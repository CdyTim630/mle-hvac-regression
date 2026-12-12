"""Record an explicit final fan choice and assemble verified reusable fold bundles.

This does not search or train. The caller selects a candidate after reviewing its
forward and seasonal evidence; those folds are consequently not untouched tests.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import hashlib
import json
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_optimized as runner


def copy_verified(source, destination):
    assert source.is_dir(), f"Missing source bundle: {source}"
    paths = [path for path in source.rglob("*") if path.is_file()]
    assert paths, f"Empty source bundle: {source}"
    destination.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert runner.file_digest(target) == runner.file_digest(path), str(target)
        else:
            shutil.copy2(path, target)


def main(args):
    base = json.loads((ROOT / "experiments/recipes/frozen_v3.json").read_text())
    candidate = json.loads(args.candidate_recipe.read_text())
    original_key = "fan_energy__hurdle_thermal"
    final_key = candidate["targets"]["fan_energy"]["members"][1]["component"]
    spec = candidate["components"][final_key]
    for key in base["components"][original_key].keys() - {"source", "rounds"}:
        assert base["components"][original_key][key] == spec[key], key
    normalized = copy.deepcopy(candidate)
    normalized["description"] = base["description"]
    normalized["components"].pop(final_key)
    normalized["components"][original_key] = base["components"][original_key]
    normalized["targets"]["fan_energy"]["members"][1]["component"] = original_key
    assert normalized == base, "Only the thermal fan component may change"
    selected = copy.deepcopy(candidate)
    selected["description"] = "Selected v4: frozen v3 with the cross-season checked thermal fan extension. Original cooling retained; fixed NN weights and quarter-unit energy rounding."
    output_recipe = ROOT / "experiments/recipes/frozen_v4.json"
    if output_recipe.exists():
        assert json.loads(output_recipe.read_text()) == selected
    runner.core.save_json(output_recipe, selected)
    output = ROOT / "optimized/frozen_v4"
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    signature = json.loads((ROOT / "experiments/cache/frozen_runner_cache_manifest.json").read_text())
    for name, expected in signature.items():
        assert runner.file_digest(ROOT / name) == expected, name
    rows = raw.set_index("id", drop=False)
    provenance = {"selected_utc": datetime.now(timezone.utc).isoformat(),
                  "reason": args.reason, "candidate_recipe": str(args.candidate_recipe),
                  "candidate_recipe_sha256": runner.digest(candidate),
                  "selected_recipe_sha256": runner.digest(selected),
                  "candidate_directory": str(args.candidate_dir),
                  "folds_used_for_candidate_decisions": ["march", "august"],
                  "other_recipe_selection_evidence": {"april_and_september_development": "Features, rounds, architecture and ensemble weights; q0.5=3993 selected on September",
                                                      "february_retrospective_winter": "Warm-to-cold transfer stress; informed final acceptance, not a forward holdout"},
                  "promotion_source_sha256": runner.file_digest(Path(__file__)),
                  "no_hidden_test_accuracy_claim": True, "folds": {}}
    for fold in ["march", "august"]:
        start = pd.Timestamp(runner.FOLDS[fold][0], tz="UTC")
        fit = raw.loc[raw.timestamp.lt(start)].reset_index(drop=True)
        fit_ids_hash = hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest()
        source = args.candidate_dir / fold
        destination = output / fold
        destination.mkdir(parents=True, exist_ok=True)
        assert json.loads((source / "recipe.json").read_text()) == candidate
        ids, prediction = np.load(source / "ids.npy"), np.load(source / "predictions.npy")
        tree_folder = ROOT / "optimized/frozen_v2" / fold
        np.testing.assert_array_equal(ids, np.load(tree_folder / "ids.npy"))
        neural_folder = ROOT / "experiments/results/neural/frozen_v1"
        np.testing.assert_array_equal(ids, np.load(neural_folder / f"{fold}_ids.npy"))
        tree = np.load(tree_folder / "predictions.npy").copy()
        fan_source = source / "models/fan_energy" / final_key
        np.testing.assert_array_equal(ids, np.load(fan_source / "prediction_ids.npy"))
        thermal = np.load(fan_source / "predictions.npy")
        base_fan = np.load(tree_folder / "models/fan_energy/fan_energy__hurdle_base/predictions.npy")
        tree[:, 3] = np.clip(.5 * base_fan + .5 * thermal, 0, 30)
        neural = np.load(neural_folder / f"{fold}_predictions.npy")
        np.testing.assert_array_equal(runner.finalize_prediction(tree, selected, neural), prediction)
        for key, component in selected["components"].items():
            relative = Path("models") / component["target"] / key
            origin = source if key == final_key else tree_folder
            manifest = json.loads((origin / relative / "manifest.json").read_text())
            assert manifest["spec"] == component, key
            assert manifest["fit_ids_sha256"] == fit_ids_hash, key
            assert manifest["fit_labels_sha256"] == hashlib.sha256(fit[component["target"]].to_numpy().tobytes()).hexdigest(), key
            assert manifest["feature_signature"] == signature, key
            names = ["model.txt"] if component["kind"] == "lgb" else ["classifier.txt", *[f"q{a}.txt" for a in component["levels"]]]
            assert all((origin / relative / name).is_file() for name in names), key
            copy_verified(origin / relative, destination / relative)
        local_source = tree_folder / "models/indoor_temperature/local"
        local_manifests = list(local_source.glob("*/manifest.json"))
        assert len(local_manifests) == 1
        local = json.loads(local_manifests[0].read_text())
        assert local["fit_ids_sha256"] == fit_ids_hash and local["feature_signature"] == signature
        assert local["fit_labels_sha256"] == hashlib.sha256(fit.indoor_temperature.to_numpy().tobytes()).hexdigest()
        counts = fit.loc[fit.indoor_temperature.notna()].groupby("household_id").size()
        for hh in rows.loc[ids, "household_id"].unique():
            if counts.get(hh, 0) >= local["minimum_rows"]:
                assert any((local_manifests[0].parent / f"{hh}.{ext}").is_file() for ext in ["txt", "json"])
        copy_verified(local_source, destination / "models/indoor_temperature/local")
        from experiments import neural_frozen
        neural_manifest = json.loads((neural_folder / fold / "manifest.json").read_text())
        assert neural_manifest["spec_sha256"] == neural_frozen.canonical_hash(selected["neural"]["spec"])
        assert neural_manifest["feature_signature"] == signature
        assert neural_manifest["fit_sha256"] == neural_frozen.frame_hash(fit, ["id", "timestamp", "household_id"] + runner.core.TARGETS)
        for name, expected in neural_manifest["artifact_sha256"].items():
            assert runner.file_digest(neural_folder / fold / name) == expected, name
        copy_verified(neural_folder / fold, destination / "models/neural")
        np.save(destination / "ids.npy", ids)
        np.save(destination / "predictions.npy", prediction)
        runner.core.save_json(destination / "recipe.json", selected)
        valid = rows.loc[ids]
        seen = valid.household_id.isin(raw.loc[raw.timestamp.lt(start), "household_id"].unique())
        report = {"recipe_sha256": runner.digest(selected), "fixed_rounds_no_validation_selection": True,
                  "validation_used_for_candidate_selection": True,
                  "overall": runner.core.score(valid, prediction),
                  "seen": runner.core.score(valid, prediction, seen),
                  "new_households": runner.core.score(valid, prediction, ~seen),
                  "cold": runner.core.score(valid, prediction, valid.Outdoor_Temperature.lt(50))}
        runner.core.save_json(destination / "metrics.json", report)
        provenance["folds"][fold] = {"source_ids_sha256": runner.file_digest(source / "ids.npy"),
                                    "source_prediction_sha256": runner.file_digest(source / "predictions.npy"),
                                    "independent_reassembly_exact": True,
                                    "weighted_mae": report["overall"]["weighted_mae"]}
    runner.core.save_json(output / "selection.json", provenance)
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-recipe", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--reason", required=True)
    main(parser.parse_args())
