"""Freeze and confirm only the extended cooling component; reuse all other predictions."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_optimized as runner

OLD_KEY = "cooling_energy__hurdle_thermal"
NEW_KEY = "cooling_energy__hurdle_thermal_long"
SOURCE = "hurdle/thermal_long_cooling_frozen"


def freeze_recipe(base, path, output):
    if path.exists():
        recipe = json.loads(path.read_text())
    else:
        spec = runner.freeze_component(SOURCE, "cooling_energy", "september")
        spec["source"] = "hurdle/thermal_long"  # Immutable snapshot aliases the actual experiment.
        old = base["components"][OLD_KEY]
        for key in old.keys() - {"source", "rounds"}:
            assert spec[key] == old[key], key
        provenance = {"frozen_utc": datetime.now(timezone.utc).isoformat(),
                      "immutable_metadata_source": SOURCE, "derived_rounds": {},
                      "source_model_sha256": {}, "feature_schema_verified": True}
        source_dir = ROOT / "experiments/results/hurdle/thermal_long/models/september"
        for name in ["classifier", *map(str, spec["levels"])]:
            model_path = source_dir / ("cooling_energy_classifier.txt" if name == "classifier"
                                      else f"cooling_energy_q{name}.txt")
            model = lgb.Booster(model_file=str(model_path))
            assert model.feature_name() == spec["features"]
            assert model.num_trees() == spec["rounds"][name]
            provenance["derived_rounds"][name] = model.num_trees()
            provenance["source_model_sha256"][str(model_path.relative_to(ROOT))] = runner.file_digest(model_path)
        recipe = copy.deepcopy(base)
        recipe["description"] = "Isolated frozen v3 cooling extension; all other components, NN weights, caps and rounding unchanged."
        recipe["components"].pop(OLD_KEY)
        recipe["components"][NEW_KEY] = spec
        assert recipe["targets"]["cooling_energy"]["members"] == [{"component": OLD_KEY, "weight": 1.0}]
        recipe["targets"]["cooling_energy"]["members"][0]["component"] = NEW_KEY
        path.parent.mkdir(parents=True, exist_ok=True)
        runner.core.save_json(path, recipe)
        provenance["base_recipe_sha256"] = runner.digest(base)
        provenance["frozen_recipe_sha256"] = runner.digest(recipe)
        runner.core.save_json(output / "freeze_provenance.json", provenance)
    # Enforce an isolated component replacement even when reusing a frozen file.
    normalized = copy.deepcopy(recipe)
    normalized["description"] = base["description"]
    normalized["components"].pop(NEW_KEY)
    normalized["components"][OLD_KEY] = base["components"][OLD_KEY]
    normalized["targets"]["cooling_energy"]["members"][0]["component"] = OLD_KEY
    assert normalized == base
    return recipe


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads(args.base_recipe.read_text())
    recipe = freeze_recipe(base, args.recipe, args.output_dir)
    spec = recipe["components"][NEW_KEY]
    runner.core.log(f"Cooling recipe frozen before checks: {runner.digest(recipe)}; {spec['rounds']}")
    signature = runner.checked_cache()
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    X = runner.load_features("train", "thermal")
    for fold in args.folds:
        start, end = (pd.Timestamp(value, tz="UTC") for value in runner.FOLDS[fold])
        train_mask = raw.timestamp.lt(start)
        valid_mask = raw.timestamp.ge(start) & raw.timestamp.lt(end)
        fit, XX = (frame.loc[train_mask].reset_index(drop=True) for frame in [raw, X])
        valid, XV = (frame.loc[valid_mask].reset_index(drop=True) for frame in [raw, X])
        ids = valid.id.to_numpy()
        assert len(np.unique(ids)) == len(ids)
        tree_dir = ROOT / "optimized/frozen_v2" / fold
        nn_dir = ROOT / "experiments/results/neural/frozen_v1"
        reference_dir = ROOT / "optimized/frozen_v3" / fold
        for id_path in [tree_dir / "ids.npy", nn_dir / f"{fold}_ids.npy", reference_dir / "ids.npy"]:
            np.testing.assert_array_equal(ids, np.load(id_path))
        tree_recipe = json.loads((tree_dir / "recipe.json").read_text())
        assert all(tree_recipe[key] == base[key] for key in ["components", "targets"])
        assert json.loads((nn_dir / fold / "spec.json").read_text()) == base["neural"]["spec"]
        tree = np.load(tree_dir / "predictions.npy").copy()
        neural = np.load(nn_dir / f"{fold}_predictions.npy")
        reference = np.load(reference_dir / "predictions.npy")
        reference_reassembled = runner.finalize_prediction(tree, base, neural)
        np.testing.assert_allclose(reference_reassembled, reference, rtol=0, atol=1e-6)
        destination = args.output_dir / fold
        destination.mkdir(parents=True, exist_ok=True)
        runner.core.save_json(destination / "recipe.json", recipe)
        runner.core.save_json(destination / "component_spec.json", spec)
        runner.core.log(f"{fold}: fit only {NEW_KEY}; reuse saved v2 trees and frozen NN arrays")
        cooling = runner.component_prediction(spec, fit, valid, XX, XV,
                    destination / "models/cooling_energy" / NEW_KEY,
                    args.threads, predict_only=False, feature_signature=signature)
        tree[:, 1] = cooling.clip(0, 60)
        prediction = runner.finalize_prediction(tree, recipe, neural)
        np.testing.assert_array_equal(prediction[:, [0, 2, 3]], reference_reassembled[:, [0, 2, 3]])
        np.save(destination / "predictions.npy", prediction)
        np.save(destination / "ids.npy", ids)
        seen = valid.household_id.isin(fit.household_id.unique())
        report = {"recipe_sha256": runner.digest(recipe), "fixed_rounds_no_validation_selection": True,
                  "only_component_refitted": NEW_KEY, "frozen_rounds": spec["rounds"],
                  "overall": runner.core.score(valid, prediction),
                  "reference_v3": runner.core.score(valid, reference),
                  "seen": runner.core.score(valid, prediction, seen),
                  "cold": runner.core.score(valid, prediction, valid.Outdoor_Temperature.lt(50)),
                  "new_households": runner.core.score(valid, prediction, ~seen),
                  "unmodified_targets_exactly_preserved_from_assembly": True,
                  "reference_reassembly_max_absolute_difference": float(np.max(np.abs(reference-reference_reassembled))),
                  "all_ids_verified": True,
                  "source_prediction_sha256": {str(path.relative_to(ROOT)): runner.file_digest(path)
                       for path in [tree_dir / "predictions.npy", nn_dir / f"{fold}_predictions.npy", reference_dir / "predictions.npy"]},
                  "prediction_sha256": runner.file_digest(destination / "predictions.npy")}
        report["weighted_delta_vs_v3"] = report["overall"]["weighted_mae"] - report["reference_v3"]["weighted_mae"]
        runner.core.save_json(destination / "metrics.json", report)
        runner.core.log(f"{fold} completed: {report['overall']}; weighted delta vs v3 {report['weighted_delta_vs_v3']:+.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3.json")
    parser.add_argument("--recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3_long_cooling.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/long_confirmation_cooling")
    parser.add_argument("--folds", nargs="+", choices=["march", "august"], default=["march", "august"])
    parser.add_argument("--threads", type=int, default=3)
    run(parser.parse_args())
