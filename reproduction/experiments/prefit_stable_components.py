"""Prefit only the frozen heating and base-fan components, without a submission.

Uses the production component loader and its exact folder/manifest conventions,
so a later complete runner can reuse these models with matching data and specs.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_optimized as runner

COMPONENTS = ["heating_energy__hurdle_thermal_noannual", "fan_energy__hurdle_base"]


def run(args):
    recipe = json.loads(args.recipe.read_text())
    for name in COMPONENTS:
        if name not in recipe["components"]:
            raise ValueError(f"Frozen recipe is missing required component: {name}")
    feature_signature = runner.checked_cache()
    fit = pd.read_pickle(ROOT / "experiments/cache/train.pkl").reset_index(drop=True)
    valid = pd.read_pickle(ROOT / "experiments/cache/test.pkl").reset_index(drop=True)
    X = runner.load_features("train", "thermal").reset_index(drop=True)
    XV = runner.load_features("test", "thermal").reset_index(drop=True)
    assert len(fit) == len(X) and len(valid) == len(XV)
    assert fit.id.is_unique and valid.id.is_unique
    cutoff = pd.Timestamp("2017-10-01", tz="UTC")
    assert fit.timestamp.lt(cutoff).all() and valid.timestamp.ge(cutoff).all()
    destination = args.output_dir / "test"
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "recipe_path": str(args.recipe), "recipe_sha256": runner.digest(recipe),
        "runner_source_sha256": runner.file_digest(Path(runner.__file__)),
        "prefit_source_sha256": runner.file_digest(Path(__file__)),
        "feature_signature": feature_signature,
        "fit_rows": len(fit), "prediction_rows": len(valid), "threads": args.threads,
        "no_submission_produced": True, "no_validation_or_tuning": True,
        "components": {},
    }
    for key in COMPONENTS:
        spec = recipe["components"][key]
        assert spec["kind"] == "hurdle" and spec["target"] in ["heating_energy", "fan_energy"]
        directory = destination / "models" / spec["target"] / key
        runner.core.log(f"Prefit {key}: all {len(fit):,} training rows; frozen rounds {spec['rounds']}")
        started = time.monotonic()
        prediction = runner.component_prediction(
            spec, fit, valid, X, XV, directory, args.threads,
            predict_only=False, feature_signature=feature_signature,
        )
        assert np.isfinite(prediction).all() and (prediction >= 0).all()
        np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), valid.id.to_numpy())
        np.testing.assert_array_equal(np.load(directory / "predictions.npy"), prediction)
        artifact_paths = sorted(directory.glob("*.txt")) + [directory / name for name in
                         ["manifest.json", "prediction_ids.npy", "predictions.npy", "probability.npy", "quantiles.npy"]]
        item = {"target": spec["target"], "rounds": spec["rounds"],
                "seconds": time.monotonic() - started,
                "observed_training_labels": int(fit[spec["target"]].notna().sum()),
                "prediction_rows": len(prediction), "id_order_verified": True,
                "finite_nonnegative_verified": True,
                "artifact_sha256": {p.name: runner.file_digest(p) for p in artifact_paths}}
        runner.core.save_json(directory / "prefit_checks.json", item)
        report["components"][key] = item
        runner.core.save_json(destination / "prefit_stable_components.json", report)
        runner.core.log(f"Prefit completed and hashed {key}: {item['seconds']:.1f}s")
    runner.core.log("Both stable components are ready for reuse; no submission was produced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/frozen_v3")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
