"""Prefit the retained original v3 thermal-cooling component; no submission."""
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

KEY = "cooling_energy__hurdle_thermal"
EXPECTED_ROUNDS = {"classifier": 998, "0.1": 776, "0.3": 999, "0.5": 999}


def run(args):
    recipe = json.loads(args.recipe.read_text())
    spec = recipe["components"][KEY]
    assert spec["target"] == "cooling_energy" and spec["kind"] == "hurdle"
    assert spec["source"] == "hurdle/thermal" and spec["rounds"] == EXPECTED_ROUNDS
    signature = runner.checked_cache()
    fit = pd.read_pickle(ROOT / "experiments/cache/train.pkl").reset_index(drop=True)
    valid = pd.read_pickle(ROOT / "experiments/cache/test.pkl").reset_index(drop=True)
    X = runner.load_features("train", "thermal").reset_index(drop=True)
    XV = runner.load_features("test", "thermal").reset_index(drop=True)
    assert len(fit) == len(X) and len(valid) == len(XV)
    assert fit.id.is_unique and valid.id.is_unique
    cutoff = pd.Timestamp("2017-10-01", tz="UTC")
    assert fit.timestamp.lt(cutoff).all() and valid.timestamp.ge(cutoff).all()
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv", usecols=["id"])
    assert sample.id.is_unique
    np.testing.assert_array_equal(np.sort(sample.id.to_numpy()), np.sort(valid.id.to_numpy()))
    directory = args.output_dir / "test/models/cooling_energy" / KEY
    runner.core.log(f"Prefit original {KEY}: {len(fit):,} rows; fixed rounds {spec['rounds']}")
    started = time.monotonic()
    prediction = runner.component_prediction(spec, fit, valid, X, XV, directory,
                  args.threads, predict_only=False, feature_signature=signature)
    assert len(prediction) == len(valid) and np.isfinite(prediction).all() and (prediction >= 0).all()
    np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), valid.id.to_numpy())
    np.testing.assert_array_equal(np.load(directory / "predictions.npy"), prediction)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["spec"] == spec and manifest["feature_signature"] == signature
    artifacts = sorted(directory.glob("*.txt")) + [directory / name for name in
                ["manifest.json", "prediction_ids.npy", "predictions.npy", "probability.npy", "quantiles.npy"]]
    checks = {"target": spec["target"], "rounds": spec["rounds"],
              "seconds": time.monotonic() - started,
              "observed_training_labels": int(fit.cooling_energy.notna().sum()),
              "prediction_rows": len(prediction), "id_order_verified": True,
              "sample_id_set_verified": True, "finite_nonnegative_verified": True,
              "artifact_sha256": {path.name: runner.file_digest(path) for path in artifacts}}
    runner.core.save_json(directory / "prefit_checks.json", checks)
    report = {"recipe_path": str(args.recipe), "recipe_sha256": runner.digest(recipe),
              "runner_source_sha256": runner.file_digest(Path(runner.__file__)),
              "prefit_source_sha256": runner.file_digest(Path(__file__)),
              "feature_signature": signature, "fit_rows": len(fit),
              "prediction_rows": len(valid), "threads": args.threads,
              "no_submission_produced": True, "no_validation_or_tuning": True,
              "components": {KEY: checks}}
    runner.core.save_json(args.output_dir / "test/prefit_original_cooling.json", report)
    runner.core.log(f"Original cooling complete, verified and hashed in {checks['seconds']:.1f}s; no submission produced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v3.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/frozen_v3")
    parser.add_argument("--threads", type=int, default=4)
    run(parser.parse_args())
