"""Fit only the pre-frozen final fan candidate on full data; no submission."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_optimized as runner


def main(args):
    recipe = json.loads(args.recipe.read_text())
    key = recipe["targets"]["fan_energy"]["members"][1]["component"]
    spec = recipe["components"][key]
    assert spec["target"] == "fan_energy" and spec["kind"] == "hurdle"
    signature = runner.checked_cache()
    fit = pd.read_pickle(ROOT / "experiments/cache/train.pkl").reset_index(drop=True)
    valid = pd.read_pickle(ROOT / "experiments/cache/test.pkl").reset_index(drop=True)
    x, xv = [runner.load_features(split, "thermal").reset_index(drop=True) for split in ["train", "test"]]
    assert fit.timestamp.max() < valid.timestamp.min()
    assert fit.id.is_unique and valid.id.is_unique
    directory = args.output_dir / "test/models/fan_energy" / key
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "started",
                "recipe_path": str(args.recipe), "recipe_sha256": runner.digest(recipe),
                "component": key, "spec": spec, "threads": args.threads,
                "feature_signature": signature,
                "sources_sha256": {name: runner.file_digest(ROOT / name) for name in
                                   ["train_optimized.py", "experiments/prefit_candidate_fan.py"]},
                "no_validation_labels_used": True, "no_submission_produced": True}
    report = args.output_dir / "test/prefit_candidate_fan.json"
    runner.core.save_json(report, metadata)
    started = time.monotonic()
    runner.core.log(f"Full candidate {key}: frozen {spec['rounds']}; {len(fit):,} fit rows")
    prediction = runner.component_prediction(spec, fit, valid, x, xv, directory,
                                              args.threads, feature_signature=signature)
    assert len(prediction) == len(valid) and np.isfinite(prediction).all() and (prediction >= 0).all()
    np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), valid.id)
    np.testing.assert_array_equal(np.load(directory / "predictions.npy"), prediction)
    metadata.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
                    seconds=time.monotonic()-started, prediction_rows=len(prediction),
                    artifact_sha256={p.name: runner.file_digest(p) for p in directory.iterdir() if p.is_file()})
    runner.core.save_json(report, metadata)
    runner.core.log(f"Fan prefit complete and verified in {metadata['seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/frozen_v4")
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
