"""Fixed warm-to-winter indoor stress check; no February-based tuning.

Train April–September, evaluate the established February row IDs. Tree recipe
and NN specification are frozen inputs. Clipping uses the training-label range
only and is a reported diagnostic; production recipes are never modified.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import train_optimized as runner
import train_hvac as core
from experiments.hurdle import load_features


def split_data(with_features=True):
    signature = runner.checked_cache()
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    fit_mask = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
    val_mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    val_mask &= raw.household_id.isin(raw.loc[fit_mask, "household_id"].unique())
    fit, valid = raw.loc[fit_mask].reset_index(drop=True), raw.loc[val_mask].reset_index(drop=True)
    reference = pd.read_csv(ROOT / "experiments/results/cold_transfer/february_rows.csv.gz")
    np.testing.assert_array_equal(valid.id.to_numpy(), reference.id.to_numpy())
    if with_features:
        all_features = load_features("train", "thermal")
        x, xv = all_features.loc[fit_mask].reset_index(drop=True), all_features.loc[val_mask].reset_index(drop=True)
    else:
        x = xv = None
    return fit, valid, x, xv, signature


def summarize(valid, prediction):
    truth = valid.indoor_temperature.to_numpy()
    observed = np.isfinite(truth)
    result = {"rows": int(observed.sum()), "mae": float(np.abs(truth[observed] - prediction[observed]).mean()),
              "prediction_min": float(prediction.min()), "prediction_max": float(prediction.max()),
              "prediction_mean": float(prediction.mean()),
              "prediction_quantiles": {str(q): float(np.quantile(prediction, q)) for q in [.01, .5, .99]}}
    for label, mask in [("outdoor_le_30", valid.Outdoor_Temperature.le(30)),
                        ("outdoor_30_to_50", valid.Outdoor_Temperature.gt(30) & valid.Outdoor_Temperature.lt(50)),
                        ("outdoor_ge_50", valid.Outdoor_Temperature.ge(50))]:
        take = observed & mask.to_numpy()
        result[label] = {"rows": int(take.sum()), "mae": float(np.abs(truth[take] - prediction[take]).mean())}
    return result


def evaluate(output, fit, valid):
    low, high = float(fit.indoor_temperature.min()), float(fit.indoor_temperature.max())
    report = {"purpose": "Retrospective winter extrapolation stress check; no weights, epochs, stopping rounds or clipping bounds selected using February labels",
              "fit_start": str(fit.timestamp.min()), "fit_end": str(fit.timestamp.max()),
              "fit_rows": len(fit), "evaluation_rows": len(valid),
              "clipping_rule": "training indoor-temperature minimum/maximum; diagnostic only",
              "clipping_bounds": [low, high], "predictors": {}}
    predictions = {}
    if (output / "tree_predictions.npy").exists():
        predictions["trees"] = np.load(output / "tree_predictions.npy")
    if (output / "neural_indoor.npy").exists():
        predictions["neural"] = np.load(output / "neural_indoor.npy")
    if {"trees", "neural"}.issubset(predictions):
        predictions["blend_25pct_neural"] = .75 * predictions["trees"] + .25 * predictions["neural"]
        np.save(output / "blend_25pct_neural.npy", predictions["blend_25pct_neural"])
    for name, prediction in predictions.items():
        assert prediction.shape == (len(valid),) and np.isfinite(prediction).all()
        clipped = prediction.clip(low, high)
        report["predictors"][name] = {"raw": summarize(valid, prediction), "training_range_clipped": summarize(valid, clipped)}
        np.save(output / f"{name}_training_range_clipped.npy", clipped)
    core.save_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["trees", "neural", "compare"], default="trees")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--recipe", type=Path, default=ROOT / "experiments/recipes/frozen_v2.json")
    parser.add_argument("--neural-spec", type=Path, default=ROOT / "experiments/recipes/neural_frozen_v1.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "optimized/winter_indoor")
    args = parser.parse_args()
    if not 1 <= args.threads <= 3:
        parser.error("This isolated check uses at most 3 CPU threads")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    fit, valid, x, xv, signature = split_data(args.mode != "compare")
    np.save(output / "ids.npy", valid.id.to_numpy())
    if args.mode == "trees":
        recipe = json.loads(args.recipe.read_text())
        cfg = recipe["targets"]["indoor_temperature"]
        assert [m["weight"] for m in cfg["members"]] == [.25, .75] and cfg["local_weight"] == .1
        prediction = np.zeros(len(valid))
        for member in cfg["members"]:
            spec = recipe["components"][member["component"]]
            core.log(f"Winter indoor {spec['source']}, fixed {spec['rounds']} rounds, {len(fit):,} rows")
            part = runner.component_prediction(spec, fit, valid, x, xv, output / "models" / member["component"],
                                               args.threads, feature_signature=signature)
            prediction += member["weight"] * part
        local, available = runner.local_prediction("indoor_temperature", fit, valid, x, xv, output / "models/local",
                                                   False, signature)
        prediction += .1 * available * (local - prediction)
        np.save(output / "tree_predictions.npy", prediction)
        np.save(output / "local_available.npy", available)
        core.save_json(output / "tree_recipe.json", recipe)
    elif args.mode == "neural":
        from experiments.neural_frozen import fit_predict
        spec = json.loads(args.neural_spec.read_text())
        assert spec["cpu_threads"] <= 3
        prediction = fit_predict(fit, valid, x, xv, output / "models/neural", spec, feature_signature=signature)
        np.save(output / "neural_predictions.npy", prediction)
        np.save(output / "neural_indoor.npy", prediction[:, 0])
    evaluate(output, fit, valid)


if __name__ == "__main__":
    main()
