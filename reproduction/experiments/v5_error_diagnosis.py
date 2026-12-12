"""Read-only diagnostics of saved fan/heating predictions; never fits a model.

March/August use the exact saved v4 outputs. April/September are development
analogues with their own selected rounds, not fixed-v4 replay scores. May/July
labels may contribute only to later folds' aggregate training-support counts;
neither month is evaluated or used to select any candidate here.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/v5_error_diagnosis"
FOLDS = {"march": 3, "april": 4, "august": 8, "september": 9}
TARGETS = {"heating_energy": 2, "fan_energy": 3}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mixture(probability, quantiles):
    q = np.column_stack([np.zeros(len(probability)), np.sort(np.maximum(quantiles, 0), axis=1)])
    levels = np.array([0, .1, .3, .5])
    alpha = np.maximum(1 - .5 / np.maximum(probability, 1e-12), 0)
    right = np.searchsorted(levels, alpha, side="right").clip(1, 3)
    left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left])
    rows = np.arange(len(alpha))
    return q[rows, left] * (1 - fraction) + q[rows, right] * fraction


def load_heads(fold, ids, target, variant):
    if fold in ["march", "august"]:
        key = {"base": "fan_energy__hurdle_base", "thermal": "fan_energy__hurdle_thermal_q50_3993",
               "heat": "heating_energy__hurdle_thermal_noannual"}[variant]
        directory = ROOT / "optimized/frozen_v4" / fold / "models" / target / key
        paths = {"ids": directory / "prediction_ids.npy", "probability": directory / "probability.npy",
                 "quantiles": directory / "quantiles.npy", "manifest": directory / "manifest.json"}
        spec = json.loads(paths["manifest"].read_text())["spec"]
        rounds = spec["rounds"]
        feature_count = len(spec["features"])
    else:
        tag = {"base": "base", "thermal": "thermal_long", "heat": "thermal_noannual"}[variant]
        directory = ROOT / "experiments/results/hurdle" / tag
        paths = {"ids": directory / f"{fold}_id.npy", "probability": directory / f"{fold}_{target}_probability.npy",
                 "quantiles": directory / f"{fold}_{target}_quantiles.npy", "manifest": directory / "metrics.json"}
        rounds = json.loads(paths["manifest"].read_text())[fold]["rounds"][target]
        feature_count = len(json.loads((directory / "configuration.json").read_text())["features"])
        if fold == "september" and variant == "thermal":
            extension = ROOT / "experiments/results/hurdle/thermal_fan_q50_4000"
            paths["quantiles"] = extension / "september_fan_energy_quantiles.npy"
            paths["q05_manifest"] = extension / "fit.json"
            paths["q05_ids"] = extension / "september_id.npy"
            np.testing.assert_array_equal(ids, np.load(paths["q05_ids"]))
            rounds = {**rounds, "0.5": json.loads(paths["q05_manifest"].read_text())["best_iteration"]}
    np.testing.assert_array_equal(ids, np.load(paths["ids"]))
    p, q = np.load(paths["probability"]), np.load(paths["quantiles"])
    assert p.shape == (len(ids),) and q.shape == (len(ids), 3)
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((0 <= p) & (p <= 1)).all()
    metadata = {"variant": variant, "target": target, "rounds": rounds, "features": feature_count,
                "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in paths.values()}}
    return p, q, metadata


def make_frame(valid, prior, prediction, target, probability):
    frame = valid[["id", "household_id", "Outdoor_Temperature", target]].copy()
    frame = frame.rename(columns={target: "truth"})
    frame["prediction"] = prediction
    frame["p"] = probability
    frame["error"] = np.abs(frame.truth - prediction)
    frame["residual"] = frame.truth - prediction
    frame["positive"] = frame.truth.gt(0)
    frame["brier"] = (frame.p - frame.positive) ** 2
    frame["pred_zero"] = frame.prediction.eq(0)
    frame["target_zero"] = frame.truth.eq(0)
    support = prior.assign(observed=prior[target].notna(), positive=prior[target].gt(0),
                           cold=prior.Outdoor_Temperature.lt(50))
    support["cold_observed"] = support.cold & support.observed
    support["cold_positive"] = support.cold & support.positive
    counts = support.groupby("household_id").agg(prior_rows=("id", "size"),
        observed=("observed", "sum"), positive=("positive", "sum"),
        cold_rows=("cold", "sum"), cold_observed=("cold_observed", "sum"), cold_positive=("cold_positive", "sum"))
    counts = counts.rename(columns={"positive": "prior_positive"})
    frame = frame.join(counts, on="household_id").fillna({c: 0 for c in counts})
    frame["history"] = pd.cut(frame.observed, [-1, 0, 48, 336, 672, 2016, np.inf])
    frame["cold_support"] = pd.cut(frame.cold_observed, [-1, 0, 48, 336, np.inf])
    frame["positive_support"] = pd.cut(frame.prior_positive, [-1, 0, 48, 336, np.inf])
    frame["cold_positive_support"] = pd.cut(frame.cold_positive, [-1, 0, 48, 336, np.inf])
    frame["weather"] = pd.cut(frame.Outdoor_Temperature, [-np.inf, 30, 40, 50, 60, 70, 80, 90, np.inf])
    frame["probability"] = pd.cut(frame.p, [-.001, .1, .25, .4, .5, 5/9, .6, 5/7, .8, .9, .95, 1.001])
    frame["interpolation"] = pd.cut(frame.p, [-.001, .5, 5/9, 5/7, 1.001],
        labels=["zero_gate", "alpha_0_to_0.1", "alpha_0.1_to_0.3", "alpha_0.3_to_0.5"])
    frame["truth_state"] = np.select([frame.truth.eq(0), frame.truth.eq(30), frame.truth.lt(30)],
        ["zero", "exactly_30", "positive_below_30"], default="above_30")
    frame["history_weather"] = frame.history.astype(str) + " | " + frame.weather.astype(str)
    frame["cold_history_weather"] = frame.cold_support.astype(str) + " | " + frame.weather.astype(str)
    frame["history_truth"] = frame.history.astype(str) + " | " + frame.truth_state.astype(str)
    frame["history_probability"] = frame.history.astype(str) + " | " + frame.probability.astype(str)
    frame["cold_support_probability"] = frame.cold_support.astype(str) + " | " + frame.probability.astype(str)
    frame["cold_positive_history_weather"] = frame.cold_positive_support.astype(str) + " | " + frame.weather.astype(str)
    return frame.loc[frame.truth.notna()].copy()


def group_rows(frame, fold, target, key, head="ensemble_mean_probability"):
    total = frame.error.sum()
    records = []
    for value, subset in frame.groupby(key, observed=True, dropna=False):
        records.append({"fold": fold, "target": target, "head": head, "dimension": key, "group": str(value),
            "rows": len(subset), "households": subset.household_id.nunique(), "row_fraction": len(subset)/len(frame),
            "mae": subset.error.mean(), "error_share": subset.error.sum()/total if total else 0,
            "weighted_score_contribution": .2*subset.error.sum()/len(frame),
            "mean_residual_truth_minus_prediction": subset.residual.mean(),
            "mean_truth": subset.truth.mean(), "mean_prediction": subset.prediction.mean(),
            "zero_baseline_mae": subset.truth.abs().mean(),
            "observed_positive_fraction": subset.positive.mean(), "mean_probability": subset.p.mean(),
            "brier": subset.brier.mean(), "prediction_zero_fraction": subset.pred_zero.mean(),
            "target_zero_fraction": subset.target_zero.mean(), "mean_prior_labels": subset.observed.mean(),
            "mean_prior_cold_labels": subset.cold_observed.mean(), "mean_prior_positive_labels": subset.prior_positive.mean(),
            "mean_prior_cold_positive_labels": subset.cold_positive.mean()})
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    records, sources, overview, interpolation, magnitudes = [], {}, [], [], []
    recipe = json.loads((ROOT / "experiments/recipes/frozen_v4.json").read_text())
    for fold, month in FOLDS.items():
        valid = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        prior = raw.loc[raw.timestamp.lt(pd.Timestamp(f"2017-{month:02}-01", tz="UTC"))]
        ids = valid.id.to_numpy()
        if fold in ["march", "august"]:
            directory = ROOT / "optimized/frozen_v4" / fold
            np.testing.assert_array_equal(ids, np.load(directory / "ids.npy"))
            final = np.load(directory / "predictions.npy")
            assert json.loads((directory / "recipe.json").read_text()) == recipe
        else:
            final = None
        sources[fold] = {"evaluation_role": "v4 fixed-round robustness" if final is not None else
            "Development analogue; fold-selected rounds, not exact fixed-v4 replay", "heads": [], "reconstruction": {}}
        if final is not None:
            sources[fold]["final_prediction_sha256"] = {str((directory/name).relative_to(ROOT)): sha(directory/name)
                for name in ["ids.npy", "predictions.npy", "recipe.json"]}
        for target, column in TARGETS.items():
            variants = ["base", "thermal"] if target == "fan_energy" else ["heat"]
            heads = [load_heads(fold, ids, target, variant) for variant in variants]
            sources[fold]["heads"].extend(h[2] for h in heads)
            probability = np.mean([h[0] for h in heads], axis=0)
            cap = 30 if target == "fan_energy" else 60
            prediction = np.mean([mixture(h[0], h[1]) for h in heads], axis=0)
            prediction = np.round(np.clip(prediction, 0, cap)/.25)*.25
            if final is not None:
                difference = float(np.max(np.abs(prediction-final[:, column])))
                sources[fold]["reconstruction"][target] = {"max_absolute_difference": difference,
                    "bitwise_equal": bool(np.array_equal(prediction, final[:, column]))}
                np.testing.assert_array_equal(prediction, final[:, column])
                prediction = final[:, column]
            frame = make_frame(valid, prior, prediction, target, probability)
            frame["overall"] = "all"
            overview.extend(group_rows(frame, fold, target, "overall"))
            for key in ["truth_state", "history", "cold_support", "positive_support", "cold_positive_support",
                        "weather", "probability", "interpolation", "history_weather", "cold_history_weather", "household_id",
                        "history_truth", "history_probability", "cold_support_probability", "cold_positive_history_weather"]:
                records.extend(group_rows(frame, fold, target, key))
            for variant, (p, q, metadata) in zip(variants, heads):
                single = make_frame(valid, prior, prediction, target, p)
                for key in ["probability", "interpolation"]:
                    records.extend(group_rows(single, fold, target, key, variant))
                observed = valid[target].notna().to_numpy()
                crossing = ((q[:, 0] > q[:, 1]) | (q[:, 1] > q[:, 2])) & observed
                active = observed & (p > .5)
                violation = np.maximum(np.max(-np.diff(q, axis=1), axis=1), 0)
                magnitudes.append({"fold": fold, "target": target, "head": variant, "active_rows": int(active.sum()),
                    "crossing_over_0_25_fraction": float((violation[active]>.25).mean()),
                    "crossing_over_1_fraction": float((violation[active]>1).mean()),
                    "mean_violation_in_active": float(violation[active].mean()),
                    "p95_violation_in_active": float(np.quantile(violation[active], .95))})
                interpolation.append({"fold": fold, "target": target, "head": variant,
                    "raw_quantile_crossing_fraction": float(crossing.sum()/observed.sum()),
                    "active_rows": int(active.sum()),
                    "crossing_fraction_among_active_rows": float((crossing & active).sum()/active.sum()) if active.any() else None,
                    "fraction_using_artificial_zero_endpoint": float(((p>.5)&(p<5/9)&observed).sum()/observed.sum()),
                    "fraction_using_q01_q03_interval": float(((p>=5/9)&(p<5/7)&observed).sum()/observed.sum()),
                    "fraction_using_q03_q05_interval": float(((p>=5/7)&observed).sum()/observed.sum())})
    tables = {"slices.csv": records, "overview.csv": overview, "interpolation.csv": interpolation,
              "quantile_crossing_magnitude.csv": magnitudes}
    for filename, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT / filename, index=False)
    checks = []
    for keys, group in pd.DataFrame(records).groupby(["fold", "target", "head", "dimension"]):
        error_sum, row_sum = float(group.error_share.sum()), float(group.row_fraction.sum())
        assert abs(error_sum-1)<1e-9 and abs(row_sum-1)<1e-9
        checks.append({"group": list(keys), "error_share_sum": error_sum, "row_fraction_sum": row_sum})
    (OUT / "partition_checks.json").write_text(json.dumps({"partition_count": len(checks), "all_passed": True,
        "checks": checks}, indent=2)+"\n")
    manifest = {"evaluation_months": list(FOLDS), "reserved_confirmation_months": ["may", "july"],
        "reserved_labels_usage": "Only aggregate support from permitted prior training periods; no held-period scores or candidate selection",
        "training_performed": False, "model_or_submission_files_modified": False,
        "probability_interpretation": "Fan ensemble bin uses the mean of two P(Y>0) heads. Final fan is mean of two medians, not median of this mixture.",
        "truth_conditioned_slice_caution": "Truth0/30 groups locate error, not a deployable gate or attainable improvement bound.",
        "support_counts": "Per target, finite permitted prior labels; cold means Outdoor_Temperature<50F; all May/July prior support included where chronological.",
        "inputs_sha256": {"experiments/cache/train.pkl": sha(ROOT / "experiments/cache/train.pkl"),
            "experiments/recipes/frozen_v4.json": sha(ROOT / "experiments/recipes/frozen_v4.json"),
            "experiments/v5_error_diagnosis.py": sha(Path(__file__))}, "sources": sources}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
    print(pd.DataFrame(overview)[["fold", "target", "rows", "mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
