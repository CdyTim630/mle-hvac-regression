"""Read-only development analysis of saved fan distributions and residual bias.

No training, Booster inference, confirmation scoring, or production mutation.
Freeze --plan-only before --run. Candidate families are never crossed.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import mixture_median

OUT = ROOT / "experiments/results/optimization_v6/distribution_blend"
FOLDS = {"april": 4, "september": 9}
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
CURRENT_RECIPE = ROOT / "experiments/results/fan_three_mass/candidate_replace_thermal.json"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def input_paths():
    paths = [CURRENT_RECIPE, ROOT / "experiments/cache/train.pkl",
             ROOT / "experiments/cache/frozen_runner_cache_manifest.json",
             ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py",
             ROOT / "experiments/results/fan_three_mass/plan.json"]
    for fold in FOLDS:
        three = ROOT / "experiments/results/fan_three_mass" / fold
        paths.extend(three / name for name in ["id.npy", "probability.npy", "quantiles.npy",
                     "three_mass_raw.npy", "replace_thermal_raw.npy", "replace_thermal_processed.npy", "metrics.json"])
        paths.extend(three / "models" / f"{head}.txt" for head in ["classifier", "q0.1", "q0.3", "q0.5", "q0.7", "q0.9"])
        base = ROOT / "experiments/results/hurdle/base"
        paths.extend(base / f"{fold}_{name}.npy" for name in ["id", "fan_energy_probability", "fan_energy_quantiles", "prediction"])
        paths.append(base / "configuration.json")
        paths.extend(base / "models" / fold / f"fan_energy_{head}.txt" for head in ["classifier", "q0.1", "q0.3", "q0.5"])
        paths.append(reference_path(fold))
        paths.append(ROOT / "experiments/results/hurdle/thermal_long" / f"{fold}_id.npy")
        if fold == "september":
            paths.append(ROOT / "experiments/results/hurdle/thermal_fan_q50_4000/september_id.npy")
    return sorted(set(paths))


def reference_path(fold):
    if fold == "april":
        return ROOT / "experiments/results/hurdle/thermal_long/april_v3_fan_only_predictions.npy"
    return ROOT / "experiments/results/hurdle/thermal_fan_q50_4000/september_extended_q05_predictions.npy"


def declaration():
    return {
        "schema": 1,
        "development_folds": FOLDS,
        "hypotheses": {
            "fan_weight": "The selected 50/50 arithmetic average of component medians may not be the best fixed cross-season weighting.",
            "fan_temperature": "A single bounded multiclass temperature may correct confidence without changing conditional quantiles.",
            "residual_bias": "Small globally fixed offsets may reveal stable indoor/heating median residual bias. Diagnostic only, separate from fan selection.",
        },
        "three_mass_weights": [.25, .5, .75, 1.0],
        "temperature_values": [.9, 1.0, 1.1],
        "temperature_three_mass_weight": .5,
        "temperature_equation": "Normalize p**(1/T) over zero/interior/thirty; exact zero probability stays zero; T=1 returns original p exactly.",
        "no_cross_product": True,
        "indoor_offsets": [-.1, -.05, 0., .05, .1],
        "heating_offsets": [-.25, 0., .25],
        "postprocessing": "Arithmetic component-median blend, clip fan to [0,30], then np.round(value/.25)*.25; heating offsets reclip [0,60] and round .25; indoor offsets unrounded.",
        "selection": "Fan candidate must improve processed MAE on BOTH April and September by >1e-6. Maximize minimum fold-relative MAE improvement; then mean relative improvement; then identifier lexical tie. Never combine selected families. Offset diagnostics use the same stable-two-fold rule independently and are recommendations, not selected production edits.",
        "bootstrap": {"unit": "household", "repetitions": 2000, "seed": 20261011, "scope": "selected fan candidate, descriptive development uncertainty only"},
        "cdf_mixture": "Not tested: base fits conditional q.1/.3/.5 only, so a mixed full CDF would require an unverified upper-tail approximation. No additional quantile or tail model fit authorized.",
        "scope": "Saved April/September arrays only. April uses its own development-selected counts; September frozen counts match the accepted candidate. These are development analogues, not two fixed-production-recipe reruns.",
        "reserved": "June newly predeclared forward confirmation if feasible. May/July/March/August and February winter are existing confirmation/robustness folds. No confirmation outcomes read to choose this candidate; their labels may have been training data in other folds.",
        "no_temporal_filtering": True,
        "no_training_or_booster_inference": True,
        "script_sha256": sha(Path(__file__)),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in input_paths()},
    }


def temperature(probability, value):
    p = np.asarray(probability, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p < 0).any() or value <= 0:
        raise ValueError("Invalid multiclass probabilities or temperature")
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8)
    if value == 1:
        return p.copy()
    power = p ** (1 / value)
    return power / power.sum(axis=1, keepdims=True)


def processed(value, cap=30):
    return np.round(np.clip(value, 0, cap) / .25) * .25


def selfcheck():
    p = np.array([[1., 0, 0], [.2, .3, .5], [0, .5, .5]])
    np.testing.assert_array_equal(temperature(p, 1), p)
    np.testing.assert_array_equal(temperature(p, .9)[0], [1, 0, 0])
    for t in [.9, 1.1]:
        result = temperature(p, t)
        np.testing.assert_allclose(result.sum(axis=1), 1)
        np.testing.assert_array_equal(result == 0, p == 0)
        np.testing.assert_array_equal(result.argmax(axis=1), p.argmax(axis=1))
    assert temperature(p, .9)[1, 2] > p[1, 2] > temperature(p, 1.1)[1, 2]
    np.testing.assert_array_equal(processed(np.array([-1., .124, .126, 29.99, 35.])), [0, 0, .25, 30, 30])
    return {"identity_temperature_exact": True, "point_mass_and_zeros_preserved": True,
            "normalization_and_class_order": True, "confidence_direction": True, "cap_before_quarter_rounding": True}


def read_fold(fold, raw, plan):
    month = FOLDS[fold]
    valid = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
    # Historical data are used only to count available target history, never to tune offsets.
    fit = raw.loc[raw.timestamp.dt.month.lt(month)]
    directory = ROOT / "experiments/results/fan_three_mass" / fold
    ids = valid.id.to_numpy()
    for path in [directory / "id.npy", ROOT / "experiments/results/hurdle/base" / f"{fold}_id.npy",
                 ROOT / "experiments/results/hurdle/thermal_long" / f"{fold}_id.npy"]:
        np.testing.assert_array_equal(np.load(path), ids)
    if fold == "september":
        np.testing.assert_array_equal(np.load(ROOT / "experiments/results/hurdle/thermal_fan_q50_4000/september_id.npy"), ids)
    p = np.load(directory / "probability.npy")
    q = np.load(directory / "quantiles.npy")
    three = three_mass_median(p, q)
    np.testing.assert_array_equal(three, np.load(directory / "three_mass_raw.npy"))
    base_dir = ROOT / "experiments/results/hurdle/base"
    bp = np.load(base_dir / f"{fold}_fan_energy_probability.npy")
    bq = np.load(base_dir / f"{fold}_fan_energy_quantiles.npy")
    base = mixture_median(bp, bq, [.1, .3, .5])
    np.testing.assert_allclose(base, np.load(base_dir / f"{fold}_prediction.npy")[:, 3], rtol=1e-10, atol=1e-10)
    control = processed(.5 * base + .5 * three)
    np.testing.assert_array_equal(control, np.load(directory / "replace_thermal_processed.npy"))
    np.testing.assert_array_equal(.5 * base + .5 * three, np.load(directory / "replace_thermal_raw.npy"))
    reference = np.load(reference_path(fold))
    assert reference.shape == (len(valid), 4) and np.isfinite(reference).all()
    reference = reference.copy()
    reference[:, 3] = control
    old_metrics = json.loads((directory / "metrics.json").read_text())
    assert old_metrics["evaluation_id_sha256"] == array_sha(ids)
    assert old_metrics["fit_id_sha256"] == array_sha(fit.id.to_numpy())
    assert old_metrics["cache_signature"] == json.loads((ROOT / "experiments/cache/frozen_runner_cache_manifest.json").read_text())
    expected_features = json.loads(CURRENT_RECIPE.read_text())["components"]["fan_energy__fan_three_mass_thermal"]["features"]
    for head, metadata in old_metrics["heads"].items():
        assert metadata["contract"]["features"] == expected_features
        path = directory / "models" / ("classifier.txt" if head == "classifier" else f"q{head}.txt")
        assert sha(path) == metadata["model_sha256"]
    counts = fit.loc[fit.fan_energy.notna()].groupby("household_id").size()
    counts_valid = valid.household_id.map(counts).fillna(0)
    slices = {"overall": np.ones(len(valid), bool), "cold_lt50": valid.Outdoor_Temperature.lt(50).to_numpy(),
              "warm_ge80": valid.Outdoor_Temperature.ge(80).to_numpy(),
              "known_household": valid.household_id.isin(fit.household_id).to_numpy(),
              "new_household": (~valid.household_id.isin(fit.household_id)).to_numpy(),
              "short_history_lt672": counts_valid.lt(672).to_numpy(),
              "established_ge672": counts_valid.ge(672).to_numpy()}
    return valid, reference, base, p, q, slices, old_metrics


def score_slices(y, prediction, slices):
    results = {}
    for name, mask in slices.items():
        take = np.isfinite(y) & mask
        residual = y[take] - prediction[take]
        results[name] = {"rows": int(take.sum()), "mae": float(np.abs(residual).mean()) if take.any() else None,
                         "median_truth_minus_prediction": float(np.median(residual)) if take.any() else None,
                         "mean_truth_minus_prediction": float(residual.mean()) if take.any() else None}
    return results


def residual_analysis(valid, reference, slices, plan):
    report = {}
    for target, column, key in [("indoor_temperature", 0, "indoor_offsets"), ("heating_energy", 2, "heating_offsets")]:
        y = valid[target].to_numpy(dtype=float)
        baseline = reference[:, column]
        masks = dict(slices)
        if target == "heating_energy":
            masks.update(predicted_zero=baseline == 0, predicted_positive=baseline > 0,
                         predicted_ge5=baseline >= 5, truth_zero=y == 0, truth_positive=y > 0)
        else:
            masks.update(predicted_lt68=baseline < 68, predicted_68_to74=(baseline >= 68) & (baseline < 74), predicted_ge74=baseline >= 74)
        metrics = score_slices(y, baseline, masks)
        offsets = {}
        for offset in plan[key]:
            candidate = baseline + offset
            if target == "heating_energy":
                candidate = processed(candidate, 60)
            score = score_slices(y, candidate, slices)
            offsets[str(offset)] = {"mae": score["overall"]["mae"],
                                  "delta": score["overall"]["mae"] - metrics["overall"]["mae"],
                                  "slices": score}
        report[target] = {"baseline": metrics, "offsets": offsets,
                          "note": "Signed residuals are truth minus prediction. Truth-conditioned subsets are diagnostic and cannot gate test predictions."}
    return report


def bootstrap(valid, baseline, candidate, seed, repetitions):
    y = valid.fan_energy.to_numpy(dtype=float)
    take = np.isfinite(y)
    diff = np.abs(y[take] - candidate[take]) - np.abs(y[take] - baseline[take])
    household = valid.household_id.to_numpy()[take]
    unique, inverse = np.unique(household, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse)
    draw = np.random.default_rng(seed).integers(0, len(unique), size=(repetitions, len(unique)))
    delta = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return {"unit": "household", "households": len(unique), "repetitions": repetitions,
            "seed": seed, "delta_mean": float(diff.mean()), "percentile95": np.quantile(delta, [.025, .975]).tolist(),
            "fraction_delta_negative": float(np.mean(delta < 0)), "interpretation": "Descriptive uncertainty after development selection, not a selection-adjusted interval."}


def run(plan):
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    reports = {}
    stored = {}
    for fold in FOLDS:
        valid, reference, base, p, q, slices, source_metrics = read_fold(fold, raw, plan)
        directory = OUT / fold
        directory.mkdir(exist_ok=True)
        np.save(directory / "ids.npy", valid.id.to_numpy())
        baseline = reference[:, 3]
        three = three_mass_median(p, q)
        variants = {f"weight_{weight:g}": {"weight": weight, "temperature": 1.0,
                    "raw": (1-weight) * base + weight * three} for weight in plan["three_mass_weights"]}
        for t in plan["temperature_values"]:
            if t != 1:
                variants[f"temperature_{t:g}"] = {"weight": .5, "temperature": t,
                    "raw": .5 * base + .5 * three_mass_median(temperature(p, t), q)}
        y = valid.fan_energy.to_numpy(dtype=float)
        observed = np.isfinite(y)
        masks = dict(slices, truth_zero=y == 0, truth_thirty=y == 30, truth_interior=(y > 0) & (y < 30))
        baseline_mae = float(np.abs(y[observed] - baseline[observed]).mean())
        assert abs(baseline_mae - source_metrics["processed"]["replace_thermal"]["overall"]["mae"]) < 1e-12
        report = {"fold": fold, "rows": len(valid), "id_sha256": array_sha(valid.id.to_numpy()),
                  "source_head_rounds": {h: m["selected_rounds"] for h, m in source_metrics["heads"].items()},
                  "source_contract_features": len(source_metrics["heads"]["classifier"]["contract"]["features"]),
                  "baseline_mae": baseline_mae, "variants": {}, "residuals": residual_analysis(valid, reference, slices, plan)}
        predictions = {}
        truth_class = np.where(y[observed] == 0, 0, np.where(y[observed] == 30, 2, 1))
        for name, cfg in variants.items():
            candidate = processed(cfg["raw"])
            np.save(directory / f"{name}_fan.npy", candidate)
            prediction = reference.copy()
            prediction[:, 3] = candidate
            np.testing.assert_array_equal(prediction[:, :3], reference[:, :3])
            processed_metrics = score_slices(y, candidate, masks)
            mae = processed_metrics["overall"]["mae"]
            calibrated = temperature(p, cfg["temperature"])[observed]
            report["variants"][name] = {"weight_three_mass": cfg["weight"], "temperature": cfg["temperature"],
                "raw": score_slices(y, cfg["raw"], masks), "processed": processed_metrics,
                "mae_delta": mae - baseline_mae, "weighted_score_delta": .2 * (mae - baseline_mae),
                "relative_improvement": (baseline_mae - mae) / baseline_mae,
                "class_logloss": float(-np.log(np.maximum(calibrated[np.arange(len(truth_class)), truth_class], 1e-15)).mean()),
                "class_brier": float(np.square(calibrated - np.eye(3)[truth_class]).sum(axis=1).mean()),
                "other_three_columns_bitwise_unchanged": True, "prediction_sha256": sha(directory / f"{name}_fan.npy")}
            predictions[name] = candidate
        np.testing.assert_array_equal(predictions["weight_0.5"], baseline)
        write_json(directory / "metrics.json", report)
        reports[fold] = report
        stored[fold] = (valid, baseline, predictions)
        print(json.dumps({"fold": fold, "fan": {k: {"mae": v["processed"]["overall"]["mae"], "delta": v["mae_delta"]} for k, v in report["variants"].items()},
                          "residual_offsets": {t: {k: v["delta"] for k, v in r["offsets"].items()} for t, r in report["residuals"].items()}}, indent=2), flush=True)
    eligible = []
    for name in reports["april"]["variants"]:
        rows = [report["variants"][name] for report in reports.values()]
        if all(row["mae_delta"] < -1e-6 for row in rows):
            relative = [row["relative_improvement"] for row in rows]
            eligible.append((min(relative), float(np.mean(relative)), name))
    eligible.sort(key=lambda x: (-x[0], -x[1], x[2]))
    selected = eligible[0][2] if eligible else None
    summary = {"plan_sha256": sha(OUT / "plan.json"), "source_script_sha256": sha(Path(__file__)),
               "baseline": "weight_0.5", "eligible": [{"name": v[2], "minimum_relative_gain": v[0], "mean_relative_gain": v[1]} for v in eligible],
               "selected_for_frozen_confirmation": selected, "production_changed": False, "confirmation_scores_read": False,
               "residual_stable_offsets": {}, "paired_bootstrap": {}}
    for target in ["indoor_temperature", "heating_energy"]:
        offsets = reports["april"]["residuals"][target]["offsets"]
        summary["residual_stable_offsets"][target] = [offset for offset in offsets if all(report["residuals"][target]["offsets"][offset]["delta"] < -1e-6 for report in reports.values())]
    if selected:
        cfg = reports["april"]["variants"][selected]
        for fold, (valid, baseline, predictions) in stored.items():
            summary["paired_bootstrap"][fold] = bootstrap(valid, baseline, predictions[selected], **{k: plan["bootstrap"][k] for k in ["seed", "repetitions"]})
        recipe = json.loads(CURRENT_RECIPE.read_text())
        recipe["description"] = f"Unselected v6 fixed confirmation candidate: {selected}, chosen on April/September only; unchanged other targets and head counts."
        weight = cfg["weight_three_mass"]
        recipe["targets"]["fan_energy"]["members"] = [
            {"component": "fan_energy__hurdle_base", "weight": 1-weight},
            {"component": "fan_energy__fan_three_mass_thermal", "weight": weight}]
        if cfg["temperature"] != 1:
            # Explicit metadata requires a compatible distribution-level runner; do not silently place an ignored key into core recipe.
            summary["temperature_candidate_requires_runner_support"] = cfg["temperature"]
            write_json(OUT / "selected_postprocessing.json", {"temperature": cfg["temperature"], "three_mass_weight": weight,
                       "base_recipe_sha256": sha(CURRENT_RECIPE), "frozen_plan_sha256": summary["plan_sha256"]})
        else:
            if weight == 1:
                recipe["targets"]["fan_energy"]["members"] = recipe["targets"]["fan_energy"]["members"][1:]
                del recipe["components"]["fan_energy__hurdle_base"]
            write_json(OUT / "candidate_recipe.json", recipe)
            summary["candidate_recipe_sha256"] = sha(OUT / "candidate_recipe.json")
    write_json(OUT / "metrics.json", reports)
    write_json(OUT / "selection.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "selfcheck.json", selfcheck())
    path = OUT / "plan.json"
    if args.plan_only:
        declared = declaration()
        declared["declared_utc"] = datetime.now(timezone.utc).isoformat()
        if path.exists():
            existing = json.loads(path.read_text())
            declared["declared_utc"] = existing["declared_utc"]
            assert existing == declared, "Refusing to change existing declaration"
        else:
            write_json(path, declared)
        print(path)
        return
    if not args.run or not path.exists():
        parser.error("Freeze --plan-only, then run --run")
    plan = json.loads(path.read_text())
    assert sha(Path(__file__)) == plan["script_sha256"], "Source changed after declaration"
    for rel, expected in plan["source_sha256"].items():
        assert sha(ROOT / rel) == expected, f"Changed input: {rel}"
    run(plan)
    for rel, expected in plan["source_sha256"].items():
        assert sha(ROOT / rel) == expected, f"Input mutated during analysis: {rel}"
    write_json(OUT / "input_immutability.json", {"all_before_after_hashes_match": True, "input_files": len(plan["source_sha256"]),
               "plan_sha256": sha(path), "script_sha256": sha(Path(__file__))})


if __name__ == "__main__":
    main()
