"""Fixed-round no-household-ID heating hurdle, in isolated development folds.

April is forward validation. February is a retrospective seasonal backcast
(fit April--September), not an honest forward score. May/July are not evaluated.
The fixed recipes below must be declared before observing either new error.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features, mixture_median
from train_optimized import component_prediction, file_digest

OUT = ROOT / "experiments/results/cross_household_hurdle"
TARGET = "heating_energy"
BASE_KEY = "heating_energy__hurdle_thermal_noannual"
ROUNDS = {"classifier": 580, "0.1": 91, "0.3": 299, "0.5": 538}
BASE_DIRS = {
    "april": "experiments/results/hurdle/thermal_noannual",
    "cold_transfer": "experiments/results/hurdle/thermal_noannual_cold_transfer",
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def array_digest(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def support_table(fit):
    """All counts and gating derive exclusively from outer fitting labels."""
    observed = fit[TARGET].notna()
    rows = fit.loc[observed, ["household_id", "Outdoor_Temperature", TARGET]].copy()
    rows["cold"] = rows.Outdoor_Temperature.lt(50).astype(int)
    rows["positive"] = rows[TARGET].gt(0).astype(int)
    return rows.groupby("household_id", observed=True).agg(
        observed_labels=(TARGET, "size"), cold_labels=("cold", "sum"),
        positive_labels=("positive", "sum"))


def support_groups(valid, support):
    counts = support.reindex(valid.household_id.to_numpy()).fillna(0)
    cold = counts.cold_labels.to_numpy()
    positive = counts.positive_labels.to_numpy()
    # One week of cold half-hour intervals and one day's positive intervals.
    # Ample cold exposure with zero heating is evidence worth retaining: no
    # global fallback is imposed on these possibly unheated households.
    group = np.full(len(valid), "sufficient_positive", dtype="U32")
    group[(cold < 336) | ((positive > 0) & (positive < 48))] = "limited"
    group[(cold >= 336) & (positive == 0)] = "sufficient_zero"
    group[cold == 0] = "no_cold_exposure"
    weights = np.zeros(len(valid), dtype=float)
    weights[group == "no_cold_exposure"] = .5
    weights[group == "limited"] = .25
    return group, weights, counts.reset_index(drop=True)


def baseline(fold, valid, spec):
    """Read existing matching model artifacts; never predict/refit/write them."""
    folder = ROOT / BASE_DIRS[fold]
    ids_file = folder / f"{fold}_id.npy"
    assert np.array_equal(np.load(ids_file), valid.id.to_numpy())
    metadata = json.loads((folder / "metrics.json").read_text())[fold]
    assert metadata["rounds"][TARGET] == ROUNDS
    config = json.loads((folder / "configuration.json").read_text())
    assert config["features"] == spec["features"]
    inventory = {}
    for head, n_rounds in ROUNDS.items():
        suffix = "classifier" if head == "classifier" else f"q{head}"
        path = folder / "models" / fold / f"{TARGET}_{suffix}.txt"
        model = lgb.Booster(model_file=str(path))
        assert model.num_trees() == n_rounds
        assert model.feature_name() == spec["features"]
        inventory[str(path.relative_to(ROOT))] = {
            "sha256": file_digest(path), "rounds": model.num_trees()}
    p_file = folder / f"{fold}_{TARGET}_probability.npy"
    q_file = folder / f"{fold}_{TARGET}_quantiles.npy"
    probability = np.load(p_file)
    quantiles = np.load(q_file)
    assert probability.shape == (len(valid),)
    assert quantiles.shape == (len(valid), 3)
    result = mixture_median(probability, quantiles, spec["levels"])
    existing = np.load(folder / f"{fold}_prediction.npy")[:, 2]
    assert np.allclose(result, existing, atol=1e-5, rtol=1e-7)
    return result, {"source": BASE_DIRS[fold], "models": inventory,
                    "artifacts_sha256": {str(p.relative_to(ROOT)): file_digest(p)
                    for p in [ids_file, p_file, q_file]},
                    "reconstructed_from": "saved float64 probability and quantiles",
                    "saved_prediction_max_abs_difference": float(np.abs(result-existing).max())}


def evaluate(valid, prediction, slices):
    truth = valid[TARGET].to_numpy(dtype=float)
    observed = np.isfinite(truth)
    result = {}
    for name, selected in slices.items():
        mask = observed & np.asarray(selected, dtype=bool)
        if not mask.any():
            result[name] = {"rows": 0, "mae": None}
            continue
        error = np.abs(truth[mask] - prediction[mask])
        result[name] = {"rows": int(mask.sum()), "mae": float(error.mean()),
                        "weighted_score_contribution": float(.2 * error.mean()),
                        "truth_mean": float(truth[mask].mean()),
                        "prediction_mean": float(prediction[mask].mean()),
                        "predicted_positive_fraction": float((prediction[mask] > 0).mean())}
    return result


def make_plan(spec):
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "Removing explicit household ID may transfer heating response to homes with insufficient cold/positive label support.",
        "only_feature_change": "Remove household_id from 139 thermal_noannual features; retain all other 138, including schedule categories.",
        "rounds": ROUNDS, "early_stopping": False,
        "folds": {
            "april": {"fit": "timestamps before 2017-04-01", "evaluate": "2017-04-01 through 2017-04-30", "type": "forward development validation"},
            "cold_transfer": {"fit": "2017-04-01 through 2017-09-30", "evaluate": "2017-02-01 through 2017-02-28", "type": "retrospective seasonal backcast; not forward validation"}},
        "reserved_evaluations": ["may", "july"],
        "variants": {"baseline": 0, "no_id": 1, "blend_25": .25, "blend_50": .5,
                     "support_gated": "no-ID weight .5 with zero observed cold (<50F) labels; .25 with 1..335 cold labels or 1..47 positive labels; 0 for >=336 cold labels with zero positive labels, or sufficient cold and positive history"},
        "primary_postprocessing": "clip [0,60], then nearest 0.25 as existing v4; raw MAE also reported",
        "support_source": "only observed heating labels in each outer fitting split; never validation labels",
        "selection_limit": "No new weight or threshold grid; no fit uses evaluation labels for stopping. February is an exploratory seasonal stress diagnostic, never averaged with forward validation.",
        "candidate_spec": spec,
    }


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    recipe_file = ROOT / "experiments/recipes/frozen_v4.json"
    recipe = json.loads(recipe_file.read_text())
    original = recipe["components"][BASE_KEY]
    assert original["rounds"] == ROUNDS and len(original["features"]) == 139
    assert not {"year_sin", "year_cos"}.intersection(original["features"])
    spec = copy.deepcopy(original)
    spec["source"] = "cross_household_hurdle/no_id_heating"
    spec["features"].remove("household_id")
    spec["categorical_features"].remove("household_id")
    assert len(spec["features"]) == 138
    plan_file = OUT / "plan.json"
    plan = make_plan(spec)
    if plan_file.exists():
        prior = json.loads(plan_file.read_text())
        assert {k:v for k,v in prior.items() if k != "created_utc"} == {k:v for k,v in plan.items() if k != "created_utc"}, "Plan changed; use a separate experiment"
    else:
        save(plan_file, plan)
    if args.plan_only:
        print(json.dumps(plan, indent=2), flush=True)
        return
    cache = ROOT / "experiments/cache"
    # Read existing cache only; do not call checked_cache or ensure_cache.
    signature_file = cache / "frozen_runner_cache_manifest.json"
    signature = json.loads(signature_file.read_text())
    for relative, expected in signature.items():
        assert file_digest(ROOT / relative) == expected, f"Stale feature cache source: {relative}"
    feature_signature = dict(signature)
    feature_signature["experiment_script_sha256"] = file_digest(Path(__file__))
    feature_signature["frozen_v4_recipe_sha256"] = file_digest(recipe_file)
    raw = pd.read_pickle(cache / "train.pkl")
    X = load_features("train", "thermal", noannual=True)
    assert X.index.equals(raw.index) and list(X.columns) == original["features"]
    source_hashes = {str(p.relative_to(ROOT)): file_digest(p) for p in [
        cache / "train.pkl", cache / "train_features.pkl", cache / "extra_features_train.pkl",
        cache / "thermal_features_train.pkl", signature_file, recipe_file, Path(__file__)]}
    for fold in args.folds:
        begin = time.monotonic()
        if fold == "april":
            fit_mask = raw.timestamp.lt(pd.Timestamp("2017-04-01", tz="UTC"))
            valid_mask = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-05-01", tz="UTC"))
        else:
            fit_mask = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
            valid_mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
            valid_mask &= raw.household_id.isin(raw.loc[fit_mask, "household_id"].unique())
        assert not (fit_mask & valid_mask).any()
        fit = raw.loc[fit_mask].reset_index(drop=True)
        valid = raw.loc[valid_mask].reset_index(drop=True)
        XX = X.loc[fit_mask].reset_index(drop=True)
        XV = X.loc[valid_mask].reset_index(drop=True)
        directory = OUT / fold
        directory.mkdir(parents=True, exist_ok=True)
        base, baseline_provenance = baseline(fold, valid, original)
        support = support_table(fit)
        group, weights, counts = support_groups(valid, support)
        support.to_csv(directory / "fit_household_support.csv")
        print(f"Fit {fold}: {len(fit):,} rows, {fit[TARGET].notna().sum():,} labels, evaluate {len(valid):,}; rounds {ROUNDS}", flush=True)
        # Helper has no validation Dataset or stopping path. Labels are supplied
        # only in fit; valid target is deliberately removed from its argument.
        pred = component_prediction(spec, fit, valid.drop(columns=[TARGET]), XX, XV,
                                    directory / "models", args.threads,
                                    predict_only=args.predict_only, feature_signature=feature_signature)
        assert pred.shape == base.shape and np.isfinite(pred).all() and (pred >= 0).all()
        candidates = {"baseline": base, "no_id": pred,
                      "blend_25": .75 * base + .25 * pred,
                      "blend_50": .5 * base + .5 * pred,
                      "support_gated": (1 - weights) * base + weights * pred}
        slices = {"overall": np.ones(len(valid), dtype=bool),
                  "outdoor_lt30": valid.Outdoor_Temperature.lt(30),
                  "outdoor_30_to_lt50": valid.Outdoor_Temperature.ge(30) & valid.Outdoor_Temperature.lt(50),
                  "outdoor_ge50": valid.Outdoor_Temperature.ge(50),
                  "known_household": valid.household_id.isin(fit.household_id),
                  "new_household": ~valid.household_id.isin(fit.household_id),
                  "fit_no_positive_heat": counts.positive_labels.eq(0)}
        for label in ["no_cold_exposure", "limited", "sufficient_zero", "sufficient_positive"]:
            slices[f"support_{label}"] = group == label
        # Evaluation labels are touched only after predictions and rules exist.
        slices["truth_positive"] = valid[TARGET].gt(0)
        slices["truth_zero"] = valid[TARGET].eq(0)
        report = {"fold": fold, "diagnostic_type": plan["folds"][fold]["type"],
                  "fit_rows": len(fit), "evaluation_rows": len(valid),
                  "fit_id_sha256": array_digest(fit.id), "evaluation_id_sha256": array_digest(valid.id),
                  "fit_labels_sha256": array_digest(fit[TARGET]),
                  "plan_sha256": file_digest(plan_file), "input_source_hashes": source_hashes,
                  "baseline_provenance": baseline_provenance,
                  "candidate_spec": spec, "threads": args.threads,
                  "support_weight_counts": {str(v): int((weights == v).sum()) for v in [0, .25, .5]},
                  "raw": {}, "v4_processed": {}}
        flat = []
        for name, values in candidates.items():
            np.save(directory / f"{name}_raw.npy", values)
            processed = np.round(np.clip(values, 0, 60) / .25) * .25
            np.save(directory / f"{name}_v4_processed.npy", processed)
            for stage, chosen in [("raw", values), ("v4_processed", processed)]:
                metrics = evaluate(valid, chosen, slices)
                report[stage][name] = metrics
                for label, record in metrics.items():
                    flat.append(dict(variant=name, stage=stage, slice=label, **record))
        np.save(directory / "id.npy", valid.id.to_numpy())
        pd.DataFrame({"id": valid.id, "timestamp": valid.timestamp,
                      "household_id": valid.household_id, "Outdoor_Temperature": valid.Outdoor_Temperature,
                      "observed_heating": valid[TARGET], "support_group": group,
                      "no_id_weight": weights, **{f"fit_{c}": counts[c] for c in counts.columns}}).to_csv(directory / "evaluation_rows.csv.gz", index=False)
        report["model_sha256"] = {str(p.relative_to(ROOT)): file_digest(p) for p in sorted((directory / "models").glob("*.txt"))}
        report["elapsed_seconds"] = time.monotonic() - begin
        save(directory / "metrics.json", report)
        pd.DataFrame(flat).to_csv(directory / "metrics.csv", index=False)
        print(json.dumps({"fold": fold, "elapsed_seconds": report["elapsed_seconds"],
                          "v4_processed_mae": {name: result["overall"]["mae"] for name, result in report["v4_processed"].items()}}, indent=2), flush=True)
        del fit, valid, XX, XV
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=["april", "cold_transfer"], default=["april", "cold_transfer"])
    parser.add_argument("--threads", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    run(parser.parse_args())
