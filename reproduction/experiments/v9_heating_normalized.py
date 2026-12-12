"""Fixed heating demand-normalized quantiles; isolated, label-safe development.

Existing heating occurrence is shared by control and candidate. Conditional
positive quantiles transform Y to Y / D and use weight D, preserving pinball
loss in original energy units: D * rho(Y/D - q) = rho(Y - D*q).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features, mixture_median
from train_optimized import file_digest

OUT = ROOT / "experiments/results/optimization_v9/heating_normalized"
TARGET = "heating_energy"
LEVELS = [.1, .3, .5]
ROUNDS = {"classifier": 580, "0.1": 91, "0.3": 299, "0.5": 538}
FOLDS = {"april": ("2017-04-01", "2017-05-01"),
         "september": ("2017-09-01", "2017-10-01"),
         "winter": ("2017-02-01", "2017-03-01")}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def demand(x):
    heat = x.Indoor_HeatSetpoint.fillna(x.Indoor_HeatSetpoint_ewm_24).fillna(65.)
    result = np.maximum(heat.to_numpy(float) - x.Outdoor_Temperature_ewm_24.to_numpy(float), 5.)
    assert np.isfinite(result).all() and (result >= 5).all()
    return result


def model_head(path, xx, label, xv, params, rounds, cats, weights, predict_only):
    """Prediction labels never enter this helper; all preprocessing is fixed."""
    if predict_only:
        assert path.exists(), path
    if path.exists():
        model = lgb.Booster(model_file=str(path))
    else:
        ds = lgb.Dataset(xx, label=label, weight=weights, categorical_feature=cats)
        model = lgb.train(params, ds, num_boost_round=rounds)
        model.save_model(str(path))
        del ds
    assert model.num_trees() == rounds and model.feature_name() == list(xx.columns)
    pred = model.predict(xv, num_threads=params["num_threads"])
    del model
    gc.collect()
    return pred


def existing_baseline(fold, ids, spec):
    if fold == "september":
        return None
    tag = "thermal_noannual" if fold == "april" else "thermal_noannual_cold_transfer"
    name = "april" if fold == "april" else "cold_transfer"
    folder = ROOT / "experiments/results/hurdle" / tag
    assert np.array_equal(np.load(folder / f"{name}_id.npy"), ids)
    assert json.loads((folder / "metrics.json").read_text())[name]["rounds"][TARGET] == ROUNDS
    assert json.loads((folder / "configuration.json").read_text())["features"] == spec["features"]
    models = {}
    for head, count in ROUNDS.items():
        suffix = "classifier" if head == "classifier" else f"q{head}"
        path = folder / "models" / name / f"{TARGET}_{suffix}.txt"
        model = lgb.Booster(model_file=str(path))
        assert model.num_trees() == count and model.feature_name() == spec["features"]
        models[str(path.relative_to(ROOT))] = file_digest(path)
    p = np.load(folder / f"{name}_{TARGET}_probability.npy")
    q = np.load(folder / f"{name}_{TARGET}_quantiles.npy")
    return p, q, models


def score(valid, pred, fit):
    y = valid[TARGET].to_numpy(float)
    observed = np.isfinite(y)
    cold_counts = fit.assign(cold=fit.Outdoor_Temperature.lt(50)).groupby("household_id").cold.sum()
    slices = {"overall": observed,
              "outdoor_below30": observed & valid.Outdoor_Temperature.lt(30).to_numpy(),
              "outdoor_below50": observed & valid.Outdoor_Temperature.lt(50).to_numpy(),
              "new_household": observed & ~valid.household_id.isin(fit.household_id).to_numpy(),
              "fit_cold_rows_below336": observed & valid.household_id.map(cold_counts).fillna(0).lt(336).to_numpy(),
              "truth_positive": observed & (y > 0), "truth_zero": observed & (y == 0)}
    return {name: {"rows": int(mask.sum()),
                   "mae": float(np.abs(y[mask] - pred[mask]).mean()) if mask.any() else None}
            for name, mask in slices.items()}


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    recipe_path = ROOT / "experiments/recipes/frozen_v4.json"
    recipe = json.loads(recipe_path.read_text())
    spec = recipe["components"]["heating_energy__hurdle_thermal_noannual"]
    assert spec["rounds"] == ROUNDS and len(spec["features"]) == 139
    assert recipe["neural"]["weights"][2] == 0
    assert recipe["targets"][TARGET] == {
        "members": [{"component": "heating_energy__hurdle_thermal_noannual", "weight": 1.}],
        "local_weight": 0, "zero_threshold": 0, "cap": 60}
    assert recipe["energy_quantum"] == .25
    cache = ROOT / "experiments/cache"
    signature_path = cache / "frozen_runner_cache_manifest.json"
    signature = json.loads(signature_path.read_text())
    for rel, expected in signature.items():
        assert file_digest(ROOT / rel) == expected, rel
    sources = [recipe_path, signature_path, Path(__file__), ROOT / "train_optimized.py",
               ROOT / "experiments/hurdle.py", cache / "train.pkl", cache / "train_features.pkl",
               cache / "extra_features_train.pkl", cache / "thermal_features_train.pkl"]
    source_hashes = {str(p.relative_to(ROOT)): file_digest(p) for p in sources}
    parameters = dict(spec["parameters"], num_threads=args.threads)
    plan = {"hypothesis": "Positive heating magnitude can extrapolate with a deterministic temperature-demand factor while occurrence remains unchanged.",
            "demand": "D=max(H-Outdoor_Temperature_ewm_24,5.0); H=Indoor_HeatSetpoint, missing->Indoor_HeatSetpoint_ewm_24, missing->65F",
            "transformed_target": "Y / D for positive fitting labels only",
            "sample_weight": "D exactly; no normalization. Preserves original-energy pinball loss under deterministic scaling.",
            "rounds": ROUNDS, "levels": LEVELS, "features": spec["features"],
            "parameters": parameters, "neural_heating_weight": 0,
            "early_stopping": False, "blend_weight_search": False,
            "baseline": "April and winter saved580/91/299/538; September matched fixed580/91/299/538 control is fit in this isolated folder because historic September180/40/165/943 differs.",
            "deployment_recipe_baseline_identity": "v4 heating is100% this fixed thermal_noannual component, no local model, no threshold, neural weight0, cap60 and quantum0.25. Therefore the matched control is exactly the full current deployed heating recipe, not a weaker comparator.",
            "postprocess": "Same v4 clip[0,60], nearest0.25. Same shared binary probability.",
            "development": ["april", "september"],
            "development_gates": {"both_target_mae_deltas_le": 0., "mean_weighted_delta_le": -.001},
            "winter": "Only after development passes; fitApril–Sep, evaluateFebruary; require targetMAEdelta<=0. Retrospective seasonal diagnostic, not forward holdout.",
            "no_scope_expansion": "No new weights, floors, rounds, thresholds, or partial-head rescue based on results.",
            "source_hashes": source_hashes, "lightgbm": lgb.__version__}
    plan_path = OUT / "plan.json"
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == plan, "Frozen plan mismatch"
    else:
        save(plan_path, plan)
    if args.plan_only:
        print("FROZEN", file_digest(plan_path), flush=True)
        return
    raw = pd.read_pickle(cache / "train.pkl")
    x = load_features("train", "thermal", noannual=True)
    assert x.index.equals(raw.index) and list(x.columns) == spec["features"]
    all_demand = demand(x)
    for fold in args.folds:
        if fold == "winter":
            selection = json.loads((OUT / "selection.json").read_text())
            assert selection["accepted_development"], "Development failed; winter disabled"
        start, end = [pd.Timestamp(s, tz="UTC") for s in FOLDS[fold]]
        fm = raw.timestamp.lt(start) if fold != "winter" else raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC"))
        vm = raw.timestamp.ge(start) & raw.timestamp.lt(end)
        assert not (fm & vm).any()
        fit, valid = raw.loc[fm].reset_index(drop=True), raw.loc[vm].reset_index(drop=True)
        xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
        fd, vd = all_demand[fm], all_demand[vm]
        observed = fit[TARGET].notna().to_numpy()
        positive = observed & fit[TARGET].gt(0).to_numpy()
        directory = OUT / fold
        directory.mkdir(parents=True, exist_ok=True)
        modeldir = directory / "models"
        modeldir.mkdir(exist_ok=True)
        weights = fd[positive]
        labels = fit.loc[positive, TARGET].to_numpy(float)
        manifest = {"plan_sha256": file_digest(plan_path), "fold": fold,
                    "fit_ids_sha256": digest(fit.id), "fit_labels_sha256": digest(fit[TARGET]),
                    "valid_ids_sha256": digest(valid.id), "positive_fit_ids_sha256": digest(fit.loc[positive, "id"]),
                    "positive_target_sha256": digest(labels), "positive_transformed_target_sha256": digest(labels / weights),
                    "positive_demand_and_weight_sha256": digest(weights),
                    "validation_demand_sha256": digest(vd),
                    "fit_rows": len(fit), "observed_fit_rows": int(observed.sum()), "positive_fit_rows": int(positive.sum()),
                    "evaluation_rows": len(valid), "feature_count": xx.shape[1]}
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text()) == manifest
        else:
            assert not args.predict_only
            save(manifest_path, manifest)
        np.save(directory / "ids.npy", valid.id.to_numpy())
        np.save(directory / "positive_fit_ids.npy", fit.loc[positive, "id"].to_numpy())
        np.save(directory / "positive_original_targets.npy", labels)
        np.save(directory / "positive_transformed_targets.npy", labels / weights)
        np.save(directory / "positive_demand_weights.npy", weights)
        np.save(directory / "validation_demand.npy", vd)
        started = time.monotonic()
        print(f"START {fold} fit={len(fit)} positive={positive.sum()}", flush=True)
        baseline = existing_baseline(fold, valid.id.to_numpy(), spec)
        if baseline is None:
            p = model_head(modeldir / "shared_classifier.txt", xx.loc[observed],
                           fit.loc[observed, TARGET].gt(0).astype(int), xv,
                           dict(parameters, objective="binary"), ROUNDS["classifier"],
                           spec["categorical_features"], None, args.predict_only)
            original_q = np.column_stack([model_head(modeldir / f"control_q{a}.txt", xx.loc[positive], labels,
                xv, dict(parameters, objective="quantile", alpha=a), ROUNDS[str(a)],
                spec["categorical_features"], None, args.predict_only) for a in LEVELS])
            provenance = {"isolated_matched_control": True}
        else:
            p, original_q, provenance = baseline
        new_ratio_q = np.column_stack([model_head(modeldir / f"normalized_q{a}.txt", xx.loc[positive], labels / weights,
            xv, dict(parameters, objective="quantile", alpha=a), ROUNDS[str(a)],
            spec["categorical_features"], weights, args.predict_only) for a in LEVELS])
        new_q = new_ratio_q * vd[:, None]
        baseline_raw = mixture_median(p, original_q, LEVELS)
        candidate_raw = mixture_median(p, new_q, LEVELS)
        base = np.round(np.clip(baseline_raw, 0, 60) * 4) / 4
        candidate = np.round(np.clip(candidate_raw, 0, 60) * 4) / 4
        assert np.isfinite(candidate).all() and (candidate >= 0).all()
        assert np.array_equal(base[p <= .5], candidate[p <= .5])
        arrays = {"probability": p, "original_quantiles": original_q, "normalized_ratio_quantiles": new_ratio_q,
                  "candidate_quantiles_original_units": new_q, "baseline_raw": baseline_raw,
                  "candidate_raw": candidate_raw, "baseline_prediction": base, "candidate_prediction": candidate}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            if args.predict_only:
                assert np.array_equal(np.load(path), array), f"Replay mismatch {path}"
            else:
                np.save(path, array)
        # Only here, after complete prediction, do evaluation labels enter scoring.
        report = {"fold": fold, "baseline_provenance": provenance,
                  "baseline": score(valid, base, fit), "candidate": score(valid, candidate, fit),
                  "baseline_raw": score(valid, baseline_raw, fit), "candidate_raw": score(valid, candidate_raw, fit)}
        delta = report["candidate"]["overall"]["mae"] - report["baseline"]["overall"]["mae"]
        report["delta_mae"] = delta
        report["weighted_delta"] = .2 * delta
        report["matched_transform_delta_mae"] = delta
        report["current_recipe_final_prediction_delta_mae"] = delta
        report["matched_control_equals_current_recipe_final_prediction"] = True
        if args.predict_only:
            assert json.loads((directory / "metrics.json").read_text()) == report
        else:
            save(directory / "metrics.json", report)
            save(directory / "timing.json", {"seconds": time.monotonic() - started,
                "completed_utc": datetime.now(timezone.utc).isoformat()})
        print(f"DONE {fold} baseline={report['baseline']['overall']['mae']:.12f} candidate={report['candidate']['overall']['mae']:.12f} delta={delta:+.12f}", flush=True)
        del xx, xv, fit, valid
        gc.collect()
    if all((OUT / f / "metrics.json").exists() for f in ["april", "september"]):
        reports = {f: json.loads((OUT / f / "metrics.json").read_text()) for f in ["april", "september"]}
        deltas = {f: r["delta_mae"] for f, r in reports.items()}
        mean = float(np.mean(list(deltas.values())) * .2)
        selection = {"plan_sha256": file_digest(plan_path), "target_deltas": deltas,
                     "mean_weighted_delta": mean,
                     "both_nonworse": all(d <= 0 for d in deltas.values()),
                     "mean_weighted_gate": mean <= -.001,
                     "accepted_development": all(d <= 0 for d in deltas.values()) and mean <= -.001}
        if args.predict_only:
            assert json.loads((OUT / "selection.json").read_text()) == selection
        else:
            save(OUT / "selection.json", selection)
        print(json.dumps(selection), flush=True)
    if args.predict_only:
        save(OUT / "replay_audit.json", {"passed": True, "folds": args.folds, "training_calls": 0,
            "plan_sha256": file_digest(plan_path), "all_saved_arrays_and_metrics_exact": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=list(FOLDS), default=["april", "september"])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.predict_only:
        def forbidden_training(*args, **kwargs):
            raise RuntimeError("Training is forbidden during replay")
        lgb.train = forbidden_training
    run(args)
