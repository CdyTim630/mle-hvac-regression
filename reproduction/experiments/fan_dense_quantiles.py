"""Predeclared positive-fan quantile densification, with immutable source heads.

Only April/September development is supported here. May/July held-month scores
are reserved for a later, fixed-setting forward confirmation. Existing source
models, the frozen v4 recipe, and other targets are never changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_hvac as core
from experiments.hurdle import load_features, mixture_median, params

OUT = ROOT / "experiments/results/fan_dense_quantiles"
OLD_LEVELS = [.1, .3, .5]
NEW_LEVELS = [.05, .2, .4]
LEVELS = sorted(OLD_LEVELS + NEW_LEVELS)
FOLDS = {"april": ("2017-04-01", "2017-05-01"),
         "september": ("2017-09-01", "2017-10-01")}
THREADS = 3
ROUNDS = 3000
PATIENCE = 150


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def source_files(fold, family):
    directory = ROOT / "experiments/results/hurdle" / family
    models = directory / "models" / fold
    result = {"ids": directory / f"{fold}_id.npy",
              "probability": directory / f"{fold}_fan_energy_probability.npy",
              "quantiles": directory / f"{fold}_fan_energy_quantiles.npy",
              "prediction": directory / f"{fold}_prediction.npy",
              "configuration": directory / "configuration.json",
              "metrics": directory / "metrics.json",
              "classifier": models / "fan_energy_classifier.txt"}
    for alpha in OLD_LEVELS:
        result[f"q{alpha}"] = models / f"fan_energy_q{alpha}.txt"
    if family == "thermal_long" and fold == "september":
        extended = ROOT / "experiments/results/hurdle/thermal_fan_q50_4000"
        result.update(quantiles=extended / "september_fan_energy_quantiles.npy",
                      prediction=extended / "september_fan_energy_prediction.npy",
                      q0_5_metadata=extended / "fit.json",
                      extended_ids=extended / "september_id.npy")
        result["q0.5"] = extended / "fan_energy_q0.5.txt"
    return result


def make_declaration():
    signature_path = ROOT / "experiments/cache/frozen_runner_cache_manifest.json"
    signature = json.loads(signature_path.read_text())
    for name, expected in signature.items():
        assert sha(ROOT / name) == expected, f"Stale cache source: {name}"
    recipe_path = ROOT / "experiments/recipes/frozen_v4.json"
    recipe = json.loads(recipe_path.read_text())
    spec = recipe["components"]["fan_energy__hurdle_thermal_q50_3993"]
    assert spec["rounds"] == {"classifier": 600, "0.1": 456, "0.3": 1782, "0.5": 3993}
    assert recipe["energy_quantum"] == .25 and recipe["neural"]["weights"][3] == 0
    files = {}
    for fold in FOLDS:
        for family in ["base", "thermal_long"]:
            for path in source_files(fold, family).values():
                files[str(path.relative_to(ROOT))] = sha(path)
    for fold, reference in {
        "april": "experiments/results/hurdle/thermal_long/april_v3_fan_only_predictions.npy",
        "september": "experiments/results/hurdle/thermal_fan_q50_4000/september_extended_q05_predictions.npy",
    }.items():
        files[reference] = sha(ROOT / reference)
    source_paths = [Path(__file__), ROOT / "train_hvac.py", ROOT / "train_optimized.py",
                    ROOT / "experiments/hurdle.py", ROOT / "experiments/feature_search.py"]
    declaration = {
        "version": 1, "purpose": "Thermal positive fan quantile densification only",
        "development_folds": FOLDS, "reserved_forward_confirmation_months": ["may", "july"],
        "reserved_month_note": "May/July may be training data for later folds; their held-month scores are not read here.",
        "already_inspected_robustness_folds": ["march", "august", "february_retrospective"],
        "old_levels": OLD_LEVELS, "new_levels": NEW_LEVELS, "dense_levels": LEVELS,
        "predeclared_ablation": {"name": "only_q0.4", "levels": [.1, .3, .4, .5],
                                 "purpose": "Separate q0.4 benefit from q0.05/q0.2 effects; no added model fit."},
        "maximum_rounds": ROUNDS, "early_stopping_patience": PATIENCE,
        "selection": "Each new head minimizes positive-validation pinball; no joint mixture weight tuning.",
        "cap_note": "A head reaching the cap is reported as not established to have converged; no automatic cap extension.",
        "parameters": params(SimpleNamespace(threads=THREADS), "quantile"),
        "features": spec["features"], "categorical_features": spec["categorical_features"],
        "control_rounds": {
            "april": {"classifier": 268, "0.1": 462, "0.3": 537, "0.5": 1086},
            "september": spec["rounds"]},
        "control_note": "April uses its selected thermal_long heads and is a matching development control, not a fixed-v4 replay. September uses the v4-compatible 3993 q.5 head.",
        "finalization": {"base_weight": .5, "thermal_weight": .5, "cap": 30, "energy_quantum": .25},
        "slices": {"cold": "Outdoor_Temperature < 50 F", "unseen": "0 observed pre-cutoff fan labels",
                   "short_history": "0 <= observed pre-cutoff fan labels < 672 (14 complete half-hour days)",
                   "established": "at least 672 observed pre-cutoff fan labels"},
        "feature_signature": signature, "recipe_sha256": sha(recipe_path),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
        "cache_sha256": {name: sha(ROOT / "experiments/cache" / name) for name in
                         ["train.pkl", "train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl"]},
        "immutable_input_sha256": files,
        "environment": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    # JSON stores tuple fold bounds as lists; normalize before strict reload equality.
    declaration = json.loads(json.dumps(declaration))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "declaration.json"
    if path.exists():
        assert json.loads(path.read_text()) == declaration, "Changed source/spec: use a separately declared experiment"
    else:
        write_json(path, declaration)
        write_json(OUT / "declared_at.json", {"utc": datetime.now(timezone.utc).isoformat()})
        snapshot = OUT / "source_snapshot"
        for source in source_paths:
            dest = snapshot / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    return declaration


def read_control(fold, family, valid, xv, declaration):
    files = source_files(fold, family)
    ids = valid.id.to_numpy()
    np.testing.assert_array_equal(ids, np.load(files["ids"]))
    if "extended_ids" in files:
        np.testing.assert_array_equal(ids, np.load(files["extended_ids"]))
    config = json.loads(files["configuration"].read_text())
    feature_names = config["features"]
    if family == "thermal_long":
        assert feature_names == declaration["features"]
    levels = config["levels"]
    assert levels == OLD_LEVELS
    counts = json.loads(files["metrics"].read_text())[fold]["rounds"]["fan_energy"].copy()
    if family == "thermal_long" and fold == "september":
        counts["0.5"] = json.loads(files["q0_5_metadata"].read_text())["best_iteration"]
    if family == "thermal_long":
        assert counts == declaration["control_rounds"][fold]
    p = np.load(files["probability"])
    q = np.load(files["quantiles"])
    assert p.shape == (len(valid),) and q.shape == (len(valid), 3)
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((p >= 0) & (p <= 1)).all()
    # Replaying saved models catches stale or reordered prediction arrays, beyond ID-file checks.
    replay = {}
    for head, count, expected in [("classifier", counts["classifier"], p),
                                 *[(f"q{a}", counts[str(a)], q[:, j]) for j, a in enumerate(OLD_LEVELS)]]:
        model = lgb.Booster(model_file=str(files[head]))
        assert model.feature_name() == feature_names and model.num_trees() == count
        actual = model.predict(xv[feature_names], num_threads=THREADS)
        maximum = float(np.max(np.abs(expected - actual)))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        replay[head] = {"rounds": count, "maximum_prediction_difference": maximum,
                        "model_sha256": sha(files[head])}
        del model
    result = mixture_median(p, q, OLD_LEVELS)
    stored = np.load(files["prediction"])
    stored = stored[:, 3] if stored.ndim == 2 else stored
    np.testing.assert_allclose(result, stored, rtol=1e-12, atol=1e-12)
    return p, q, result, replay


def conditional_pinball(y, pred, alpha):
    residual = y - pred
    return float(np.maximum(alpha * residual, (alpha - 1) * residual).mean())


def paired_interval(valid, y, control, candidate, observed):
    delta = np.abs(candidate[observed] - y[observed]) - np.abs(control[observed] - y[observed])
    grouped = pd.DataFrame({"household_id": valid.loc[observed, "household_id"].to_numpy(),
                            "delta": delta}).groupby("household_id").delta.agg(["sum", "count"])
    rng = np.random.default_rng(20261008)
    draws = rng.integers(0, len(grouped), size=(4000, len(grouped)))
    samples = grouped["sum"].to_numpy()[draws].sum(axis=1) / grouped["count"].to_numpy()[draws].sum(axis=1)
    return {"fan_mae_delta": float(delta.mean()), "weighted_score_delta": float(.2 * delta.mean()),
            "fan_delta_95pct": np.quantile(samples, [.025, .975]).tolist(),
            "households": len(grouped), "replicates": 4000,
            "note": "Conditional on selected predictions; ignores repeated development selection."}


def evaluate(fold, valid, fit, p, old_q, new_q, base, directory):
    old_thermal = mixture_median(p, old_q, OLD_LEVELS)
    columns = {a: old_q[:, j] for j, a in enumerate(OLD_LEVELS)}
    columns.update(new_q)
    dense_q = np.column_stack([columns[a] for a in LEVELS])
    candidate_thermal = mixture_median(p, dense_q, LEVELS)
    q4_levels = [.1, .3, .4, .5]
    q4_thermal = mixture_median(p, np.column_stack([columns[a] for a in q4_levels]), q4_levels)
    control = np.round(np.clip(.5 * base + .5 * old_thermal, 0, 30) / .25) * .25
    candidate = np.round(np.clip(.5 * base + .5 * candidate_thermal, 0, 30) / .25) * .25
    q4_candidate = np.round(np.clip(.5 * base + .5 * q4_thermal, 0, 30) / .25) * .25
    reference_path = (ROOT / "experiments/results/hurdle/thermal_long/april_v3_fan_only_predictions.npy"
                      if fold == "april" else ROOT / "experiments/results/hurdle/thermal_fan_q50_4000/september_extended_q05_predictions.npy")
    reference = np.load(reference_path)
    assert reference.shape == (len(valid), 4)
    np.testing.assert_array_equal(control, reference[:, 3])
    prediction = reference.copy()
    prediction[:, 3] = candidate
    q4_prediction = reference.copy()
    q4_prediction[:, 3] = q4_candidate
    np.testing.assert_array_equal(prediction[:, :3], reference[:, :3])
    counts = fit.loc[fit.fan_energy.notna()].groupby("household_id").size()
    history = valid.household_id.map(counts).fillna(0).to_numpy()
    y = valid.fan_energy.to_numpy()
    observed = np.isfinite(y)
    slices = {"overall": np.ones(len(valid), dtype=bool),
              "cold": valid.Outdoor_Temperature.lt(50).to_numpy(),
              "unseen": history == 0, "seen": history > 0,
              "short_history": history < 672, "established": history >= 672}
    metrics = {"fold": fold, "slices": {},
               "control_overall": core.score(valid, reference), "candidate_overall": core.score(valid, prediction),
               "paired_comparison": paired_interval(valid, y, control, candidate, observed),
               "old_quantile_crossing_fraction": float((np.diff(old_q, axis=1) < 0).any(axis=1).mean()),
               "dense_quantile_crossing_fraction": float((np.diff(dense_q, axis=1) < 0).any(axis=1).mean()),
               "changed_final_rows": int((candidate != control).sum()), "other_three_targets_bitwise_unchanged": True}
    metrics["only_q0.4"] = {"overall": core.score(valid, q4_prediction),
                            "paired_comparison": paired_interval(valid, y, control, q4_candidate, observed),
                            "slices": {}}
    for name, mask in slices.items():
        take = mask & observed
        if not take.any():
            metrics["slices"][name] = {"observed_rows": 0}
            metrics["only_q0.4"]["slices"][name] = {"observed_rows": 0}
            continue
        old_mae = float(np.abs(control[take] - y[take]).mean())
        new_mae = float(np.abs(candidate[take] - y[take]).mean())
        metrics["slices"][name] = {"observed_rows": int(take.sum()),
            "households": int(valid.loc[take, "household_id"].nunique()),
            "control_fan_mae": old_mae, "candidate_fan_mae": new_mae, "fan_mae_delta": new_mae - old_mae,
            "weighted_delta_from_fan": .2 * (new_mae - old_mae),
            "control_thermal_component_mae": float(np.abs(old_thermal[take] - y[take]).mean()),
            "candidate_thermal_component_mae": float(np.abs(candidate_thermal[take] - y[take]).mean())}
        q4_mae = float(np.abs(q4_candidate[take] - y[take]).mean())
        metrics["only_q0.4"]["slices"][name] = {"observed_rows": int(take.sum()),
            "control_fan_mae": old_mae, "candidate_fan_mae": q4_mae,
            "fan_mae_delta": q4_mae - old_mae, "weighted_delta_from_fan": .2 * (q4_mae - old_mae),
            "candidate_thermal_component_mae": float(np.abs(q4_thermal[take] - y[take]).mean())}
    for filename, array in {"ids.npy": valid.id.to_numpy(), "dense_quantiles.npy": dense_q,
                            "thermal_prediction.npy": candidate_thermal, "control_fan.npy": control,
                            "fan_prediction.npy": candidate, "predictions.npy": prediction,
                            "only_q0.4_fan_prediction.npy": q4_candidate,
                            "only_q0.4_predictions.npy": q4_prediction,
                            "training_history_rows.npy": history}.items():
        assert np.isfinite(array).all()
        np.save(directory / filename, array)
    assert (prediction[:, 1:] >= 0).all()
    write_json(directory / "metrics.json", metrics)
    print(json.dumps({"fold_finished": fold, **metrics}, indent=2), flush=True)
    return metrics


def frozen_candidates():
    """Export both predeclared candidates; later confirmation cannot select rounds."""
    heads_path = OUT / "september/heads.json"
    if not heads_path.exists():
        return
    heads = json.loads(heads_path.read_text())
    for label, additions in [("dense", NEW_LEVELS), ("only_q0.4", [.4])]:
        recipe = json.loads((ROOT / "experiments/recipes/frozen_v4.json").read_text())
        old_key = "fan_energy__hurdle_thermal_q50_3993"
        key = "fan_energy__hurdle_thermal_" + label
        spec = recipe["components"].pop(old_key)
        spec["source"] = "fan_dense_quantiles/" + label
        spec["levels"] = sorted(OLD_LEVELS + additions)
        spec["rounds"].update({str(a): heads[str(a)]["selected_rounds"] for a in additions})
        recipe["components"][key] = spec
        for member in recipe["targets"]["fan_energy"]["members"]:
            if member["component"] == old_key:
                member["component"] = key
        recipe["description"] = f"Unselected candidate: fixed v4 + thermal fan {label}; September-selected added-head rounds."
        recipe["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        recipe["candidate_declaration_sha256"] = sha(OUT / "declaration.json")
        filename = "candidate_recipe.json" if label == "dense" else "candidate_q4_recipe.json"
        destination = OUT / filename
        if destination.exists():
            old = json.loads(destination.read_text())
            recipe["frozen_at_utc"] = old["frozen_at_utc"]
            assert recipe == old
        else:
            write_json(destination, recipe)


def fit_fold(fold, raw, features, declaration, predict_only):
    start, end = FOLDS[fold]
    cutoff = pd.Timestamp(start, tz="UTC")
    fm = raw.timestamp.lt(cutoff)
    vm = raw.timestamp.ge(cutoff) & raw.timestamp.lt(pd.Timestamp(end, tz="UTC"))
    fit = raw.loc[fm]
    valid = raw.loc[vm].reset_index(drop=True)
    xv = features.loc[vm].reset_index(drop=True)
    positive = fm & raw.fan_energy.gt(0)
    vp = valid.fan_energy.gt(0).to_numpy()
    directory = OUT / fold
    directory.mkdir(parents=True, exist_ok=True)
    core.log(f"{fold}: verify immutable control heads on {len(valid):,} validation rows")
    _, _, base, base_replay = read_control(fold, "base", valid, xv, declaration)
    p, q, _, thermal_replay = read_control(fold, "thermal_long", valid, xv, declaration)
    write_json(directory / "control_replay.json", {"base": base_replay, "thermal": thermal_replay})
    training_x = features.loc[positive]
    training_y = raw.loc[positive, "fan_energy"]
    ds = None
    vs = None
    predictions = {}
    manifests = {}
    for alpha in NEW_LEVELS:
        model_path = directory / f"q{alpha}.txt"
        manifest_path = directory / f"q{alpha}_manifest.json"
        par = dict(declaration["parameters"], alpha=alpha)
        contract = {"alpha": alpha, "parameters": par, "maximum_rounds": ROUNDS, "patience": PATIENCE,
                    "feature_names": list(features.columns), "categorical_features": core.CATEGORICAL,
                    "declaration_sha256": sha(OUT / "declaration.json"), "fold": fold,
                    "training_positive_ids_sha256": array_sha(raw.loc[positive, "id"].to_numpy()),
                    "training_positive_labels_sha256": array_sha(training_y.to_numpy()),
                    "validation_ids_sha256": array_sha(valid.id.to_numpy()),
                    "validation_positive_labels_sha256": array_sha(valid.loc[vp, "fan_energy"].to_numpy()),
                    "training_positive_rows": int(positive.sum()), "validation_positive_rows": int(vp.sum())}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            assert manifest["contract"] == contract and sha(model_path) == manifest["model_sha256"]
            model = lgb.Booster(model_file=str(model_path))
            assert model.feature_name() == list(features.columns)
            assert model.num_trees() == manifest["selected_rounds"]
            core.log(f"{fold} q{alpha}: replay {model.num_trees()} saved rounds")
        else:
            if predict_only:
                raise FileNotFoundError(f"Predict-only cannot fit missing head: {manifest_path}")
            assert not model_path.exists(), f"Partial model exists without manifest: {model_path}"
            if ds is None:
                ds = lgb.Dataset(training_x, label=training_y, categorical_feature=core.CATEGORICAL)
                vs = lgb.Dataset(xv.iloc[vp], label=valid.loc[vp, "fan_energy"], reference=ds)
            history = {}
            started = time.monotonic()
            core.log(f"{fold} q{alpha}: {positive.sum():,} positive rows; max{ROUNDS}/patience{PATIENCE}/threads{THREADS}")
            model = lgb.train(par, ds, num_boost_round=ROUNDS, valid_sets=[vs], valid_names=["positive_validation"],
                              callbacks=[lgb.early_stopping(PATIENCE, verbose=True),
                                         lgb.record_evaluation(history), lgb.log_evaluation(250)])
            model.save_model(str(model_path))
            evaluated = len(history["positive_validation"]["quantile"])
            manifest = {"contract": contract, "selected_rounds": model.best_iteration,
                        "evaluated_rounds": evaluated, "early_stopping_triggered": evaluated < ROUNDS,
                        "cap_reached": evaluated == ROUNDS,
                        "selected_positive_pinball": model.best_score["positive_validation"]["quantile"],
                        "elapsed_seconds": time.monotonic() - started, "model_sha256": sha(model_path)}
            write_json(directory / f"q{alpha}_history.json", history)
            write_json(manifest_path, manifest)
        predicted = model.predict(xv, num_threads=THREADS)
        assert predicted.shape == (len(valid),) and np.isfinite(predicted).all()
        calculated = conditional_pinball(valid.loc[vp, "fan_energy"].to_numpy(), predicted[vp], alpha)
        assert abs(calculated - manifest["selected_positive_pinball"]) < 1e-8
        np.save(directory / f"q{alpha}_prediction.npy", predicted)
        predictions[alpha] = predicted
        manifests[str(alpha)] = manifest
        core.log(f"{fold} q{alpha} complete: selected={manifest['selected_rounds']}, pinball={calculated:.9f}, cap={manifest['cap_reached']}")
        del model
    metrics = evaluate(fold, valid, fit, p, q, predictions, base, directory)
    write_json(directory / "heads.json", manifests)
    files = [path for path in directory.iterdir() if path.suffix in [".npy", ".txt", ".json"] and path.name != "artifacts.json"]
    write_json(directory / "artifacts.json", {path.name: sha(path) for path in files})
    del ds, vs, training_x, xv
    gc.collect()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    args = parser.parse_args()
    declaration = make_declaration()
    if args.prepare_only:
        print(f"Saved and verified declaration: {OUT / 'declaration.json'}")
        return
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    features = load_features("train", "thermal")
    assert raw.index.equals(features.index) and raw.id.is_unique
    assert list(features.columns) == declaration["features"]
    reports = {}
    status = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "folds": args.folds,
              "predict_only": args.predict_only, "declaration_sha256": sha(OUT / "declaration.json")}
    write_json(OUT / "run.json", {**status, "status": "running"})
    try:
        for fold in args.folds:
            reports[fold] = fit_fold(fold, raw, features, declaration, args.predict_only)
            write_json(OUT / "metrics.json", reports)
        frozen_candidates()
        for path, expected in declaration["immutable_input_sha256"].items():
            assert sha(ROOT / path) == expected, f"Source changed during experiment: {path}"
        write_json(OUT / "run.json", {**status, "status": "complete",
                   "finished_at_utc": datetime.now(timezone.utc).isoformat(), "source_inputs_unchanged": True})
    except Exception as error:
        write_json(OUT / "run.json", {**status, "status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
