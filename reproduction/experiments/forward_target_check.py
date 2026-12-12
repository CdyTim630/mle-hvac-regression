"""Predeclared May/July forward checks for frozen HVAC-only recipe changes.

Fit labels strictly before each month. Compare the same rows, fixed boosting
counts and final energy rounding. Scores are target MAEs and exact changes in
the competition score, not a fabricated four-target absolute score. Existing
production artifacts are read-only; new files live in --output-dir.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_optimized as runner

FOLDS = {"may": ("2017-05-01", "2017-06-01"),
         "july": ("2017-07-01", "2017-08-01")}


def save(path, value):
    runner.core.save_json(Path(path), value)


def manifest(spec, fit, signature):
    target = spec["target"]
    return {"spec": spec,
            "fit_ids_sha256": hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest(),
            "fit_labels_sha256": hashlib.sha256(fit[target].to_numpy().tobytes()).hexdigest(),
            "lightgbm": lgb.__version__, "feature_signature": signature}


def reusable_heads(spec, other):
    same = ("kind", "target", "anchor", "features", "categorical_features", "parameters")
    return spec["kind"] in {"hurdle", "fan_three_mass"} and all(spec.get(k) == other.get(k) for k in same)


def fit_component(spec, fit, valid, x, xv, directory, signature, threads, prior):
    """Copy only exact same-fold heads; added quantiles are fitted separately."""
    three_mass = spec["kind"] == "fan_three_mass"
    if spec["kind"] not in {"hurdle", "fan_three_mass"}:
        raise ValueError("Unsupported HVAC component")
    levels = np.asarray(spec["levels"], dtype=float)
    if three_mass and (spec["target"] != "fan_energy" or spec["levels"] != [.1, .3, .5, .7, .9]):
        raise ValueError("Three-mass fan recipe must use the declared interior quantiles")
    if not three_mass and (levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all()
            or levels[0] <= 0 or levels[-1] != .5 or not (np.diff(levels) > 0).all()):
        raise ValueError("Positive quantiles must increase strictly from above zero through 0.5")
    directory.mkdir(parents=True, exist_ok=True)
    expected = manifest(spec, fit, signature)
    meta = directory / "manifest.json"
    compatible = meta.exists() and json.loads(meta.read_text()) == expected
    if not compatible:
        meta.unlink(missing_ok=True)
    target = spec["target"]
    observed = fit[target].notna().to_numpy()
    positive = observed & fit[target].gt(0).to_numpy()
    if three_mass:
        if (fit.loc[observed, target].lt(0) | fit.loc[observed, target].gt(30)).any():
            raise ValueError("Three-mass training requires labels bounded by 0 and 30")
        positive &= fit[target].lt(30).to_numpy()
    xx, xp = x.loc[:, spec["features"]], xv.loc[:, spec["features"]]
    outputs, copied, trained = {}, {}, []
    for head in ["classifier", *map(str, spec["levels"])]:
        filename = "classifier.txt" if head == "classifier" else f"q{head}.txt"
        path = directory / filename
        if not (compatible and path.exists()):
            matched = None
            for other_spec, source in prior:
                if (reusable_heads(spec, other_spec)
                        and other_spec["rounds"].get(head) == spec["rounds"][head]
                        and (source / filename).is_file()):
                    if json.loads((source / "manifest.json").read_text()) != manifest(other_spec, fit, signature):
                        raise ValueError("Cannot reuse a component from a different training fold")
                    np.testing.assert_array_equal(np.load(source / "prediction_ids.npy"), valid.id)
                    matched = source / filename
                    break
            if matched is not None:
                shutil.copy2(matched, path)
                copied[head] = {"source": str(matched), "sha256": runner.file_digest(matched)}
            else:
                take = observed if head == "classifier" else positive
                y = fit.loc[take, target]
                label = y.gt(0).astype(int) if head == "classifier" else y
                if three_mass and head == "classifier":
                    label = np.where(y.eq(0), 0, np.where(y.eq(30), 2, 1))
                params = dict(spec["parameters"], num_threads=threads)
                params.update(objective="binary" if head == "classifier" else "quantile")
                if three_mass:
                    params.update(metric="multi_logloss" if head == "classifier" else "quantile")
                    if head == "classifier":
                        params.update(objective="multiclass", num_class=3)
                if head != "classifier":
                    params.pop("num_class", None)
                    params["alpha"] = float(head)
                else:
                    params.pop("alpha", None)
                ds = lgb.Dataset(xx.loc[take], label=label,
                                 categorical_feature=spec["categorical_features"])
                runner.core.log(f"{directory.parent.parent.name} {target} {head}: {spec['rounds'][head]} fixed rounds")
                model = lgb.train(params, ds, num_boost_round=spec["rounds"][head])
                model.save_model(str(path))
                trained.append(head)
                del ds, model
        model = lgb.Booster(model_file=str(path))
        tree_count = spec["rounds"][head] * (3 if three_mass and head == "classifier" else 1)
        if model.feature_name() != spec["features"] or model.num_trees() != tree_count:
            raise ValueError(f"Invalid persisted head: {path}")
        objective = model.params.get("objective")
        expected_objective = ("multiclass" if three_mass else "binary") if head == "classifier" else "quantile"
        if (objective != expected_objective
                or (head != "classifier" and not np.isclose(float(model.params["alpha"]), float(head)))):
            raise ValueError(f"Wrong objective or quantile level in persisted head: {path}")
        outputs[head] = model.predict(xp, num_threads=threads)
        del model
        gc.collect()
    q = np.column_stack([outputs[str(a)] for a in spec["levels"]])
    if three_mass:
        from experiments.fan_three_mass import three_mass_median
        pred = three_mass_median(outputs["classifier"], q)
    else:
        pred = runner.mixture_median(outputs["classifier"], q, spec["levels"])
    np.save(directory / "probability.npy", outputs["classifier"])
    np.save(directory / "quantiles.npy", q)
    np.save(directory / "predictions.npy", pred)
    np.save(directory / "prediction_ids.npy", valid.id.to_numpy())
    save(meta, expected)
    provenance = {"copied_exact_heads": copied, "trained_heads_this_run": trained,
                  "fixed_counts": True, "early_stopping": False}
    save(directory / "fit_provenance.json", provenance)
    if not (directory / "first_fit_provenance.json").exists():
        save(directory / "first_fit_provenance.json", provenance)
    return pred


def validate_isolated_change(baseline, candidate, targets):
    if baseline.get("neural") != candidate.get("neural"):
        raise ValueError("Neural recipe must remain unchanged")
    if baseline.get("energy_quantum") != candidate.get("energy_quantum"):
        raise ValueError("Global energy quantum must remain unchanged")
    for target in set(runner.core.TARGETS) - set(targets):
        first, second = baseline["targets"][target], candidate["targets"][target]
        if first != second:
            raise ValueError(f"Undeclared target change: {target}")
        for member in first["members"]:
            key = member["component"]
            if baseline["components"][key] != candidate["components"][key]:
                raise ValueError(f"Undeclared component change: {key}")


def predict_target(recipe, target, fit, valid, x, xv, folder, signature, threads, registry):
    cfg = recipe["targets"][target]
    if cfg.get("local_weight", 0) or recipe.get("neural", {}).get("weights", [0]*4)[runner.core.TARGETS.index(target)]:
        raise ValueError("This isolated target check requires no local/NN contribution")
    weights = np.asarray([m["weight"] for m in cfg["members"]], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("Mixture weights must be finite, nonnegative and sum to one")
    quantum = recipe.get("energy_quantum")
    if quantum is not None and (not np.isfinite(quantum) or quantum <= 0):
        raise ValueError("Energy quantum must be finite and positive")
    pred = np.zeros(len(valid))
    for member in cfg["members"]:
        spec = recipe["components"][member["component"]]
        if spec["target"] != target:
            raise ValueError("Wrong component target")
        key = runner.digest(spec)
        if key not in registry:
            destination = folder / "components" / key[:16]
            value = fit_component(spec, fit, valid, x, xv, destination, signature, threads,
                                  [(s, d) for s, d, _ in registry.values()])
            registry[key] = (spec, destination, value)
        pred += member["weight"] * registry[key][2]
    pred = np.clip(pred, 0, cfg.get("cap", np.inf))
    pred = np.where(pred < cfg.get("zero_threshold", 0), 0, pred)
    if quantum is not None:
        pred = np.round(pred / quantum) * quantum
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, default=ROOT / "experiments/recipes/frozen_v4.json")
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--targets", nargs="+", choices=["fan_energy", "heating_energy"], required=True)
    p.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.threads <= 3:
        p.error("Use at most 3 threads")
    baseline, candidate = [json.loads(path.read_text()) for path in [args.baseline, args.candidate]]
    validate_isolated_change(baseline, candidate, args.targets)
    declaration = {"baseline_sha256": runner.digest(baseline), "candidate_sha256": runner.digest(candidate),
                   "targets": args.targets, "folds": args.folds,
                   "source_sha256": runner.file_digest(Path(__file__)),
                   "three_mass_source_sha256": runner.file_digest(ROOT / "experiments/fan_three_mass.py"),
                   "policy": "Fixed recipe before new monthly scores; labels before fold start only; no early stopping"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen = args.output_dir / "declaration.json"
    if frozen.exists() and json.loads(frozen.read_text()) != declaration:
        raise ValueError("Use a new output directory for a changed declared comparison")
    save(frozen, declaration)
    signature = runner.checked_cache()
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    x = runner.load_features("train", "thermal")
    for fold in args.folds:
        start, end = [pd.Timestamp(s, tz="UTC") for s in FOLDS[fold]]
        tm = raw.timestamp.lt(start)
        vm = raw.timestamp.ge(start) & raw.timestamp.lt(end)
        fit, valid = [raw.loc[m].reset_index(drop=True) for m in [tm, vm]]
        xx, xv = [x.loc[m].reset_index(drop=True) for m in [tm, vm]]
        folder = args.output_dir / fold
        folder.mkdir(parents=True, exist_ok=True)
        registry, predictions = {}, {}
        # Produce both predictions before examining the held-month targets.
        for name, recipe in [("baseline", baseline), ("candidate", candidate)]:
            predictions[name] = {t: predict_target(recipe, t, fit, valid, xx, xv, folder,
                                      signature, args.threads, registry) for t in args.targets}
        report = {"comparison": declaration, "fold": fold, "training_rows": len(fit), "rows": len(valid),
                  "completed_utc": datetime.now(timezone.utc).isoformat(), "targets": {}}
        np.save(folder / "ids.npy", valid.id.to_numpy())
        for target in args.targets:
            observed_fit = fit.loc[fit[target].notna()]
            observed_counts = observed_fit.groupby("household_id").size()
            cold_counts = observed_fit.loc[observed_fit.Outdoor_Temperature.lt(50)].groupby("household_id").size()
            slices = {"overall": np.ones(len(valid), bool), "cold": valid.Outdoor_Temperature.lt(50).to_numpy(),
                      "short_history_lt672": valid.household_id.map(observed_counts).fillna(0).lt(672).to_numpy(),
                      "cold_support_lt100": valid.household_id.map(cold_counts).fillna(0).lt(100).to_numpy()}
            y = valid[target].to_numpy()
            reports = {}
            for label, select in slices.items():
                take = select & np.isfinite(y)
                first = float(np.abs(y[take] - predictions["baseline"][target][take]).mean()) if take.any() else None
                second = float(np.abs(y[take] - predictions["candidate"][target][take]).mean()) if take.any() else None
                reports[label] = {"rows": int(take.sum()), "baseline_mae": first, "candidate_mae": second,
                                  "weighted_score_delta": .2*(second-first) if take.any() else None}
            report["targets"][target] = reports
            for name in predictions:
                np.save(folder / f"{name}_{target}.npy", predictions[name][target])
        save(folder / "metrics.json", report)
        runner.core.log(json.dumps({t: report["targets"][t]["overall"] for t in args.targets}))
        del fit, valid, xx, xv, registry
        gc.collect()


if __name__ == "__main__":
    main()
