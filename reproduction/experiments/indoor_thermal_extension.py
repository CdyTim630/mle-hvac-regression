"""Isolated convergence check of the frozen indoor thermal residual component.

Development only: April/September use early stopping, without changing ensemble
weights. Confirmation uses September-frozen rounds and never validation stopping.
No original model, source, recipe or submission is written by this experiment.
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.global_search import thermal_anchor

OUT = ROOT / "experiments/results/optimization_v6/indoor_thermal_long"
OLD = ROOT / "experiments/results/global/thermal_residual"
KEY = "indoor_temperature__global_thermal_residual"
NEW_KEY = "indoor_temperature__thermal_residual_long"
FOLDS = {"april": ("2017-04-01", "2017-05-01"), "september": ("2017-09-01", "2017-10-01"),
         "march": ("2017-03-01", "2017-04-01"), "august": ("2017-08-01", "2017-09-01")}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def ahash(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def save(path, value): Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = ["experiments/indoor_thermal_extension.py", "experiments/global_search.py", "train_optimized.py",
               "experiments/recipes/frozen_v4.json", "experiments/results/fan_three_mass/candidate_replace_thermal.json"]
    frozen = {s: sha(ROOT / s) for s in sources}
    source = read(ROOT / "experiments/recipes/frozen_v4.json")["components"][KEY]
    p = {"hypothesis": "Both original indoor thermal residual fits hit 1800 rounds; test whether extending identical training converges and improves the actual unchanged ensemble.",
         "development": ["april", "september"], "max_rounds": 4000, "patience": 150,
         "old_rounds": 1800, "source_spec": source, "source_sha256": frozen,
         "parameters_changed": ["max_rounds only; num_threads=3 is a runtime limit"],
         "selection": {"both_development_ensemble_mae_delta_max": 0.0,
                       "mean_competition_weighted_delta_max": -0.001,
                       "definition": "0.4 times mean of April/September indoor ensemble MAE deltas; not a Q4 score estimator",
                       "candidate_rounds": "September minimum L1 iteration, no extra counts or blend weights searched"},
         "fixed_ensemble": {"physical": 0.25, "thermal": 0.75, "local_when_available": 0.1, "neural": 0.25},
         "confirmation": {"folds": ["march", "august", "winter"], "maximum_indoor_mae_regression_each": 0.01,
                          "winter": "Retrospective Apr-Sep fit, February evaluation; never forward validation",
                          "june": "Additional forward confirmation only if separately declared and resource-feasible; no development selection"},
         "slices": ["overall", "known", "new", "cold_lt50", "warm_ge80", "prior_rows_lt672", "y_below_heat_setpoint", "y_above_cool_setpoint"],
         "training_processes": 1, "threads_max": 3, "forbidden": ["changing frozen inputs", "future target features", "test-label use", "writing submissions", "Public-based tuning"]}
    path = OUT / "plan.json"
    if path.exists():
        if read(path) != p: raise ValueError("Frozen experiment declaration/source changed")
    else:
        save(path, p)
        snap = OUT / "source_snapshot"; snap.mkdir(exist_ok=True)
        (snap / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return p


def load_data(features=False):
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    if not features: return raw, None
    base = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl")
    extra = pd.read_pickle(ROOT / "experiments/cache/extra_features_train.pkl")
    thermal = pd.read_pickle(ROOT / "experiments/cache/thermal_features_train.pkl")
    x = pd.concat([base, extra.loc[:, ~extra.columns.str.startswith("future_")], thermal], axis=1)
    assert x.index.equals(raw.index)
    return raw, x


def split(raw, fold):
    if fold == "winter":
        fit = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
        valid = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
        valid &= raw.household_id.isin(raw.loc[fit, "household_id"].unique())
    else:
        start, end = [pd.Timestamp(v, tz="UTC") for v in FOLDS[fold]]
        fit = raw.timestamp.lt(start); valid = raw.timestamp.ge(start) & raw.timestamp.lt(end)
    return fit, valid


def comparison_sources(fold, valid):
    if fold in ["april", "september"]:
        ids = OLD / f"{fold}_ids.npy"
        old = OLD / f"{fold}_indoor_temperature.npy"
        final = ROOT / f"experiments/results/neural/{fold}_frozen_v3_development.npy"
        available = ROOT / f"experiments/results/per_household/fixed220/{fold}_available.npy"
        model = OLD / f"{fold}_indoor_temperature.txt"
        local_ids = ROOT / f"experiments/results/per_household/fixed220/{fold}_id.npy"
        np.testing.assert_array_equal(np.load(local_ids), valid.id.to_numpy())
    elif fold == "winter":
        folder = ROOT / "optimized/winter_indoor"
        ids = folder / "ids.npy"; old = folder / "models" / KEY / "predictions.npy"
        final = folder / "blend_25pct_neural.npy"; available = folder / "local_available.npy"
        model = folder / "models" / KEY / "model.txt"
    else:
        folder = ROOT / "optimized/frozen_v4" / fold
        ids = folder / "ids.npy"; old = folder / "models/indoor_temperature" / KEY / "predictions.npy"
        final = folder / "predictions.npy"; available = folder / "local_available.npy"
        model = folder / "models/indoor_temperature" / KEY / "model.txt"
    np.testing.assert_array_equal(np.load(ids), valid.id.to_numpy())
    old_pred, final_pred, local_available = np.load(old), np.load(final), np.load(available)
    if final_pred.ndim == 2: final_pred = final_pred[:, 0]
    if local_available.ndim == 2: local_available = local_available[:, 0]
    assert old_pred.shape == final_pred.shape == local_available.shape == (len(valid),)
    paths = dict(ids=ids, old=old, final=final, available=available, model=model)
    return old_pred, final_pred, local_available, paths


def slices(fit, valid, original, candidate):
    y = valid.indoor_temperature.to_numpy(); seen = valid.household_id.isin(fit.household_id.unique()).to_numpy()
    counts = fit.loc[fit.indoor_temperature.notna()].groupby("household_id").size()
    support = valid.household_id.map(counts).fillna(0).to_numpy()
    masks = {"overall": np.ones(len(valid), bool), "known": seen, "new": ~seen,
             "cold_lt50": valid.Outdoor_Temperature.lt(50).to_numpy(), "warm_ge80": valid.Outdoor_Temperature.ge(80).to_numpy(),
             "prior_rows_lt672": support < 672, "y_below_heat_setpoint": valid.indoor_temperature.lt(valid.Indoor_HeatSetpoint).to_numpy(),
             "y_above_cool_setpoint": valid.indoor_temperature.gt(valid.Indoor_CoolSetpoint).to_numpy()}
    result = {}
    for name, mask in masks.items():
        mask = mask & np.isfinite(y)
        if not mask.any(): result[name] = {"rows": 0}; continue
        old = np.abs(original[mask] - y[mask]).mean(); new = np.abs(candidate[mask] - y[mask]).mean()
        result[name] = {"rows": int(mask.sum()), "baseline_mae": float(old), "candidate_mae": float(new),
                        "mae_delta": float(new-old), "weighted_delta": float(.4*(new-old)),
                        "baseline_mean_residual": float((original[mask]-y[mask]).mean()),
                        "candidate_mean_residual": float((candidate[mask]-y[mask]).mean())}
    return result


def diagnose():
    p = plan(); raw, _ = load_data(); report = {}
    for fold in ["april", "september", "winter"]:
        fm, vm = split(raw, fold); fit = raw.loc[fm]; valid = raw.loc[vm].reset_index(drop=True)
        component, final, available, paths = comparison_sources(fold, valid)
        model = lgb.Booster(model_file=str(paths["model"]))
        gains = model.feature_importance(importance_type="gain"); names = model.feature_name()
        top = sorted(zip(names, gains.tolist()), key=lambda z: -z[1])[:12]
        report[fold] = {"component_mae": float(np.nanmean(np.abs(component-valid.indoor_temperature))),
                        "ensemble_slices": slices(fit, valid, final, final),
                        "annual_feature_gain_fraction": float(sum(gains[names.index(c)] for c in ["year_sin", "year_cos"])/gains.sum()),
                        "top_gain": dict(top), "local_coverage": float(available.mean()),
                        "source_sha256": {str(v.relative_to(ROOT)): sha(v) for v in paths.values()}}
    save(OUT / "diagnostics.json", report)
    print(json.dumps({f:{"component_mae": r["component_mae"], "ensemble_mae": r["ensemble_slices"]["overall"]["baseline_mae"], "annual_gain": r["annual_feature_gain_fraction"]} for f,r in report.items()}, indent=2), flush=True)


def develop(args):
    p = plan(); raw, x = load_data(True); spec = p["source_spec"]
    assert list(x.columns) == spec["features"]
    params = dict(spec["parameters"], num_threads=args.threads)
    for fold in args.folds:
        if fold not in ["april", "september"]: raise ValueError("Development folds must be April/September")
        output = OUT / fold; output.mkdir(exist_ok=True)
        if (output / "metrics.json").exists():
            print(f"Reuse completed {fold}; no overwrite", flush=True); continue
        if (output / "model.txt").exists(): raise ValueError("Partial experiment exists; inspect before retrying")
        fm, vm = split(raw, fold); fit = raw.loc[fm]; valid = raw.loc[vm].reset_index(drop=True)
        old, final, available, paths = comparison_sources(fold, valid)
        xv = x.loc[vm]; observed = fm & raw.indoor_temperature.notna(); vobs = valid.indoor_temperature.notna().to_numpy()
        offset = thermal_anchor(xv)
        old_model = lgb.Booster(model_file=str(paths["model"]))
        replay = old_model.predict(xv, num_threads=args.threads) + offset
        np.testing.assert_array_equal(old, replay)
        del old_model
        labels = raw.loc[observed, "indoor_temperature"].to_numpy() - thermal_anchor(x.loc[observed])
        dtrain = lgb.Dataset(x.loc[observed], label=labels, categorical_feature=spec["categorical_features"])
        dvalid = lgb.Dataset(xv.loc[vobs], label=valid.loc[vobs, "indoor_temperature"].to_numpy()-offset[vobs], reference=dtrain)
        history = {}; start = time.monotonic()
        print(f"Fit {fold} indoor thermal extension, {len(labels):,} labels, cap4000/patience150", flush=True)
        model = lgb.train(params, dtrain, num_boost_round=p["max_rounds"], valid_sets=[dvalid], valid_names=["development"],
                          callbacks=[lgb.early_stopping(p["patience"], verbose=True), lgb.log_evaluation(500), lgb.record_evaluation(history)])
        if model.best_iteration < p["old_rounds"]: raise ValueError("Unexpected early optimum before original prefix")
        prefix = model.predict(xv, num_iteration=p["old_rounds"], num_threads=args.threads) + offset
        np.testing.assert_array_equal(prefix, old)
        new = model.predict(xv, num_threads=args.threads) + offset
        candidate = final + .75 * .75 * (1 - .1 * available) * (new - old)
        assert np.isfinite(candidate).all()
        model.save_model(str(output / "model.txt"))
        np.save(output / "ids.npy", valid.id.to_numpy()); np.save(output / "component.npy", new)
        np.save(output / "ensemble.npy", candidate); np.save(output / "prefix_1800.npy", prefix)
        save(output / "history.json", history)
        metrics = {"fold": fold, "kind": "development_with_early_stopping", "best_iteration": model.best_iteration,
                   "max_rounds": p["max_rounds"], "seconds": time.monotonic()-start,
                   "old_saved_predictions_exact_replay": True, "prefix_1800_predictions_exact": True,
                   "component": slices(fit, valid, old, new), "ensemble": slices(fit, valid, final, candidate),
                   "fit_rows": len(fit), "fit_ids_sha256": ahash(fit.id.to_numpy()),
                   "fit_labels_sha256": ahash(fit.indoor_temperature.to_numpy()), "ids_sha256": ahash(valid.id.to_numpy()),
                   "fit_start": str(fit.timestamp.min()), "fit_end": str(fit.timestamp.max()),
                   "validation_start": str(valid.timestamp.min()), "validation_end": str(valid.timestamp.max()),
                   "source_sha256": {str(v.relative_to(ROOT)): sha(v) for v in paths.values()},
                   "plan_sha256": sha(OUT / "plan.json"), "model_sha256": sha(output / "model.txt")}
        save(output / "metrics.json", metrics)
        print(json.dumps({"fold": fold, "rounds": model.best_iteration, "ensemble": metrics["ensemble"]["overall"]}), flush=True)
        del model, dtrain, dvalid, labels, xv; gc.collect()
    complete = [(OUT / f / "metrics.json").exists() for f in ["april", "september"]]
    if all(complete):
        metrics = {f: read(OUT/f/"metrics.json") for f in ["april", "september"]}
        deltas = [m["ensemble"]["overall"]["mae_delta"] for m in metrics.values()]
        weighted = .4 * float(np.mean(deltas))
        passed = all(v <= 0 for v in deltas) and weighted <= -.001
        result = {"development_passed": passed, "deltas": dict(zip(metrics, deltas)), "mean_weighted_delta": weighted,
                  "selection_rule_sha256": sha(OUT/"plan.json"), "next_step": "freeze and independently confirm" if passed else "reject; no extra rounds/weights searched"}
        if passed:
            recipe = read(ROOT / "experiments/results/fan_three_mass/candidate_replace_thermal.json")
            replacement = dict(spec, source="optimization_v6/indoor_thermal_long", rounds=metrics["september"]["best_iteration"])
            recipe["components"][NEW_KEY] = replacement
            for member in recipe["targets"]["indoor_temperature"]["members"]:
                if member["component"] == KEY: member["component"] = NEW_KEY
            del recipe["components"][KEY]
            recipe["description"] = "v5 three-mass fan recipe; only indoor thermal residual component extended at fixed existing ensemble weights. Requires independent confirmation."
            save(OUT/"candidate_recipe.json", recipe)
            result["candidate_recipe_sha256"] = sha(OUT/"candidate_recipe.json")
        save(OUT/"development_selection.json", result); print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["diagnose", "develop"], default="diagnose")
    parser.add_argument("--folds", nargs="+", default=["april", "september"])
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3: parser.error("At most three threads")
    diagnose() if args.mode == "diagnose" else develop(args)
