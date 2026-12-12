"""Separate fixed-round thermal-residual annual-calendar ablation.

Runs only after the predeclared extension experiment is rejected. Every other
input, parameter, anchor and ensemble weight is unchanged. Validation labels are
used after fitting for scoring, never for stopping or feature construction.
"""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
from experiments import indoor_thermal_extension as shared

OUT = ROOT / "experiments/results/optimization_v6/indoor_noannual"
NEW_KEY = "indoor_temperature__thermal_residual_noannual"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    recipe_path = ROOT / "experiments/results/fan_three_mass/candidate_replace_thermal.json"
    original = shared.read(recipe_path)["components"][shared.KEY]
    spec = dict(original, source="optimization_v6/indoor_noannual", rounds=1800)
    spec["features"] = [c for c in original["features"] if c not in ["year_sin", "year_cos"]]
    assert len(spec["features"]) == 139
    sources = ["experiments/indoor_noannual.py", "experiments/indoor_thermal_extension.py",
               "experiments/global_search.py", "train_optimized.py", "experiments/results/fan_three_mass/candidate_replace_thermal.json"]
    declaration = {"hypothesis": "Annual calendar may absorb household-season associations that extrapolate poorly to Q4. Existing residual bias reverses between forward development and warm-to-winter backcast; annual features carry 3-6% of component gain. Test removal, not a seasonal bias adjustment.",
                   "changes": ["remove only year_sin and year_cos from thermal residual features"],
                   "development": ["april", "september"], "rounds": 1800, "early_stopping": False,
                   "source_spec": spec, "original_spec": original,
                   "source_sha256": {s: shared.sha(ROOT/s) for s in sources},
                   "launch_gate": "Previous indoor_thermal_long development_selection.json exists and development_passed is false",
                   "fixed_ensemble": {"physical": .25, "thermal": .75, "local_when_available": .1, "neural": .25},
                   "selection": {"both_development_indoor_ensemble_mae_delta_max": 0.0,
                                 "mean_competition_weighted_delta_max": -.001,
                                 "interpretation": "Mean is a development selection statistic, not a Q4 score estimate"},
                   "confirmation": {"folds": ["march", "august", "winter"], "fixed_rounds": 1800,
                                    "maximum_indoor_mae_regression_each": .01,
                                    "winter": "Retrospective Apr-Sep fit / February evaluation, not forward validation",
                                    "june": "Additional forward confirmation only if separately declared and feasible"},
                   "runtime": {"processes": 1, "threads_max": 3},
                   "no_search": ["no additional counts", "no mixture weights", "no seasonal calibration", "no test-distribution tuning", "no submission writes"]}
    path = OUT / "plan.json"
    if path.exists():
        if shared.read(path) != declaration: raise ValueError("Frozen noannual plan/source changed")
    else:
        shared.save(path, declaration)
        snap = OUT / "source_snapshot"; snap.mkdir(exist_ok=True)
        (snap / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    return declaration


def run(args):
    declaration = prepare()
    previous_path = shared.OUT / "development_selection.json"
    if not previous_path.exists() or shared.read(previous_path).get("development_passed") is not False:
        raise ValueError("Do not start the noannual branch before the first extension is rejected")
    previous_sha = shared.sha(previous_path)
    raw, x = shared.load_data(True); spec = declaration["source_spec"]
    x = x.loc[:, spec["features"]]
    params = dict(spec["parameters"], num_threads=args.threads)
    for fold in ["april", "september"]:
        out = OUT / fold; out.mkdir(exist_ok=True)
        if (out / "metrics.json").exists():
            print(f"Reuse complete {fold}; no overwrite", flush=True); continue
        if (out / "model.txt").exists(): raise ValueError("Partial noannual fit exists; inspect it before retrying")
        fm, vm = shared.split(raw, fold); fit = raw.loc[fm]; valid = raw.loc[vm].reset_index(drop=True)
        old, final, available, paths = shared.comparison_sources(fold, valid)
        observed = fm & raw.indoor_temperature.notna(); xv = x.loc[vm]
        labels = raw.loc[observed, "indoor_temperature"].to_numpy() - shared.thermal_anchor(x.loc[observed])
        train = lgb.Dataset(x.loc[observed], label=labels, categorical_feature=spec["categorical_features"])
        start = time.monotonic()
        print(f"Fit {fold} noannual indoor residual, {len(labels):,} labels, fixed1800", flush=True)
        model = lgb.train(params, train, num_boost_round=1800)
        assert model.num_trees() == 1800 and model.feature_name() == spec["features"]
        prediction = model.predict(xv, num_threads=args.threads) + shared.thermal_anchor(xv)
        candidate = final + .75 * .75 * (1-.1*available) * (prediction-old)
        assert np.isfinite(candidate).all()
        model.save_model(str(out / "model.txt"))
        np.save(out / "ids.npy", valid.id.to_numpy()); np.save(out / "component.npy", prediction)
        np.save(out / "ensemble.npy", candidate)
        metrics = {"fold": fold, "kind": "fixed_round_development_feature_ablation", "rounds": 1800,
                   "early_stopping": False, "seconds": time.monotonic()-start,
                   "component": shared.slices(fit, valid, old, prediction), "ensemble": shared.slices(fit, valid, final, candidate),
                   "fit_rows": len(fit), "fit_ids_sha256": shared.ahash(fit.id.to_numpy()),
                   "fit_labels_sha256": shared.ahash(fit.indoor_temperature.to_numpy()), "ids_sha256": shared.ahash(valid.id.to_numpy()),
                   "fit_start": str(fit.timestamp.min()), "fit_end": str(fit.timestamp.max()),
                   "validation_start": str(valid.timestamp.min()), "validation_end": str(valid.timestamp.max()),
                   "source_sha256": {str(v.relative_to(ROOT)): shared.sha(v) for v in paths.values()},
                   "plan_sha256": shared.sha(OUT / "plan.json"), "model_sha256": shared.sha(out / "model.txt"),
                   "previous_branch_rejection_sha256": previous_sha}
        shared.save(out / "metrics.json", metrics)
        print(__import__("json").dumps({"fold": fold, "ensemble": metrics["ensemble"]["overall"]}), flush=True)
        del model, train, labels, xv; gc.collect()
    metrics = {f: shared.read(OUT/f/"metrics.json") for f in ["april", "september"]}
    deltas = [m["ensemble"]["overall"]["mae_delta"] for m in metrics.values()]
    weighted = .4 * float(np.mean(deltas)); passed = all(d <= 0 for d in deltas) and weighted <= -.001
    selection = {"development_passed": passed, "deltas": dict(zip(metrics, deltas)), "mean_weighted_delta": weighted,
                 "selection_rule_sha256": shared.sha(OUT / "plan.json"),
                 "next_step": "freeze and confirm fixed1800" if passed else "reject; do not tune weights/counts to rescue"}
    if passed:
        recipe = shared.read(ROOT / "experiments/results/fan_three_mass/candidate_replace_thermal.json")
        recipe["components"][NEW_KEY] = spec
        for member in recipe["targets"]["indoor_temperature"]["members"]:
            if member["component"] == shared.KEY: member["component"] = NEW_KEY
        del recipe["components"][shared.KEY]
        recipe["description"] = "v5 recipe with only indoor thermal residual annual features removed; same fixed1800 rounds and original ensemble weights. Requires confirmation."
        shared.save(OUT / "candidate_recipe.json", recipe)
        selection["candidate_recipe_sha256"] = shared.sha(OUT / "candidate_recipe.json")
    shared.save(OUT / "development_selection.json", selection)
    print(__import__("json").dumps(selection), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.threads <= 3: parser.error("At most three threads")
    if args.prepare: prepare(); print("Noannual plan frozen; no fit started", flush=True)
    else: run(args)
