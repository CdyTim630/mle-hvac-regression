"""Bounded development cap extension for only three-mass fan q.5 and q.7.

The original April/September heads are read-only. All new artifacts are isolated.
Each extended model must reproduce the old tree prefix and full validation
predictions before any new mixture MAE is calculated. No held confirmation fold,
test-label score, Public score, neural import, or submission is used here.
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
import shutil
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import fan_three_mass as mass

BASE = ROOT / "experiments/results/optimization_v6/fan_extension"
OUT = BASE / "serialized_prefix_v2"
OLD = ROOT / "experiments/results/fan_three_mass"
HEADS = ["0.5", "0.7"]
VARIANTS = {"q5_only": ["0.5"], "q7_only": ["0.7"], "both": HEADS}
CAP, PATIENCE = 6000, 150
sha = mass.file_digest
ahash = mass.digest_array
save = mass.save


def read(path):
    return json.loads(Path(path).read_text())


def hashes(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def checked_inputs():
    """Verify existing caches read-only; never silently regenerate old artifacts."""
    cache = ROOT / "experiments/cache"
    signature = read(cache / "frozen_runner_cache_manifest.json")
    for name, value in signature.items():
        assert sha(ROOT / name) == value, f"Stale feature source: {name}"
    paths = [cache / name for name in ["train.pkl", "train_features.pkl",
             "extra_features_train.pkl", "thermal_features_train.pkl",
             "frozen_runner_cache_manifest.json"]]
    return signature, paths


def prepare():
    signature, inputs = checked_inputs()
    recipe = OLD / "candidate_replace_thermal.json"
    original_plan = read(OLD / "plan.json")
    sources = [Path(__file__), ROOT / "experiments/fan_three_mass.py",
               ROOT / "experiments/hurdle.py", ROOT / "experiments/forward_target_check.py"]
    controls = [OLD / "plan.json", recipe, OLD / "recipe_exports.json"]
    head_meta = {}
    for fold in mass.FOLDS:
        folder = OLD / fold
        controls += [folder / name for name in ["id.npy", "probability.npy", "quantiles.npy",
                     "three_mass_raw.npy", "replace_thermal_raw.npy", "replace_thermal_processed.npy", "metrics.json"]]
        controls += list((folder / "models").glob("*"))
        controls += list(mass.sources(fold, "base").values())
        head_meta[fold] = {}
        for head in HEADS:
            meta = read(folder / "models" / f"q{head}.json")
            assert meta["contract"]["lightgbm"] == lgb.__version__
            assert meta["contract"]["parameters"]["num_threads"] == 3
            assert sha(folder / "models" / f"q{head}.txt") == meta["model_sha256"]
            head_meta[fold][head] = meta
    protected = [ROOT / name for name in read(ROOT / "experiments/results/optimization_v5/plan.json")["protected_sha256"]]
    protected += [ROOT / name for name in ["submission_three_mass_candidate.csv",
                  "optimized/three_mass_candidate/pipeline_contract.json", "optimized/three_mass_candidate/full_audit.json",
                  "optimized/frozen_v4/test/final_audit.json"]]
    protected += [BASE / "declaration.json", BASE / "attempt_status.json", BASE / "prefix_diagnostic.json"]
    protected += [p for p in (BASE / "source_snapshot").rglob("*") if p.is_file()]
    result = {"hypothesis": "September interior q.5 and q.7 hit the old cap; extend only these heads.",
              "folds": list(mass.FOLDS), "maximum_rounds": CAP, "early_stopping_patience": PATIENCE,
              "threads": 3, "variants": VARIANTS, "unchanged": "Classifier, q.1/q.3/q.9, base fan, features, parameters, seed, weights and other targets",
              "mixture": ".5 original base + .5 three-mass; clip [0,30], then nearest .25",
              "prefix_policy": "Serialize+reload prefix and require full tree_info equality; both in-memory and persisted prefix predictions bitwise exact. April saved 918/1559; September 2000. Failure aborts before mixture scoring.",
              "lineage": {"previous_declaration_sha256": sha(BASE / "declaration.json"),
                          "previous_attempt_status_sha256": sha(BASE / "attempt_status.json"),
                          "change": "Only compare tree_info after serialization round-trip; preserve strict inference and full validation-prediction checks."},
              "selection": {"eligible": "Both development processed fan deltas <=1e-12 and at least one < -1e-6",
                  "rank": "Maximize minimum relative improvement, then mean relative improvement, then fewer changed heads, then variant name",
                  "export_rounds": "September selected rounds only for heads in the selected variant; all other recipe fields preserved",
                  "no_candidate": "Retain current baseline; no further search in this family"},
              "validation_limit": "April/September are development folds with conditional-pinball early stopping; no claim of independent holdouts or Q4 score prediction.",
              "features": original_plan["features"], "categorical_features": original_plan["categorical_features"],
              "old_head_metadata": head_meta, "feature_signature": signature,
              "source_sha256": hashes(sources), "input_sha256": hashes(inputs),
              "control_sha256": hashes(controls), "protected_sha256": hashes(protected),
              "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__}}
    path = OUT / "declaration.json"
    if path.exists():
        assert read(path) == result, "Declaration changed; never overwrite an existing experiment"
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        assert not any(OUT.iterdir()), "Use an empty experiment directory"
        save(path, result)
        save(OUT / "declared_at.json", {"utc": datetime.now(timezone.utc).isoformat()})
        for source in sources:
            destination = OUT / "source_snapshot" / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        shutil.copy2(recipe, OUT / "baseline_recipe.json")
    return result


def verify_immutable(plan):
    for group in ["source_sha256", "input_sha256", "control_sha256", "protected_sha256"]:
        for name, expected in plan[group].items():
            assert sha(ROOT / name) == expected, f"Changed frozen input: {name}"


def compare_prefix(model, reference, xv, expected, rounds):
    assert model.current_iteration() >= rounds
    first = model.dump_model(num_iteration=rounds)["tree_info"]
    second = reference.dump_model()["tree_info"]
    assert len(first) == len(second) == rounds
    assert first == second, "Tree prefix differs; do not attribute changes to cap extension"
    prediction = model.predict(xv, num_iteration=rounds, num_threads=3)
    np.testing.assert_array_equal(prediction, expected)
    return {"rounds": rounds, "tree_structure_exact": True,
            "validation_prediction_exact": True, "prediction_max_abs_difference": float(np.max(np.abs(prediction-expected)))}


def fit_extension(fold, head, fit, valid, x, xv, plan):
    index = mass.LEVELS.index(float(head))
    prior = plan["old_head_metadata"][fold][head]
    take = fit.fan_energy.gt(0) & fit.fan_energy.lt(30)
    vt = valid.fan_energy.gt(0) & valid.fan_energy.lt(30)
    assert ahash(fit.id) == prior["contract"]["fit_id_sha256"]
    assert ahash(fit.loc[take, "fan_energy"]) == prior["contract"]["train_labels_sha256"]
    assert ahash(valid.loc[vt, "fan_energy"]) == prior["contract"]["evaluation_labels_sha256"]
    params = prior["contract"]["parameters"]
    folder = OUT / fold / "models"
    folder.mkdir(parents=True, exist_ok=True)
    model_path, meta_path = folder / f"q{head}.txt", folder / f"q{head}.json"
    contract = {"declaration_sha256": sha(OUT / "declaration.json"), "fold": fold, "head": head,
        "parameters": params, "maximum_rounds": CAP, "patience": PATIENCE,
        "fit_ids_sha256": ahash(fit.id), "interior_fit_ids_sha256": ahash(fit.loc[take, "id"]),
        "interior_fit_labels_sha256": ahash(fit.loc[take, "fan_energy"]),
        "evaluation_ids_sha256": ahash(valid.id), "interior_evaluation_ids_sha256": ahash(valid.loc[vt, "id"]),
        "interior_evaluation_labels_sha256": ahash(valid.loc[vt, "fan_energy"]),
        "features": plan["features"], "categorical_features": plan["categorical_features"]}
    if meta_path.exists():
        meta = read(meta_path)
        assert meta["contract"] == contract and sha(model_path) == meta["model_sha256"]
        loaded = lgb.Booster(model_file=str(model_path))
        value = loaded.predict(xv, num_threads=3)
        np.testing.assert_array_equal(value, np.load(folder / f"q{head}_prediction.npy"))
        return value, meta
    print(f"{datetime.now().isoformat(timespec='seconds')} {fold} q{head}: {take.sum():,} interior fit rows, max{CAP}/pat{PATIENCE}", flush=True)
    started = time.monotonic()
    ds = lgb.Dataset(x.loc[take], label=fit.loc[take, "fan_energy"], categorical_feature=plan["categorical_features"])
    vs = lgb.Dataset(xv.loc[vt], label=valid.loc[vt, "fan_energy"], reference=ds)
    history = {}
    model = lgb.train(params, ds, num_boost_round=CAP, valid_sets=[vs], valid_names=["development"],
        keep_training_booster=True, callbacks=[lgb.early_stopping(PATIENCE, verbose=True),
        lgb.record_evaluation(history), lgb.log_evaluation(500)])
    selected = model.best_iteration
    old_model = lgb.Booster(model_file=str(OLD / fold / "models" / f"q{head}.txt"))
    old_quantile = np.load(OLD / fold / "quantiles.npy")[:, index]
    prefix_path = folder / f"q{head}_original_prefix.txt"
    model.save_model(str(prefix_path), num_iteration=prior["selected_rounds"])
    prefix_loaded = lgb.Booster(model_file=str(prefix_path))
    audit = compare_prefix(prefix_loaded, old_model, xv, old_quantile, prior["selected_rounds"])
    in_memory_prefix = model.predict(xv, num_iteration=prior["selected_rounds"], num_threads=3)
    np.testing.assert_array_equal(in_memory_prefix, old_quantile)
    audit["in_memory_validation_prediction_exact"] = True
    audit["comparison_after_serialization_roundtrip"] = True
    value = model.predict(xv, num_iteration=selected, num_threads=3)
    model.save_model(str(model_path), num_iteration=selected)
    loaded = lgb.Booster(model_file=str(model_path))
    assert loaded.current_iteration() == loaded.num_trees() == selected
    assert loaded.feature_name() == plan["features"]
    np.testing.assert_array_equal(loaded.predict(xv, num_threads=3), value)
    np.save(folder / f"q{head}_prediction.npy", value)
    meta = {"contract": contract, "selected_rounds": selected,
            "trained_rounds": model.current_iteration(), "history_rounds": len(history["development"]["quantile"]),
            "reached_cap": len(history["development"]["quantile"]) == CAP,
            "selected_pinball": float(model.best_score["development"]["quantile"]),
            "old_prefix_audit": audit, "original_prefix_sha256": sha(prefix_path),
            "model_sha256": sha(model_path), "saved_prediction_sha256": sha(folder / f"q{head}_prediction.npy"),
            "seconds": time.monotonic()-started}
    save(folder / f"q{head}_history.json", history)
    save(meta_path, meta)
    print(f"{fold} q{head} selected {selected}; original prefix exact; {meta['seconds']:.1f}s", flush=True)
    del model, loaded, old_model, prefix_loaded, ds, vs
    gc.collect()
    return value, meta


def finalized(base, p, q):
    value = .5*base + .5*mass.three_mass_median(p, q)
    return value, np.round(np.clip(value, 0, 30)/.25)*.25


def run_fold(fold, raw, features, plan):
    start, end = [pd.Timestamp(s, tz="UTC") for s in mass.FOLDS[fold]]
    fm, vm = raw.timestamp.lt(start), raw.timestamp.ge(start) & raw.timestamp.lt(end)
    fit, valid = [raw.loc[m].reset_index(drop=True) for m in [fm, vm]]
    x, xv = [features.loc[m].reset_index(drop=True) for m in [fm, vm]]
    np.testing.assert_array_equal(valid.id, np.load(OLD / fold / "id.npy"))
    base = mass.read_control(fold, "base", valid, read(OLD / "plan.json"))
    p, q = np.load(OLD / fold / "probability.npy"), np.load(OLD / fold / "quantiles.npy")
    raw_control, control = finalized(base, p, q)
    np.testing.assert_array_equal(raw_control, np.load(OLD / fold / "replace_thermal_raw.npy"))
    np.testing.assert_array_equal(control, np.load(OLD / fold / "replace_thermal_processed.npy"))
    replacements, metadata = {}, {}
    for head in HEADS:
        replacements[head], metadata[head] = fit_extension(fold, head, fit, valid, x, xv, plan)
    # Both prefix audits have passed before reading any new mixture MAE.
    counts = fit.loc[fit.fan_energy.notna()].groupby("household_id").size()
    slices = {"overall": np.ones(len(valid), bool), "truth_zero": valid.fan_energy.eq(0),
        "truth_thirty": valid.fan_energy.eq(30), "truth_interior": valid.fan_energy.gt(0)&valid.fan_energy.lt(30),
        "cold_lt50": valid.Outdoor_Temperature.lt(50), "outdoor_le30": valid.Outdoor_Temperature.le(30),
        "warm_ge80": valid.Outdoor_Temperature.ge(80), "short_history_lt672": valid.household_id.map(counts).fillna(0).lt(672),
        "unseen": ~valid.household_id.isin(fit.household_id)}
    report = {"fold": fold, "declaration_sha256": sha(OUT / "declaration.json"),
        "mode": "Development-only early stopping; not a confirmation fold", "fit_rows": len(fit), "rows": len(valid),
        "fit_ids_sha256": ahash(fit.id), "evaluation_ids_sha256": ahash(valid.id), "heads": metadata,
        "raw": {"baseline": mass.metrics(valid, raw_control, slices)},
        "processed": {"baseline": mass.metrics(valid, control, slices)}}
    folder = OUT / fold
    np.save(folder / "ids.npy", valid.id.to_numpy())
    np.save(folder / "baseline_fan.npy", control)
    for name, heads in VARIANTS.items():
        changed = q.copy()
        for head in heads:
            changed[:, mass.LEVELS.index(float(head))] = replacements[head]
        raw_pred, pred = finalized(base, p, changed)
        report["raw"][name] = mass.metrics(valid, raw_pred, slices)
        report["processed"][name] = mass.metrics(valid, pred, slices)
        np.save(folder / f"{name}_quantiles.npy", changed)
        np.save(folder / f"{name}_fan.npy", pred)
    baseline_mae = report["processed"]["baseline"]["overall"]["mae"]
    report["fan_mae_deltas"] = {n: report["processed"][n]["overall"]["mae"]-baseline_mae for n in VARIANTS}
    report["weighted_deltas"] = {n: .2*d for n,d in report["fan_mae_deltas"].items()}
    verify_immutable(plan)
    report["frozen_sources_and_controls_unchanged"] = True
    save(folder / "metrics.json", report)
    print(json.dumps({"fold": fold, "baseline_mae": baseline_mae, "fan_mae_deltas": report["fan_mae_deltas"]}), flush=True)
    del fit, valid, x, xv, replacements
    gc.collect()
    return report


def select(reports, plan):
    eligible, rankings = [], {}
    for name, heads in VARIANTS.items():
        delta = [reports[f]["fan_mae_deltas"][name] for f in mass.FOLDS]
        relative = [-d/reports[f]["processed"]["baseline"]["overall"]["mae"] for f,d in zip(mass.FOLDS,delta)]
        rankings[name] = {"fan_deltas": delta, "relative_improvements": relative,
                          "eligible": all(d <= 1e-12 for d in delta) and any(d < -1e-6 for d in delta)}
        if rankings[name]["eligible"]:
            eligible.append((min(relative), float(np.mean(relative)), -len(heads), name))
    winner = max(eligible)[3] if eligible else None
    result = {"declaration_sha256": sha(OUT / "declaration.json"), "candidate_comparisons": rankings,
              "selected_variant": winner, "status": "ready_for_fixed_confirmations" if winner else "rejected_retain_current_baseline",
              "development_metrics_sha256": {f: sha(OUT / f / "metrics.json") for f in mass.FOLDS}}
    if winner:
        recipe = copy.deepcopy(read(OUT / "baseline_recipe.json"))
        old_key = "fan_energy__fan_three_mass_thermal"
        new_key = "fan_energy__fan_three_mass_thermal_v6_extension"
        spec = copy.deepcopy(recipe["components"][old_key])
        for head in VARIANTS[winner]:
            spec["rounds"][head] = reports["september"]["heads"][head]["selected_rounds"]
        spec["source"] = "optimization_v6/fan_extension"
        spec["rounds_selected_on"] = "september"
        recipe["components"][new_key] = spec
        for member in recipe["targets"]["fan_energy"]["members"]:
            if member["component"] == old_key:
                member["component"] = new_key
        del recipe["components"][old_key]
        save(OUT / "candidate_recipe.json", recipe)
        result.update(recipe_path=str((OUT / "candidate_recipe.json").relative_to(ROOT)),
                      recipe_sha256=sha(OUT / "candidate_recipe.json"), final_rounds=spec["rounds"])
    verify_immutable(plan)
    save(OUT / "selection.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    if args.prepare_only:
        print(f"Prepared {OUT / 'declaration.json'}")
        return
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    features = mass.load_features("train", "thermal")
    assert raw.index.equals(features.index) and list(features.columns) == plan["features"]
    reports = {fold: run_fold(fold, raw, features, plan) for fold in mass.FOLDS}
    select(reports, plan)


if __name__ == "__main__":
    main()
