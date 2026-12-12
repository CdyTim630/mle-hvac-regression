"""Confirm one development-passing indoor variant with fixed saved settings.

Only the new global thermal component is fitted. Saved local/physical/neural
effects are retained exactly through the predeclared component delta. No full
submissions or original models are modified, and no early stopping is used.
"""
from __future__ import annotations
import argparse
import gc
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
from experiments import indoor_thermal_extension as shared
from experiments.audit_indoor_development import cache_inventory
import train_optimized as runner


def controls(fold, fit, valid):
    if fold == "winter": return shared.comparison_sources(fold, valid)
    folder = ROOT / "optimized/frozen_v4" / fold
    paths = {"ids": folder/"ids.npy", "final": folder/"predictions.npy",
             "old": folder/"models/indoor_temperature"/shared.KEY/"predictions.npy",
             "model": folder/"models/indoor_temperature"/shared.KEY/"model.txt"}
    np.testing.assert_array_equal(np.load(paths["ids"]), valid.id.to_numpy())
    old, final = np.load(paths["old"]), np.load(paths["final"])[:,0]
    counts = fit.loc[fit.indoor_temperature.notna()].groupby("household_id").size()
    available = valid.household_id.map(counts).fillna(0).ge(672).to_numpy()
    manifests = list((folder/"models/indoor_temperature/local").glob("*/manifest.json"))
    assert len(manifests) == 1
    meta = shared.read(manifests[0]); paths["local_manifest"] = manifests[0]
    assert meta["minimum_rows"] == 672
    assert meta["fit_ids_sha256"] == shared.ahash(fit.id.to_numpy())
    assert meta["fit_labels_sha256"] == shared.ahash(fit.indoor_temperature.to_numpy())
    model_homes = {int(p.stem) for p in manifests[0].parent.iterdir() if p.stem.isdigit() and p.suffix in [".txt", ".json"]}
    eligible = set(counts[counts.ge(672)].index) & set(valid.household_id)
    assert model_homes == eligible
    assert old.shape == final.shape == available.shape == (len(valid),)
    return old, final, available, paths


def main(args):
    branch = ROOT / "experiments/results/optimization_v6" / args.branch
    selection = shared.read(branch/"development_selection.json")
    if selection.get("development_passed") is not True: raise ValueError("Only a development-passing frozen variant can be confirmed")
    recipe_path = branch/"candidate_recipe.json"; recipe = shared.read(recipe_path)
    assert shared.sha(recipe_path) == selection["candidate_recipe_sha256"]
    members = recipe["targets"]["indoor_temperature"]["members"]
    assert [m["weight"] for m in members] == [.25, .75]
    assert recipe["targets"]["indoor_temperature"]["local_weight"] == .1
    assert recipe["neural"]["weights"][0] == .25
    spec = recipe["components"][members[1]["component"]]
    assert spec["target"] == "indoor_temperature" and spec["kind"] == "lgb" and spec["anchor"] == "thermal"
    output = branch / "confirmation"; output.mkdir(exist_ok=True)
    replay_audit = shared.read(branch/"replay_audit.json")
    assert replay_audit["status"] == "passed"
    feature_cache_bytes, original_contract = cache_inventory()
    assert replay_audit["feature_cache_bytes"] == feature_cache_bytes
    sources = ["experiments/confirm_indoor_variant.py", "experiments/indoor_thermal_extension.py",
               "train_optimized.py", "train_hvac.py", "experiments/global_search.py", "experiments/audit_indoor_development.py"]
    declaration = {"branch": args.branch, "candidate_recipe_sha256": shared.sha(recipe_path),
                   "development_selection_sha256": shared.sha(branch/"development_selection.json"),
                   "source_sha256": {s:shared.sha(ROOT/s) for s in sources}, "spec": spec,
                   "feature_cache_bytes":feature_cache_bytes,"prior_production_contract":original_contract,
                   "development_replay_audit_sha256":shared.sha(branch/"replay_audit.json"),
                   "folds": ["march", "august", "winter"], "early_stopping": False,
                   "maximum_indoor_mae_regression_each": .01,
                   "comparison_scope": "Only indoor is replaced; weighted delta is 0.4*indoor MAE delta. Other current v5 targets are unchanged, not re-fitted or re-scored.",
                   "winter": "Retrospective Apr-Sep fit / February evaluation, not forward validation"}
    declaration_path = output/"declaration.json"
    if declaration_path.exists(): assert shared.read(declaration_path) == declaration
    else: shared.save(declaration_path, declaration)
    raw, x = shared.load_data(True)
    signature = shared.read(ROOT/"experiments/cache/frozen_runner_cache_manifest.json")
    for name, expected in signature.items(): assert shared.sha(ROOT/name) == expected, name
    for fold in args.folds:
        if fold not in declaration["folds"]: raise ValueError(fold)
        out = output/fold; out.mkdir(exist_ok=True)
        if (out/"metrics.json").exists(): print(f"Reuse complete {fold}", flush=True); continue
        fm, vm = shared.split(raw, fold)
        fit = raw.loc[fm].reset_index(drop=True); valid = raw.loc[vm].reset_index(drop=True)
        old, final, available, paths = controls(fold, fit, valid)
        before = {str(p.relative_to(ROOT)):shared.sha(p) for p in paths.values()}
        xx=x.loc[fm].reset_index(drop=True); xv=x.loc[vm].reset_index(drop=True)
        start=time.monotonic()
        print(f"Confirm {fold}: only {len(fit):,}-row indoor component, fixed {spec['rounds']} rounds", flush=True)
        new = runner.component_prediction(spec, fit, valid, xx, xv, out/"model", args.threads, feature_signature=signature)
        candidate = final + .75*.75*(1-.1*available)*(new-old)
        assert np.isfinite(candidate).all()
        model = lgb.Booster(model_file=str(out/"model/model.txt"))
        assert model.num_trees() == spec["rounds"] and model.feature_name() == spec["features"]
        assert model.params["objective"] == spec["parameters"]["objective"]
        replay = model.predict(xv.loc[:,spec["features"]],num_threads=args.threads)+runner.anchor(xv,spec["anchor"])
        np.testing.assert_array_equal(replay,new)
        np.save(out/"ids.npy", valid.id.to_numpy()); np.save(out/"ensemble.npy", candidate)
        np.save(out/"baseline_indoor.npy", final); np.save(out/"local_available.npy", available)
        for name, expected in before.items(): assert shared.sha(ROOT/name) == expected
        metrics = {"fold": fold, "fixed_rounds": spec["rounds"], "early_stopping": False,
                   "component": shared.slices(fit,valid,old,new), "ensemble": shared.slices(fit,valid,final,candidate),
                   "fit_ids_sha256":shared.ahash(fit.id.to_numpy()),"fit_labels_sha256":shared.ahash(fit.indoor_temperature.to_numpy()),
                   "ids_sha256":shared.ahash(valid.id.to_numpy()), "fit_start":str(fit.timestamp.min()),"fit_end":str(fit.timestamp.max()),
                   "fit_rows":len(fit), "valid_rows":len(valid), "model_sha256":shared.sha(out/"model/model.txt"),
                   "unchanged_control_sha256":before,"declaration_sha256":shared.sha(declaration_path),
                   "saved_model_reload_component_exact":True,"feature_cache_bytes":feature_cache_bytes,
                   "seconds":time.monotonic()-start}
        shared.save(out/"metrics.json", metrics)
        print(json.dumps({"fold":fold,"ensemble":metrics["ensemble"]["overall"]}),flush=True)
        del model,xx,xv;gc.collect()
    assert cache_inventory()[0] == feature_cache_bytes
    if all((output/f/"metrics.json").exists() for f in declaration["folds"]):
        summaries={f:shared.read(output/f/"metrics.json")["ensemble"]["overall"] for f in declaration["folds"]}
        shared.save(output/"selection.json",{"passed_all_existing_checks":all(x["mae_delta"]<=.01 for x in summaries.values()),
                    "folds":summaries,"candidate_recipe_sha256":shared.sha(recipe_path),"declaration_sha256":shared.sha(declaration_path),
                    "note":"No thresholds, weights or counts changed after confirmation. June remains separately unrun."})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch",required=True,choices=["indoor_thermal_long","indoor_noannual"])
    parser.add_argument("--folds",nargs="+",default=["march","august","winter"])
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.threads<=3:parser.error("At most 3 threads")
    main(args)
