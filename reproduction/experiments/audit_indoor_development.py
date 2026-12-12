"""Read-only checkpoint replay and feature-byte audit for indoor experiments."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
from experiments import indoor_thermal_extension as shared

CACHE_FILES = ["train.pkl", "train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl"]


def cache_inventory():
    contract_path = ROOT/"optimized/three_mass_candidate/pipeline_contract.json"
    contract = shared.read(contract_path)
    inventory = {}
    for name in CACHE_FILES:
        relative = f"experiments/cache/{name}"; actual = shared.sha(ROOT/relative)
        assert actual == contract["inputs"][relative], f"Cached bytes changed: {relative}"
        inventory[relative] = actual
    return inventory, {"path":str(contract_path.relative_to(ROOT)), "sha256":shared.sha(contract_path)}


def audit(branch, threads):
    folder = ROOT/"experiments/results/optimization_v6"/branch
    plan = shared.read(folder/"plan.json")
    for name, expected in plan["source_sha256"].items(): assert shared.sha(ROOT/name) == expected, name
    inputs, original_contract = cache_inventory()
    raw, x = shared.load_data(True); spec = plan["source_spec"]
    x = x.loc[:,spec["features"]]
    results = {}
    for fold in ["april", "september"]:
        out = folder/fold; metrics = shared.read(out/"metrics.json")
        fm, vm = shared.split(raw,fold); fit=raw.loc[fm]; valid=raw.loc[vm].reset_index(drop=True)
        np.testing.assert_array_equal(np.load(out/"ids.npy"),valid.id.to_numpy())
        assert shared.ahash(fit.id.to_numpy()) == metrics["fit_ids_sha256"]
        assert shared.ahash(fit.indoor_temperature.to_numpy()) == metrics["fit_labels_sha256"]
        assert shared.sha(out/"model.txt") == metrics["model_sha256"]
        model = lgb.Booster(model_file=str(out/"model.txt"))
        rounds = metrics.get("rounds", metrics.get("best_iteration"))
        assert model.num_trees() == rounds and model.feature_name() == spec["features"]
        assert model.params["objective"] == spec["parameters"]["objective"]
        replay = model.predict(x.loc[vm],num_threads=threads)+shared.thermal_anchor(x.loc[vm])
        np.testing.assert_array_equal(replay,np.load(out/"component.npy"))
        old, final, available, paths = shared.comparison_sources(fold,valid)
        assembled = final + .75*.75*(1-.1*available)*(replay-old)
        np.testing.assert_array_equal(assembled,np.load(out/"ensemble.npy"))
        for name, expected in metrics["source_sha256"].items(): assert shared.sha(ROOT/name) == expected,name
        rescored = shared.slices(fit,valid,final,assembled)
        assert rescored == metrics["ensemble"]
        results[fold] = {"saved_model_reload_component_exact":True,"saved_model_reload_final_ensemble_exact":True,
                         "scores_recomputed_exact":True,"id_and_fit_label_hashes_match":True,
                         "model_sha256":shared.sha(out/"model.txt"),"features":len(spec["features"]),"trees":rounds}
    assert cache_inventory()[0] == inputs
    result = {"status":"passed","read_only_no_fits":True,"audit_source_sha256":shared.sha(Path(__file__)),
              "plan_sha256":shared.sha(folder/"plan.json"),"feature_cache_bytes":inputs,
              "feature_cache_bytes_match_prior_frozen_production_contract":original_contract,
              "timing":"Development post-fit audit; current feature bytes equal the earlier frozen production inventory and reproduce both saved outputs exactly.",
              "folds":results}
    path=folder/"replay_audit.json"
    if path.exists(): assert shared.read(path)==result,"Refuse changed audit overwrite"
    else: shared.save(path,result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch",required=True,choices=["indoor_thermal_long","indoor_noannual"])
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.threads<=3:parser.error("At most 3 threads")
    audit(args.branch,args.threads)
