"""Development-only fan distribution with point masses at zero and thirty.

Fit a 3-class classifier and interior-only conditional quantiles. April and
September are development folds with early stopping; May/July remain reserved.
All artifacts are isolated from v4. Run April first and stop if both declared
blends worsen MAE by more than 0.01, otherwise continue to September.
"""
from __future__ import annotations

import argparse
import ast
import copy
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features, mixture_median, params as hurdle_params

OUT = ROOT / "experiments/results/fan_three_mass"
LEVELS = [.1, .3, .5, .7, .9]
FOLDS = {"april": ("2017-04-01", "2017-05-01"),
         "september": ("2017-09-01", "2017-10-01")}
COUNTS = {
    "base": {"april": [307,434,471,1000], "september": [549,426,990,999]},
    "thermal_long": {"april": [268,462,537,1086], "september": [600,456,1782,3993]},
}


def file_digest(path):
    """Local helper avoids a circular import when another runner uses median."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest_array(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def three_mass_median(probability, quantiles):
    p = np.asarray(probability, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or q.shape != (len(p), len(LEVELS)):
        raise ValueError("Invalid probability/quantile shapes")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or (p < 0).any():
        raise ValueError("Invalid probabilities/quantiles")
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8)
    p0, pmid, p30 = p.T
    alpha = np.clip((.5 - p0) / np.maximum(pmid, 1e-15), 0, 1)
    # Sorting prevents quantile crossings. Endpoints are an explicit bounded
    # interpolation approximation, not fitted q0/q1 of the interior component.
    curve = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q, 0, 30), axis=1), np.full(len(q), 30)])
    levels = np.array([0, *LEVELS, 1])
    right = np.searchsorted(levels, alpha, side="right").clip(1, len(levels)-1)
    left = right - 1
    fraction = (alpha-levels[left])/(levels[right]-levels[left])
    row = np.arange(len(q))
    value = curve[row,left]*(1-fraction)+curve[row,right]*fraction
    value = np.where(p30 >= .5, 30, value)
    return np.where(p0 >= .5, 0, value)


def selfcheck():
    p = np.array([[.6,.3,.1],[.1,.3,.6],[.25,.5,.25],[0,1,0],[.49,.5,.01],[.5,0,.5]])
    q = np.tile(np.array(LEVELS)*30, (len(p),1))
    expected = np.array([0,30,15,15,.6,0])
    np.testing.assert_allclose(three_mass_median(p,q), expected)
    np.testing.assert_allclose(three_mass_median(p,q[:,::-1]), expected)
    order = [5,1,4,2,0,3]
    np.testing.assert_allclose(three_mass_median(p[order],q[order]), expected[order])
    return {"mass_boundaries":True,"interior_linear_quantile":True,
            "quantile_crossing_sort":True,"row_order":True,
            "exact_tie_at_0_and_30": "zero selected, also a valid median"}


def sources(fold, family):
    folder = ROOT / "experiments/results/hurdle" / family
    files = {"ids": folder/f"{fold}_id.npy", "probability": folder/f"{fold}_fan_energy_probability.npy",
             "quantiles": folder/f"{fold}_fan_energy_quantiles.npy",
             "prediction": folder/f"{fold}_prediction.npy", "configuration": folder/"configuration.json"}
    for name in ["classifier", "q0.1", "q0.3", "q0.5"]:
        files[name] = folder/"models"/fold/f"fan_energy_{name}.txt"
    if family == "thermal_long" and fold == "september":
        extra = ROOT / "experiments/results/hurdle/thermal_fan_q50_4000"
        files.update(quantiles=extra/"september_fan_energy_quantiles.npy",
                     prediction=extra/"september_fan_energy_prediction.npy",
                     extended_ids=extra/"september_id.npy")
        files["q0.5"] = extra/"fan_energy_q0.5.txt"
    return files


def declaration():
    recipe_file = ROOT / "experiments/recipes/frozen_v4.json"
    recipe = json.loads(recipe_file.read_text())
    spec = recipe["components"]["fan_energy__hurdle_thermal_q50_3993"]
    assert len(spec["features"]) == 141
    p = hurdle_params(SimpleNamespace(threads=3), "multiclass")
    p.update(num_class=3, metric="multi_logloss")
    return {"hypothesis": "Explicit 0 and 30 point masses may improve fan saturation prediction.",
            "features": spec["features"], "categorical_features": spec["categorical_features"],
            "classifier_parameters":p, "class_labels":{"zero":0,"interior_0_to_30":1,"thirty":2},
            "classifier_maximum_rounds":1500,"quantile_maximum_rounds":2000,
            "early_stopping_patience":100,"quantile_levels":LEVELS,
            "quantile_training": "Only observed labels strictly between 0 and 30; pinball metric at each corresponding alpha",
            "median": "p0>=.5 => 0; else p30>=.5 => 30; else interpolate interior at (.5-p0)/pmid with q0=0,q1=30 endpoints",
            "variants": {"control": ".5 base + .5 matching old thermal",
                         "replace_thermal": ".5 base + .5 three_mass",
                         "blend_thermal": ".5 base + .25 matching old thermal + .25 three_mass"},
            "postprocessing":"clip [0,30] then nearest .25; raw scores retained",
            "folds":{k:list(v) for k,v in FOLDS.items()},"reserved_months":["may","july"],
            "continuation_rule": "Stop after April iff BOTH candidate processed fan MAEs exceed control by >0.01; otherwise run September unchanged",
            "control_counts":COUNTS,
            "control_note": "April uses April-selected thermal_long and base counts as matching development control, not a fixed-September-v4 replay; September is v4-compatible fan control.",
            "frozen_v4_sha256":file_digest(recipe_file),
            "cache_signature":json.loads((ROOT/"experiments/cache/frozen_runner_cache_manifest.json").read_text()),
            "control_source_sha256": {str(p.relative_to(ROOT)):file_digest(p) for fold in FOLDS for family in COUNTS for p in sources(fold,family).values()}}


def read_control(fold, family, valid, plan):
    files = sources(fold, family)
    for path in files.values():
        assert file_digest(path) == plan["control_source_sha256"][str(path.relative_to(ROOT))]
    np.testing.assert_array_equal(np.load(files["ids"]), valid.id.to_numpy())
    if "extended_ids" in files:
        np.testing.assert_array_equal(np.load(files["extended_ids"]), valid.id.to_numpy())
    config = json.loads(files["configuration"].read_text())
    if family == "thermal_long":
        assert config["features"] == plan["features"]
    for head, count in zip(["classifier","q0.1","q0.3","q0.5"], COUNTS[family][fold]):
        model = lgb.Booster(model_file=str(files[head]))
        assert model.num_trees() == count and model.feature_name() == config["features"]
        assert model.params["objective"] == ("binary" if head == "classifier" else "quantile")
        if head != "classifier": assert float(model.params["alpha"]) == float(head[1:])
        del model
    p,q = np.load(files["probability"]),np.load(files["quantiles"])
    assert p.shape == (len(valid),) and q.shape == (len(valid),3)
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((p>=0)&(p<=1)).all()
    value = mixture_median(p,q,[.1,.3,.5])
    stored = np.load(files["prediction"])
    if stored.ndim == 2: stored=stored[:,3]
    np.testing.assert_allclose(value,stored,atol=1e-10,rtol=1e-10)
    return value


def fit_head(name, par, cap, xx, train_y, xv, valid_y, directory, plan_hash, ids_hash, feature_names, cats):
    path = directory / f"{name}.txt"
    meta = directory / f"{name}.json"
    contract = {"parameters":par,"maximum_rounds":cap,"patience":100,"plan_sha256":plan_hash,
                "fit_id_sha256":ids_hash,"train_labels_sha256":digest_array(train_y),
                "evaluation_labels_sha256":digest_array(valid_y),
                "features":feature_names,"categorical_features":cats,"lightgbm":lgb.__version__}
    if meta.exists():
        result = json.loads(meta.read_text())
        if result["contract"] != contract or not path.is_file() or file_digest(path) != result["model_sha256"]:
            raise ValueError(f"Stale/corrupt model: {path}")
        model = lgb.Booster(model_file=str(path))
        print(f"Reuse {directory.parent.name} {name} at {result['selected_rounds']} rounds",flush=True)
        return model,result
    print(f"Fit {directory.parent.name} {name}: {len(train_y):,} labels, max {cap}",flush=True)
    begin=time.monotonic()
    ds=lgb.Dataset(xx,label=train_y,categorical_feature=cats)
    vs=lgb.Dataset(xv,label=valid_y,reference=ds)
    history={}
    model=lgb.train(par,ds,num_boost_round=cap,valid_sets=[vs],valid_names=["development"],
                    callbacks=[lgb.early_stopping(100,verbose=False),lgb.record_evaluation(history)])
    selected=model.best_iteration
    model.save_model(str(path),num_iteration=selected)
    loaded=lgb.Booster(model_file=str(path))
    classes=3 if par["objective"] == "multiclass" else 1
    assert loaded.num_trees()==classes*selected and loaded.current_iteration()==selected
    assert loaded.feature_name()==feature_names
    result={"contract":contract,"selected_rounds":selected,"num_trees":loaded.num_trees(),
            "reached_cap":len(next(iter(history["development"].values())))==cap,
            "best_score":dict(model.best_score["development"]),"seconds":time.monotonic()-begin,
            "model_sha256":file_digest(path)}
    save(meta,result);save(directory/f"{name}_history.json",history)
    print(f"Selected {name}: {selected} iterations/{loaded.num_trees()} trees, {result['seconds']:.1f}s",flush=True)
    del model,ds,vs
    gc.collect()
    return loaded,result


def metrics(valid,pred,slices):
    y=valid.fan_energy.to_numpy(dtype=float)
    results={}
    for key,mask in slices.items():
        take=np.asarray(mask)&np.isfinite(y)
        results[key]={"rows":int(take.sum()),"mae":float(np.abs(y[take]-pred[take]).mean()) if take.any() else None,
                      "prediction_mean":float(pred[take].mean()) if take.any() else None}
    return results


def run_fold(fold,raw,x,plan,args,signature):
    begin=time.monotonic()
    start,end=[pd.Timestamp(d,tz="UTC") for d in FOLDS[fold]]
    fm=raw.timestamp.lt(start)
    vm=raw.timestamp.ge(start)&raw.timestamp.lt(end)
    assert not (fm&vm).any()
    fit,valid=[raw.loc[m].reset_index(drop=True) for m in [fm,vm]]
    xx,xv=[x.loc[m].reset_index(drop=True) for m in [fm,vm]]
    observed=fit.fan_energy.notna().to_numpy();vo=valid.fan_energy.notna().to_numpy()
    for y in [fit.loc[observed,"fan_energy"],valid.loc[vo,"fan_energy"]]:
        assert y.between(0,30).all()
    folder=OUT/fold;models=folder/"models";models.mkdir(parents=True,exist_ok=True)
    base=read_control(fold,"base",valid,plan)
    thermal=read_control(fold,"thermal_long",valid,plan)
    plan_hash=file_digest(OUT/"plan.json")
    fit_hash=digest_array(fit.id)
    def classes(frame,mask):
        y=frame.loc[mask,"fan_energy"].to_numpy()
        return np.where(y==0,0,np.where(y==30,2,1)).astype(np.int32)
    par=dict(plan["classifier_parameters"],num_threads=args.threads)
    model,clf_meta=fit_head("classifier",par,1500,xx.loc[observed],classes(fit,observed),
                          xv.loc[vo],classes(valid,vo),models,plan_hash,fit_hash,plan["features"],plan["categorical_features"])
    probability=model.predict(xv,num_threads=args.threads)
    del model
    np.save(folder/"probability.npy",probability)
    interior=observed&fit.fan_energy.gt(0).to_numpy()&fit.fan_energy.lt(30).to_numpy()
    vi=vo&valid.fan_energy.gt(0).to_numpy()&valid.fan_energy.lt(30).to_numpy()
    heads={"classifier":clf_meta};quantiles=[]
    for alpha in LEVELS:
        par=hurdle_params(SimpleNamespace(threads=args.threads),"quantile")
        par.update(alpha=alpha,metric="quantile")
        model,metadata=fit_head(f"q{alpha}",par,2000,xx.loc[interior],fit.loc[interior,"fan_energy"],
                               xv.loc[vi],valid.loc[vi,"fan_energy"],models,plan_hash,fit_hash,plan["features"],plan["categorical_features"])
        quantiles.append(model.predict(xv,num_threads=args.threads));heads[str(alpha)]=metadata
        del model;gc.collect()
    quantiles=np.column_stack(quantiles)
    three=three_mass_median(probability,quantiles)
    candidates={"control":.5*base+.5*thermal,"replace_thermal":.5*base+.5*three,
                "blend_thermal":.5*base+.25*thermal+.25*three}
    counts=fit.loc[observed].groupby("household_id").size()
    slices={"overall":np.ones(len(valid),bool),"truth_zero":valid.fan_energy.eq(0),
            "truth_thirty":valid.fan_energy.eq(30),"truth_interior":valid.fan_energy.gt(0)&valid.fan_energy.lt(30),
            "cold_lt50":valid.Outdoor_Temperature.lt(50),"warm_ge80":valid.Outdoor_Temperature.ge(80),
            "known_household":valid.household_id.isin(fit.household_id),
            "new_household":~valid.household_id.isin(fit.household_id),
            "short_history_lt672":valid.household_id.map(counts).fillna(0).lt(672)}
    report={"fold":fold,"mode":"development early stopping, not untouched confirmation",
            "plan_sha256":plan_hash,"script_sha256":file_digest(Path(__file__)),
            "cache_signature":signature,"fit_id_sha256":fit_hash,"evaluation_id_sha256":digest_array(valid.id),
            "fit_labels_sha256":digest_array(fit.fan_energy),"fit_rows":len(fit),"validation_rows":len(valid),
            "fit_class_counts":np.bincount(classes(fit,observed),minlength=3).tolist(),
            "validation_class_counts":np.bincount(classes(valid,vo),minlength=3).tolist(),
            "heads":heads,"raw":{},"processed":{}}
    for name,value in candidates.items():
        processed=np.round(np.clip(value,0,30)/.25)*.25
        assert np.isfinite(processed).all() and ((processed>=0)&(processed<=30)).all()
        np.save(folder/f"{name}_raw.npy",value);np.save(folder/f"{name}_processed.npy",processed)
        report["raw"][name]=metrics(valid,value,slices)
        report["processed"][name]=metrics(valid,processed,slices)
    ref=(ROOT/"experiments/results/hurdle/thermal_long/april_v3_fan_only_predictions.npy" if fold=="april"
         else ROOT/"experiments/results/hurdle/thermal_fan_q50_4000/september_extended_q05_predictions.npy")
    np.testing.assert_array_equal(np.load(folder/"control_processed.npy"),np.load(ref)[:,3])
    baseline_score=report["processed"]["control"]["overall"]["mae"]
    report["candidate_mae_deltas"]={name:report["processed"][name]["overall"]["mae"]-baseline_score for name in ["replace_thermal","blend_thermal"]}
    report["weighted_score_deltas"]={k:.2*v for k,v in report["candidate_mae_deltas"].items()}
    report["april_stop_triggered"]=fold=="april" and all(v>.01 for v in report["candidate_mae_deltas"].values())
    report["elapsed_seconds"]=time.monotonic()-begin
    np.save(folder/"quantiles.npy",quantiles);np.save(folder/"three_mass_raw.npy",three);np.save(folder/"id.npy",valid.id.to_numpy())
    valid[["id","timestamp","household_id","Outdoor_Temperature","fan_energy"]].to_csv(folder/"evaluation_rows.csv.gz",index=False)
    save(folder/"metrics.json",report)
    print(json.dumps({"fold":fold,"mae":{k:v["overall"]["mae"] for k,v in report["processed"].items()},
                      "deltas":report["candidate_mae_deltas"],"stop":report["april_stop_triggered"]},indent=2),flush=True)
    del fit,valid,xx,xv;gc.collect()
    return report


def export_recipes():
    """Freeze September counts; export only, never load data or train models."""
    plan=json.loads((OUT/"plan.json").read_text())
    evidence={fold:json.loads((OUT/fold/"metrics.json").read_text()) for fold in FOLDS}
    original_path=ROOT/"experiments/recipes/frozen_v4.json"
    assert file_digest(original_path)==plan["frozen_v4_sha256"]
    baseline=json.loads(original_path.read_text())
    head_order=["classifier",*map(str,LEVELS)]
    heads=evidence["september"]["heads"]
    rounds={head:heads[head]["selected_rounds"] for head in head_order}
    model_hashes={}
    for head in head_order:
        filename="classifier.txt" if head=="classifier" else f"q{head}.txt"
        path=OUT/"september/models"/filename
        assert file_digest(path)==heads[head]["model_sha256"]
        model=lgb.Booster(model_file=str(path))
        assert model.num_trees()==rounds[head]*(3 if head=="classifier" else 1)
        assert model.feature_name()==plan["features"]
        model_hashes[str(path.relative_to(ROOT))]=file_digest(path)
    parameters=dict(plan["classifier_parameters"])
    for name in ["objective","metric","num_class"]: parameters.pop(name,None)
    spec={"source":"fan_three_mass","target":"fan_energy","rounds_selected_on":"september",
          "anchor":"none","kind":"fan_three_mass","features":plan["features"],
          "categorical_features":plan["categorical_features"],"parameters":parameters,
          "levels":LEVELS,"rounds":rounds,"mass_values":[0,30]}
    assert len(spec["features"])==141
    key="fan_energy__fan_three_mass_thermal"
    old="fan_energy__hurdle_thermal_q50_3993"
    base="fan_energy__hurdle_base"
    export_file=OUT/"recipe_exports.json"
    created=(json.loads(export_file.read_text())["created_utc"] if export_file.exists()
             else datetime.now(timezone.utc).isoformat())
    outputs={}
    for variant,old_weight,new_weight in [("replace_thermal",0,.5),("blend_thermal",.25,.25)]:
        recipe=copy.deepcopy(baseline)
        recipe["description"]=f"Unselected fixed candidate: v4 fan {variant} with explicit 0/30 point masses; September-frozen head counts, unchanged other targets and postprocessing."
        recipe["frozen_at_utc"]=created
        recipe["components"][key]=copy.deepcopy(spec)
        recipe["targets"]["fan_energy"]["members"]=[{"component":base,"weight":.5}]
        if old_weight: recipe["targets"]["fan_energy"]["members"].append({"component":old,"weight":old_weight})
        else: del recipe["components"][old]
        recipe["targets"]["fan_energy"]["members"].append({"component":key,"weight":new_weight})
        assert recipe["neural"]==baseline["neural"] and recipe["energy_quantum"]==baseline["energy_quantum"]
        for target in ["indoor_temperature","cooling_energy","heating_energy"]:
            assert recipe["targets"][target]==baseline["targets"][target]
        for component in baseline["components"]:
            if component!=old: assert recipe["components"][component]==baseline["components"][component]
        active={m["component"] for cfg in recipe["targets"].values() for m in cfg["members"]}
        assert active==set(recipe["components"])
        path=OUT/f"candidate_{variant}.json"
        if path.exists(): assert json.loads(path.read_text())==recipe,"Refusing to mutate frozen candidate"
        else: save(path,recipe)
        outputs[variant]={"path":str(path.relative_to(ROOT)),"sha256":file_digest(path)}
    training_sources=sorted({m["script_sha256"] for m in evidence.values()})
    current_ast=ast.parse(Path(__file__).read_text())
    methods=["three_mass_median","selfcheck","sources","declaration","read_control","fit_head","metrics","run_fold"]
    source_checks={}
    for sha in training_sources:
        snapshot=OUT/"source_snapshots"/f"{sha}.py"
        assert file_digest(snapshot)==sha
        old_ast=ast.parse(snapshot.read_text())
        for method in methods:
            old_fn=next(n for n in old_ast.body if isinstance(n,ast.FunctionDef) and n.name==method)
            new_fn=next(n for n in current_ast.body if isinstance(n,ast.FunctionDef) and n.name==method)
            assert ast.dump(old_fn)==ast.dump(new_fn),f"Training implementation changed: {method}"
        source_checks[sha]={"snapshot":str(snapshot.relative_to(ROOT)),"training_prediction_function_AST_unchanged":True}
    save(export_file,{"created_utc":created,"candidates":outputs,"rounds":rounds,
          "model_sha256":model_hashes,"training_sources":source_checks,
          "final_script_sha256":file_digest(Path(__file__)),
          "source_finalization_changes":"Replace cross-module SHA helper with identical local hashing; add export-only CLI and recipe export. Training/prediction ASTs unchanged.",
          "capped_heads":[head for head in head_order if heads[head]["reached_cap"]],
          "classifier_tree_multiplier":3,"other_targets_unchanged":True,
          "reserved_folds_run":False})
    print(json.dumps(outputs,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads",type=int,choices=[1,2,3],default=3)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--export-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    checks=selfcheck();save(OUT/"selfcheck.json",checks)
    plan=declaration();path=OUT/"plan.json"
    if path.exists():
        assert json.loads(path.read_text())==plan,"Immutable declaration changed"
    else:save(path,plan)
    if args.plan_only:
        print("Frozen plan:",path,flush=True);return
    if args.export_only:
        export_recipes();return
    signature=json.loads((ROOT/"experiments/cache/frozen_runner_cache_manifest.json").read_text())
    for name,expected in signature.items():assert file_digest(ROOT/name)==expected,f"Stale cache: {name}"
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl")
    x=load_features("train","thermal")
    assert list(x.columns)==plan["features"] and x.index.equals(raw.index)
    for fold in FOLDS:
        result=run_fold(fold,raw,x,plan,args,signature)
        if result["april_stop_triggered"]:
            save(OUT/"decision.json",{"status":"rejected_after_april","rule":plan["continuation_rule"],"deltas":result["candidate_mae_deltas"]})
            print("Both April blends clearly worsen; stopping before September per declaration.",flush=True)
            break
    else:
        export_recipes()


if __name__=="__main__":
    main()
