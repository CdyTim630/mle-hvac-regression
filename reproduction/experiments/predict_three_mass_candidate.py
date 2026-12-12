"""Separate, acceptance-gated full-data fan candidate; never overwrite v4.

This module does not modify the frozen runner. It only fits the selected six
three-mass heads, reads the protected v4 base-fan component, and preserves the
other three CSV targets exactly as round-trip parsed numeric values.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import forward_target_check as checker
from experiments.fan_three_mass import three_mass_median, file_digest

TARGETS=["indoor_temperature","cooling_energy","heating_energy","fan_energy"]
COLUMNS=["id",*TARGETS]
BASE_KEY="fan_energy__hurdle_base"
LEVELS=[.1,.3,.5,.7,.9]
EXPECTED_ROWS=883200
CONTROL=ROOT/"experiments/results/optimization_v5"


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def read_json(path):return json.loads(Path(path).read_text())


def sha_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def verify_hashes(mapping,root=ROOT):
    for relative,expected in mapping.items():
        path=root/relative
        if not path.is_file() or file_digest(path)!=expected:
            raise ValueError(f"Protected/source artifact changed: {path}")


def validate_acceptance(path,selection,recipe,root=ROOT,selection_path=None):
    if not Path(path).is_file():raise ValueError("Five-fold acceptance is not recorded; full-data execution is disabled")
    acceptance=read_json(path)
    if acceptance.get("status")!="accepted_for_full_data_candidate":
        raise ValueError("Candidate has not passed the frozen confirmation policy")
    if acceptance.get("candidate_file_sha256")!=selection["candidate_file_sha256"]:
        raise ValueError("Acceptance refers to a different candidate")
    selection_path=Path(selection_path) if selection_path is not None else root/"experiments/results/optimization_v5/selection.json"
    policy_path=selection_path.parent/selection["policy"]
    if (acceptance["selection_sha256"]!=file_digest(selection_path)
            or acceptance["policy_sha256"]!=file_digest(policy_path)):
        raise ValueError("Acceptance selection/policy hash mismatch")
    checks=acceptance.get("checks",{})
    required={"may","july","march","august","winter"}
    if set(checks)!=required:raise ValueError("Acceptance must contain exactly all five confirmation folds")
    expected_recipe=checker.runner.digest(recipe)
    expected_baseline=checker.runner.digest(read_json(root/"experiments/recipes/frozen_v4.json"))
    verified={}
    for fold in sorted(required):
        entry=checks[fold];metrics_path=root/entry["metrics_path"]
        if file_digest(metrics_path)!=entry["metrics_sha256"]:
            raise ValueError(f"Confirmation metrics changed: {fold}")
        metrics=read_json(metrics_path)
        if metrics.get("fold")!=fold:raise ValueError(f"Wrong confirmation fold: {fold}")
        family="new_forward_three_mass" if fold in {"may","july"} else "existing_folds_three_mass"
        declared_path=metrics_path.parent.parent/"declaration.json"
        if file_digest(declared_path)!=acceptance["declaration_sha256"][family]:
            raise ValueError(f"Acceptance declaration hash mismatch: {fold}")
        saved_declaration=read_json(declared_path)
        if fold in {"may","july"}:
            overall=metrics["targets"]["fan_energy"]["overall"]
            baseline,candidate=overall["baseline_mae"],overall["candidate_mae"]
            declaration=metrics["comparison"]
            if declaration!=saved_declaration:raise ValueError("Inline confirmation declaration differs from its frozen file")
            weighted=overall["weighted_score_delta"]
            sources={"experiments/forward_target_check.py":declaration["source_sha256"],
                     "experiments/fan_three_mass.py":declaration["three_mass_source_sha256"]}
        else:
            overall=metrics["slices"]["overall"]
            baseline,candidate=overall["baseline_fan_mae"],overall["candidate_fan_mae"]
            if file_digest(declared_path)!=metrics["declaration_sha256"]:
                raise ValueError(f"Confirmation declaration changed: {fold}")
            declaration=read_json(declared_path);sources=declaration["source_sha256"]
            weighted=overall["weighted_delta"]
            if metrics.get("immutable_control_sources_unchanged") is not True:
                raise ValueError("Confirmation did not verify protected control sources")
        if declaration["candidate_sha256"]!=expected_recipe:
            raise ValueError(f"Different recipe was confirmed: {fold}")
        if declaration["baseline_sha256"]!=expected_baseline:
            raise ValueError(f"Different baseline was used for confirmation: {fold}")
        verify_hashes(sources,root)
        if not np.isfinite([baseline,candidate]).all():raise ValueError("Non-finite acceptance score")
        delta=float(candidate-baseline)
        if not np.isclose(weighted,.2*delta,rtol=1e-12,atol=1e-12):raise ValueError("Confirmation weighted delta is inconsistent")
        if not np.isclose(delta,entry["fan_mae_delta"],rtol=1e-12,atol=1e-12):
            raise ValueError(f"Incorrect recorded acceptance delta: {fold}")
        passed=delta<0 if fold in {"may","july"} else delta<=.01
        if not passed or entry.get("passed") is not True:
            raise ValueError(f"Frozen acceptance criterion failed: {fold}")
        verified[fold]={"metrics_path":entry["metrics_path"],"metrics_sha256":entry["metrics_sha256"],
                        "fan_mae_delta":delta,"criterion":"<0" if fold in {"may","july"} else "<=0.01"}
    return verified


def validate_recipe(recipe,baseline):
    checker.validate_isolated_change(baseline,recipe,["fan_energy"])
    members=recipe["targets"]["fan_energy"]["members"]
    if len(members)!=2 or members[0]!={"component":BASE_KEY,"weight":.5} or members[1]["weight"]!=.5:
        raise ValueError("Only the selected .5 base + .5 three-mass candidate is supported")
    key=members[1]["component"];spec=recipe["components"][key]
    if (spec["kind"]!="fan_three_mass" or spec["target"]!="fan_energy" or spec["levels"]!=LEVELS
            or spec.get("mass_values")!=[0,30] or spec["anchor"]!="none"
            or {"objective","metric","num_class","alpha"}&set(spec["parameters"])):
        raise ValueError("Invalid three-mass component specification")
    if recipe["components"][BASE_KEY]!=baseline["components"][BASE_KEY]:
        raise ValueError("Protected base-fan component changed")
    cfg=recipe["targets"]["fan_energy"]
    if (cfg.get("cap")!=30 or cfg.get("zero_threshold",0)!=0 or cfg.get("local_weight",0)!=0
            or recipe["energy_quantum"]!=.25 or recipe.get("neural",{}).get("weights",[0]*4)[3]!=0):
        raise ValueError("Unexpected fan postprocessing/contribution")
    if set(spec["rounds"])!={"classifier",*map(str,LEVELS)}:
        raise ValueError("Exactly six head counts are required")
    return key,spec


def validate_paths(output,submission,protected,root=ROOT):
    output,submission=Path(output).resolve(),Path(submission).resolve()
    protected_roots=[root/"optimized/frozen_v4",root/"artifacts",root/"experiments/baseline_public_1.87264",
                     root/"experiments/cache",root/"ntu-115-1-ml-learning-tech-reg-game"]
    protected_files={(root/p).resolve() for p in protected}
    protected_files|={root/"submission.csv",root/"submission_optimized.csv"}
    if output==root/"optimized" or not output.is_relative_to(root/"optimized"):
        raise ValueError("Use a dedicated new directory under optimized/")
    for destination in [output,submission]:
        if destination in protected_files or any(destination.is_relative_to(p.resolve()) for p in protected_roots):
            raise ValueError(f"Protected destination: {destination}")
    if not submission.is_relative_to(root) or submission.suffix!=".csv":
        raise ValueError("Submission must be a new workspace CSV")
    marker=output/"pipeline_contract.json"
    if output.exists() and any(output.iterdir()) and not marker.is_file():
        raise ValueError("Output directory is not empty and is not owned by this pipeline")
    return output,submission


def verify_boosters(directory,spec):
    result={}
    for head in ["classifier",*map(str,spec["levels"])]:
        path=directory/("classifier.txt" if head=="classifier" else f"q{head}.txt")
        if not path.is_file():raise ValueError(f"Missing persisted head: {path}")
        model=lgb.Booster(model_file=str(path))
        multiple=3 if spec["kind"]=="fan_three_mass" and head=="classifier" else 1
        objective=("multiclass" if multiple==3 else "binary") if head=="classifier" else "quantile"
        if (model.num_trees()!=multiple*spec["rounds"][head] or model.feature_name()!=spec["features"]
                or model.params["objective"]!=objective
                or (head!="classifier" and not np.isclose(float(model.params["alpha"]),float(head)))):
            raise ValueError(f"Incorrect persisted head schema/objective/rounds: {path}")
        if multiple==3 and model.num_model_per_iteration()!=3:raise ValueError("Invalid multiclass layout")
        result[path.name]=file_digest(path)
    return result


def strict_prediction(spec,fit,valid,xv,directory,signature,threads):
    """Read-only prediction: no fallback to any fitting function is possible."""
    expected=checker.manifest(spec,fit,signature)
    meta=directory/"manifest.json";inventory=directory/"model_integrity.json"
    if not meta.is_file() or read_json(meta)!=expected or not inventory.is_file():
        raise ValueError("Missing/incompatible model manifest or integrity inventory in predict-only mode")
    integrity=read_json(inventory)
    if integrity["manifest_sha256"]!=file_digest(meta):raise ValueError("Model manifest hash changed")
    required={"classifier.txt",*[f"q{a}.txt" for a in spec["levels"]]}
    if set(integrity["model_sha256"])!=required:raise ValueError("Incomplete model inventory")
    for name in required:
        path=directory/name
        if not path.is_file() or file_digest(path)!=integrity["model_sha256"][name]:
            raise ValueError(f"Missing/corrupt persisted model: {path}")
    if integrity["prediction_id_sha256"]!=sha_array(valid.id.to_numpy()):raise ValueError("Checkpoint belongs to different prediction rows")
    hashes=verify_boosters(directory,spec)
    if hashes!=integrity["model_sha256"]:raise ValueError("Persisted model bytes changed")
    np.testing.assert_array_equal(np.load(directory/"prediction_ids.npy"),valid.id.to_numpy())
    outputs={}
    for head in ["classifier",*map(str,spec["levels"])]:
        path=directory/("classifier.txt" if head=="classifier" else f"q{head}.txt")
        model=lgb.Booster(model_file=str(path))
        outputs[head]=model.predict(xv.loc[:,spec["features"]],num_threads=threads)
    prediction=three_mass_median(outputs["classifier"],np.column_stack([outputs[str(a)] for a in spec["levels"]]))
    if not np.isfinite(prediction).all():raise ValueError("Non-finite three-mass output")
    return prediction,hashes


def candidate_component(spec,fit,valid,x,xv,directory,signature,threads,predict_only):
    if predict_only:
        return strict_prediction(spec,fit,valid,xv,directory,signature,threads)
    if (directory/"model_integrity.json").is_file():
        return strict_prediction(spec,fit,valid,xv,directory,signature,threads)
    if (directory/"manifest.json").is_file() and read_json(directory/"manifest.json")!=checker.manifest(spec,fit,signature):
        raise ValueError("Refusing to refit incompatible models in an existing candidate directory")
    pred=checker.fit_component(spec,fit,valid,x,xv,directory,signature,threads,prior=[])
    hashes=verify_boosters(directory,spec)
    save(directory/"model_integrity.json",{"manifest_sha256":file_digest(directory/"manifest.json"),
          "model_sha256":hashes,"prediction_id_sha256":sha_array(valid.id.to_numpy())})
    return pred,hashes


def protected_base(spec,fit,valid,signature):
    directory=ROOT/"optimized/frozen_v4/test/models/fan_energy"/BASE_KEY
    if read_json(directory/"manifest.json")!=checker.manifest(spec,fit,signature):
        raise ValueError("Protected v4 base-fan manifest is incompatible")
    audit=read_json(ROOT/"optimized/frozen_v4/test/final_audit.json")
    required=["manifest.json","prediction_ids.npy","predictions.npy","probability.npy","quantiles.npy",
              "classifier.txt", "q0.1.txt", "q0.3.txt", "q0.5.txt"]
    hashes={}
    for name in required:
        path=directory/name;key=str(path.relative_to(ROOT/"optimized/frozen_v4"))
        expected=audit["model_artifact_sha256"][key]
        if file_digest(path)!=expected:raise ValueError(f"Protected base artifact changed: {path}")
        hashes[str(path.relative_to(ROOT))]=expected
    verify_boosters(directory,spec)
    np.testing.assert_array_equal(np.load(directory/"prediction_ids.npy"),valid.id.to_numpy())
    pred=np.load(directory/"predictions.npy")
    reconstructed=checker.runner.mixture_median(np.load(directory/"probability.npy"),np.load(directory/"quantiles.npy"),spec["levels"])
    np.testing.assert_allclose(pred,reconstructed,atol=1e-12,rtol=1e-12)
    if pred.shape!=(len(valid),) or not np.isfinite(pred).all() or (pred<0).any():
        raise ValueError("Invalid protected base predictions")
    return pred,hashes


def assemble(protected_csv,sample,valid_ids,fan,expected_rows):
    baseline=pd.read_csv(protected_csv,float_precision="round_trip")
    if list(baseline.columns)!=COLUMNS or list(sample.columns)!=COLUMNS:
        raise ValueError("Submission/schema mismatch")
    for ids in [baseline.id,sample.id,pd.Series(valid_ids)]:
        if len(ids)!=expected_rows or ids.isna().any() or not ids.is_unique:
            raise ValueError("Wrong row count or duplicated/missing IDs")
    if set(baseline.id)!=set(sample.id) or set(valid_ids)!=set(sample.id):
        raise ValueError("ID set mismatch")
    if np.shape(fan)!=(expected_rows,) or not np.isfinite(fan).all():raise ValueError("Invalid fan shape/values")
    result=baseline.set_index("id").loc[sample.id].reset_index()
    original=result[TARGETS[:3]].to_numpy().copy()
    result["fan_energy"]=pd.Series(fan,index=valid_ids).loc[sample.id].to_numpy()
    values=result[TARGETS].to_numpy()
    if not np.isfinite(values).all() or (values[:,1:]<0).any() or (result.fan_energy>30).any():
        raise ValueError("Invalid final predictions")
    np.testing.assert_array_equal(result[TARGETS[:3]].to_numpy(),original)
    return result,original


def write_csv_safely(result,original,path,owned_outputs):
    if path.exists() and owned_outputs.get(str(path))!=file_digest(path):
        raise ValueError("Refusing to overwrite a CSV not previously produced by this exact pipeline")
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp_name=tempfile.mkstemp(prefix=".three_mass_",suffix=".csv",dir=path.parent)
    os.close(fd);tmp=Path(tmp_name)
    try:
        result.to_csv(tmp,index=False,float_format="%.17g")
        replay=pd.read_csv(tmp,float_precision="round_trip")
        if list(replay.columns)!=COLUMNS:raise ValueError("Written CSV schema mismatch")
        np.testing.assert_array_equal(replay.id.to_numpy(),result.id.to_numpy())
        np.testing.assert_array_equal(replay[TARGETS[:3]].to_numpy(),original)
        np.testing.assert_array_equal(replay.fan_energy.to_numpy(),result.fan_energy.to_numpy())
        values=replay[TARGETS].to_numpy()
        if not np.isfinite(values).all() or (values[:,1:]<0).any():raise ValueError("Written CSV has invalid numbers")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return file_digest(path)


def run(args):
    selection=read_json(args.selection)
    recipe_path=ROOT/selection["candidate_path"]
    if file_digest(recipe_path)!=selection["candidate_file_sha256"]:raise ValueError("Selected recipe file changed")
    recipe=read_json(recipe_path)
    confirmation=validate_acceptance(args.acceptance,selection,recipe,selection_path=args.selection)
    plan=read_json(CONTROL/"plan.json");protected=dict(plan["protected_sha256"])
    audit=read_json(ROOT/"optimized/frozen_v4/test/final_audit.json")
    protected["submission.csv"]=audit["original_submission_unchanged_sha256"]
    protected["experiments/baseline_public_1.87264/submission.csv"]=audit["original_submission_unchanged_sha256"]
    verify_hashes(protected)
    output,submission=validate_paths(args.output_dir,args.submission,protected)
    baseline=read_json(ROOT/"experiments/recipes/frozen_v4.json")
    key,spec=validate_recipe(recipe,baseline)
    source_names=["experiments/predict_three_mass_candidate.py","experiments/fan_three_mass.py",
                  "experiments/forward_target_check.py","train_optimized.py","train_hvac.py",
                  "experiments/hurdle.py","experiments/feature_search.py","experiments/global_search.py"]
    sources_hash={name:file_digest(ROOT/name) for name in source_names}
    cache=ROOT/"experiments/cache"
    signature=read_json(cache/"frozen_runner_cache_manifest.json")
    verify_hashes(signature)
    cache_files=["train.pkl","test.pkl","train_features.pkl","test_features.pkl",
                 "extra_features_train.pkl","extra_features_test.pkl","thermal_features_train.pkl","thermal_features_test.pkl"]
    inputs={str((cache/name).relative_to(ROOT)):file_digest(cache/name) for name in cache_files}
    sample_path=ROOT/"ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv"
    inputs.update({str(sample_path.relative_to(ROOT)):file_digest(sample_path),
                   str(recipe_path.relative_to(ROOT)):file_digest(recipe_path),
                   str(args.selection.resolve().relative_to(ROOT)):file_digest(args.selection),
                   str(args.acceptance.resolve().relative_to(ROOT)):file_digest(args.acceptance)})
    contract={"candidate_file_sha256":selection["candidate_file_sha256"],"sources":sources_hash,
              "inputs":inputs,"feature_signature":signature,"protected_files":protected,
              "lightgbm":lgb.__version__,"numpy":np.__version__,"pandas":pd.__version__,
              "fit":"all original training rows; new six-head fan component only","new_component":key}
    marker=output/"pipeline_contract.json"
    if marker.exists() and read_json(marker)!=contract:raise ValueError("Incompatible pipeline/data/source contract; use a new output directory")
    if args.predict_only and not marker.is_file():raise ValueError("No compatible full-data checkpoint for predict-only")
    output.mkdir(parents=True,exist_ok=True)
    if not marker.exists():
        save(marker,contract);save(output/"recipe.json",recipe)
        for name in source_names:
            destination=output/"source_snapshot"/name;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/name,destination)
    model_dir=output/"test/models/fan_energy"/key
    started=datetime.now(timezone.utc).isoformat()
    run_name="predict" if args.predict_only else "train"
    save(output/f"run_{run_name}.json",{"status":"running","started_utc":started,"submission":str(submission),"contract_sha256":file_digest(marker)})
    fit=pd.read_pickle(cache/"train.pkl").reset_index(drop=True)
    valid=pd.read_pickle(cache/"test.pkl").reset_index(drop=True)
    x=checker.runner.load_features("train","thermal")
    xv=checker.runner.load_features("test","thermal")
    if not x.index.equals(fit.index) or not xv.index.equals(valid.index):raise ValueError("Cached feature alignment mismatch")
    sample=pd.read_csv(sample_path)
    if len(valid)!=EXPECTED_ROWS or not valid.id.is_unique:raise ValueError("Unexpected test ID inventory")
    base,base_hashes=protected_base(baseline["components"][BASE_KEY],fit,valid,signature)
    pred,model_hashes=candidate_component(spec,fit,valid,x,xv,model_dir,signature,args.threads,args.predict_only)
    fan=np.round(np.clip(.5*base+.5*pred,0,30)/.25)*.25
    result,original=assemble(ROOT/"submission_optimized.csv",sample,valid.id.to_numpy(),fan,EXPECTED_ROWS)
    outputs_path=output/"outputs.json"
    owned=read_json(outputs_path) if outputs_path.exists() else {}
    verify_hashes(protected);verify_hashes(base_hashes);verify_hashes(sources_hash)
    submitted_sha=write_csv_safely(result,original,submission,owned)
    owned[str(submission)]=submitted_sha;save(outputs_path,owned)
    np.save(output/"test_ids.npy",valid.id.to_numpy());np.save(output/"fan_predictions.npy",fan)
    verify_hashes(protected);verify_hashes(base_hashes)
    report={"status":"complete","mode":run_name,"started_utc":started,"completed_utc":datetime.now(timezone.utc).isoformat(),
            "submission":str(submission),"submission_sha256":submitted_sha,"rows":EXPECTED_ROWS,
            "recipe_file_sha256":selection["candidate_file_sha256"],"contract_sha256":file_digest(marker),
            "confirmation":confirmation,"protected_sha256":protected,"base_artifacts_sha256":base_hashes,
            "candidate_model_sha256":model_hashes,"test_ids_sha256":sha_array(valid.id.to_numpy()),
            "sample_order_ids_sha256":sha_array(sample.id.to_numpy()),
            "fit_ids_sha256":sha_array(fit.id.to_numpy()),"fit_fan_labels_sha256":sha_array(fit.fan_energy.to_numpy()),
            "other_three_targets_exact_numeric_preservation":True,"csv_roundtrip_exact":True,
            "all_finite":True,"energy_nonnegative":True,"fan_range":[float(fan.min()),float(fan.max())],
            "predict_only_can_train":False,"test_labels_available":False}
    save(output/f"run_{run_name}.json",report)
    print(json.dumps({"submission":str(submission),"sha256":submitted_sha,"rows":EXPECTED_ROWS,"mode":run_name},indent=2))


def acceptance_fixture(root,wrong_baseline=False,delta_override=None):
    """Small complete gate fixture; never reads production validation scores."""
    folder=root/"gate"
    selection_path=folder/"selection.json"
    recipe={"candidate":"fixed"};baseline={"baseline":"protected v4"}
    save(root/"experiments/recipes/frozen_v4.json",baseline)
    save(folder/"candidate.json",recipe);save(folder/"policy.json",{"rule":"fixed"})
    selection={"candidate_file_sha256":file_digest(folder/"candidate.json"),"policy":"policy.json"}
    save(selection_path,selection)
    source_names=["experiments/forward_target_check.py","experiments/fan_three_mass.py","experiments/fan_existing_fold_check.py"]
    for name in source_names:
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("synthetic fixture source\n")
    sources={name:file_digest(root/name) for name in source_names}
    declarations={};checks={}
    for family,new in [("new_forward_three_mass",True),("existing_folds_three_mass",False)]:
        d={"candidate_sha256":checker.runner.digest(recipe),
           "baseline_sha256":"wrong baseline" if wrong_baseline else checker.runner.digest(baseline)}
        if new:d.update(source_sha256=sources[source_names[0]],three_mass_source_sha256=sources[source_names[1]])
        else:d["source_sha256"]=sources
        path=folder/family/"declaration.json";save(path,d);declarations[family]=file_digest(path)
        for fold in (["may","july"] if new else ["march","august","winter"]):
            delta=(delta_override or {}).get(fold,-.1 if new else .005)
            first,second=2.,2.+delta
            if new:m={"fold":fold,"comparison":d,"targets":{"fan_energy":{"overall":{
                "baseline_mae":first,"candidate_mae":second,"weighted_score_delta":.2*(second-first)}}}}
            else:m={"fold":fold,"declaration_sha256":file_digest(path),"immutable_control_sources_unchanged":True,
                    "slices":{"overall":{"baseline_fan_mae":first,"candidate_fan_mae":second,
                                          "weighted_delta":.2*(second-first)}}}
            metrics=folder/family/fold/"metrics.json";save(metrics,m)
            checks[fold]={"metrics_path":str(metrics.relative_to(root)),"metrics_sha256":file_digest(metrics),
                          "fan_mae_delta":second-first,"passed":True}
    acceptance={"status":"accepted_for_full_data_candidate","candidate_file_sha256":selection["candidate_file_sha256"],
                "selection_sha256":file_digest(selection_path),"policy_sha256":file_digest(folder/"policy.json"),
                "declaration_sha256":declarations,"checks":checks}
    acceptance_path=folder/"acceptance.json";save(acceptance_path,acceptance)
    return acceptance_path,selection,recipe,selection_path


def self_test():
    """Run this entry point as an isolated subprocess; only tiny synthetic fits."""
    from unittest.mock import patch
    with tempfile.TemporaryDirectory(prefix="three_mass_pipeline_") as temp:
        root=Path(temp)
        fit=pd.DataFrame({"id":np.arange(60),"fan_energy":np.resize([0.,3.,10.,19.,27.,30.],60)})
        valid=pd.DataFrame({"id":[103,101,102]})
        x=pd.DataFrame({"f":np.arange(60)%6});xv=pd.DataFrame({"f":[3,0,5]})
        spec={"source":"synthetic","target":"fan_energy","anchor":"none","kind":"fan_three_mass",
              "features":["f"],"categorical_features":[],"levels":LEVELS,
              "rounds":{head:1 for head in ["classifier",*map(str,LEVELS)]},
              "parameters":{"learning_rate":.1,"num_leaves":4,"min_data_in_leaf":1,"max_bin":15,
                            "verbosity":-1,"num_threads":1,"seed":20261008}}
        directory=root/"models";signature={"synthetic":"v1"}
        pred,_=candidate_component(spec,fit,valid,x,xv,directory,signature,1,False)
        with patch.object(lgb,"train",side_effect=AssertionError("predict-only attempted training")),patch.object(checker,"fit_component",side_effect=AssertionError("predict-only called fitting helper")):
            replay,_=candidate_component(spec,fit,valid,x,xv,directory,signature,1,True)
            np.testing.assert_array_equal(pred,replay)
            original=(directory/"q0.7.txt").read_bytes();(directory/"q0.7.txt").unlink()
            try: candidate_component(spec,fit,valid,x,xv,directory,signature,1,True)
            except ValueError: pass
            else: raise AssertionError("Missing predict-only model was accepted")
            (directory/"q0.7.txt").write_bytes(original)
            (directory/"q0.7.txt").write_bytes(original+b"\n")
            try: candidate_component(spec,fit,valid,x,xv,directory,signature,1,True)
            except ValueError: pass
            else: raise AssertionError("Corrupt model bytes were accepted")
            (directory/"q0.7.txt").write_bytes(original)
            stale=fit.copy();stale.loc[0,"fan_energy"]=1
            try: candidate_component(spec,stale,valid,x,xv,directory,signature,1,True)
            except ValueError: pass
            else: raise AssertionError("Stale training labels were accepted")
        base=pd.DataFrame({"id":[102,103,101],"indoor_temperature":[np.nextafter(70.,71.),72.12345678,64.00000003],
                           "cooling_energy":[.25,0,1.5],"heating_energy":[3.,4.,0.],"fan_energy":[0.,1.,2.]})
        source=root/"protected.csv";base.to_csv(source,index=False,float_format="%.17g")
        original_sha=file_digest(source)
        sample=base.set_index("id").loc[[101,102,103]].reset_index()
        fan=np.array([4.25,0,30.])
        result,other=assemble(source,sample,valid.id.to_numpy(),fan,3)
        output=root/"candidate.csv";write_csv_safely(result,other,output,{})
        np.testing.assert_array_equal(pd.read_csv(output,float_precision="round_trip").fan_energy,[0,30,4.25])
        assert file_digest(source)==original_sha
        try: validate_paths(root/"optimized/frozen_v4/test",output,{},root)
        except ValueError: pass
        else: raise AssertionError("Protected directory was accepted")
        try: validate_acceptance(root/"missing_acceptance.json",{}, {},root)
        except ValueError: pass
        else: raise AssertionError("Unconfirmed candidate was accepted")
        ap,selection,recipe,sp=acceptance_fixture(root)
        assert len(validate_acceptance(ap,selection,recipe,root,sp))==5
        for change in [{"wrong_baseline":True},{"delta_override":{"may":.001}},
                       {"delta_override":{"august":.011}}]:
            ap,selection,recipe,sp=acceptance_fixture(root,**change)
            try:validate_acceptance(ap,selection,recipe,root,sp)
            except ValueError:pass
            else:raise AssertionError(f"Invalid gate fixture accepted: {change}")
        ap,selection,recipe,sp=acceptance_fixture(root)
        m=root/read_json(ap)["checks"]["july"]["metrics_path"]
        m.write_text(m.read_text()+"\n")
        try:validate_acceptance(ap,selection,recipe,root,sp)
        except ValueError:pass
        else:raise AssertionError("Changed confirmation metrics were accepted")
    return {"tiny_six_head_fit":True,"strict_replay_exact":True,"predict_only_training_guard":True,
            "missing_head_rejected":True,"corrupt_model_rejected":True,"stale_labels_rejected":True,"arbitrary_id_order":True,
            "round_trip_other_targets_exact":True,"protected_paths_rejected":True,"missing_acceptance_rejected":True,
            "valid_five_fold_gate":True,"wrong_baseline_rejected":True,
            "failed_policy_rejected_even_with_passed_flag":True,"corrupt_confirmation_metrics_rejected":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",type=Path,default=CONTROL/"selection.json")
    parser.add_argument("--acceptance",type=Path,default=CONTROL/"acceptance.json")
    parser.add_argument("--output-dir",type=Path,default=ROOT/"optimized/three_mass_candidate")
    parser.add_argument("--submission",type=Path,default=ROOT/"submission_three_mass_candidate.csv")
    parser.add_argument("--threads",type=int,choices=[1,2,3],default=3)
    parser.add_argument("--predict-only",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        report=self_test();save(CONTROL/"candidate_pipeline_selftest.json",report);print(json.dumps(report,indent=2))
    else:run(args)


if __name__=="__main__":main()
