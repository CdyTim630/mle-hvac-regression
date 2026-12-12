"""One frozen fan boundary decomposition; preparation never fits a model.

Two independent binary heads estimate unconditional P(Y=0) and P(Y=30).
Original interior quantiles and base fan remain frozen. The only consistency
repair is proportional endpoint normalization when their sum exceeds one.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import gc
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
from experiments import v6_distribution_blend as blend
from experiments.hurdle import load_features

OUT = ROOT/"experiments/results/optimization_v6/fan_endpoint_binaries"
OLD = ROOT/"experiments/results/fan_three_mass"
CAPACITY = ROOT/"experiments/results/optimization_v6/fan_classifier_capacity"
OLD_KEY = "fan_energy__fan_three_mass_thermal"
NEW_KEY = "fan_energy__fan_endpoint_binaries"
sha, save, ahash = blend.sha, blend.write_json, blend.array_sha


def read(path): return json.loads(Path(path).read_text())


def project_endpoints(zero, thirty):
    """Return columns zero/interior/thirty, without modifying valid endpoints."""
    p0, p30 = np.asarray(zero, dtype=float), np.asarray(thirty, dtype=float)
    if p0.ndim != 1 or p30.shape != p0.shape:
        raise ValueError("Endpoint probabilities must be matching 1D arrays")
    if not np.isfinite(p0).all() or not np.isfinite(p30).all():
        raise ValueError("Nonfinite endpoint probability")
    if ((p0 < 0) | (p0 > 1) | (p30 < 0) | (p30 > 1)).any():
        raise ValueError("Endpoint probability outside [0,1]")
    p0, p30 = p0.copy(), p30.copy()
    total = p0+p30; over = total > 1
    p0[over] /= total[over]; p30[over] /= total[over]
    middle = np.where(over, 0.0, 1-total)
    return np.column_stack([p0, middle, p30])


def projection_selfcheck():
    cases = np.array([[0,0],[1,0],[0,1],[.2,.3],[.5,.5],[.6,.6],[.8,.6],[.4,.8],[.5,0],[0,.5]])
    original = cases.copy(); p = project_endpoints(cases[:,0],cases[:,1])
    np.testing.assert_array_equal(cases,original)
    good=cases.sum(axis=1)<=1; over=~good
    np.testing.assert_array_equal(p[good,0],cases[good,0])
    np.testing.assert_array_equal(p[good,2],cases[good,1])
    np.testing.assert_allclose(p[over][:,[0,2]],cases[over]/cases[over].sum(axis=1,keepdims=True),rtol=0,atol=1e-15)
    np.testing.assert_array_equal(p[over,1],np.zeros(over.sum()))
    rng=np.random.default_rng(20261011); points=rng.uniform(0,1,(10000,2))
    points=np.vstack([cases,points]); p=project_endpoints(points[:,0],points[:,1])
    assert ((p>=0)&(p<=1)).all(); np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=3e-16)
    np.testing.assert_allclose(project_endpoints(p[:,0],p[:,2]),p,rtol=0,atol=3e-16)
    np.testing.assert_array_equal(project_endpoints(points[:,1],points[:,0])[:,::-1],p)
    order=rng.permutation(len(points))
    np.testing.assert_array_equal(project_endpoints(points[order,0],points[order,1]),p[order])
    q=np.tile(np.asarray(mass.LEVELS)*30,(len(p),1)); median=mass.three_mass_median(p,q)
    lower=np.where(median==0,0,np.where(median==30,p[:,0]+p[:,1],p[:,0]+p[:,1]*median/30))
    upper=np.where(median==0,p[:,0],np.where(median==30,1,lower))
    assert (lower<=.5+1e-14).all() and (upper>=.5-1e-14).all()
    rejected=0
    for zero,thirty in [([np.nan],[0]),([np.inf],[0]),([-.1],[.2]),([.1],[1.1]),([[.1]],[.2]),([.1,.2],[.3])]:
        try: project_endpoints(zero,thirty)
        except ValueError: rejected+=1
    assert rejected==6
    return {"cases":len(points),"valid_endpoint_identity_exact":True,"proportional_overflow_repair":True,
            "simplex_bounds_and_sum":True,"idempotent_within_3e_minus16":True,
            "endpoint_exchange_and_row_permutation_exact":True,"does_not_modify_inputs":True,
            "atom_plus_uniform_median_cdf_check":True,"invalid_inputs_rejected":rejected,
            "tie_rule":"Existing median chooses zero when both endpoint probabilities equal .5; it is a valid median"}


def prepare():
    checks=projection_selfcheck()
    old=read(OLD/"plan.json"); par=copy.deepcopy(old["classifier_parameters"])
    par.update(objective="binary",metric="binary_logloss",num_threads=3); par.pop("num_class",None)
    assert par["num_leaves"]==63 and par["max_bin"]==127 and par["learning_rate"]==.05
    recipe=read(blend.OUT/"candidate_recipe.json")
    assert [m["weight"] for m in recipe["targets"]["fan_energy"]["members"]]==[.25,.75]
    cache_paths=[ROOT/"experiments/cache"/n for n in ["train.pkl","train_features.pkl","extra_features_train.pkl","thermal_features_train.pkl"]]
    cache={str(p.relative_to(ROOT)):sha(p) for p in cache_paths}
    production_contract=ROOT/"optimized/three_mass_candidate/pipeline_contract.json"
    for name,value in cache.items(): assert read(production_contract)["inputs"][name]==value
    paths=blend.input_paths()+cache_paths+[Path(__file__),ROOT/"experiments/v6_distribution_blend.py",
          blend.OUT/"plan.json",blend.OUT/"candidate_recipe.json",blend.OUT/"selection.json",
          CAPACITY/"plan.json",ROOT/"experiments/v6_fan_classifier_capacity.py",production_contract]
    for fold in blend.FOLDS:
        paths += [blend.OUT/fold/"weight_0.75_fan.npy",blend.OUT/fold/"ids.npy"]
    plan={"hypothesis":"Separate unconditional zero and thirty binary objectives may learn fan endpoint boundaries differently from a single multiclass classifier. This is a classifier decomposition, not a probability offset or temperature calibration.",
          "duplicate_review":{"searched":"Existing experiment Python sources and v5/v6 reports; no separate endpoint binary family found before this script was added",
                              "distinct_prior_families":["single multiclass three-mass","multiclass capacity127/bin255","multiclass temperature scaling","median blend weights","conditional quantile extensions"]},
          "variant_count":1,"development":["april","september"],"features":old["features"],"categorical_features":old["categorical_features"],
          "binary_parameters":par,"head_events":{"zero":"Y==0","thirty":"Y==30"},
          "training_population":"Each head sees all observed fan labels in the outer training period, not a conditional subset; missing labels are excluded",
          "maximum_rounds":1500,"patience":100,"early_stopping_metric":"binary_logloss",
          "projection":"If p0+p30<=1, retain both endpoints and pmid=1-p0-p30. Only if sum>1, divide both endpoints by sum and set pmid=0.",
          "median":"Existing three_mass_median at .1/.3/.5/.7/.9; zero/interior/thirty order and tie handling unchanged",
          "frozen":"All five original conditional interior quantile arrays/models, original base fan, 141 features, non-classifier parameters and all other targets",
          "baseline_recipe":str((blend.OUT/"candidate_recipe.json").relative_to(ROOT)),
          "blend":".25 original base median + .75 three-mass median, then cap[0,30] and nearest .25; do not combine pending q5 extension",
          "selection":{"each_development_fan_delta_max":0.0,"mean_competition_weighted_delta_max":-.001},
          "confirmation":{"fixed_binary_rounds":"Each head's September selected count, no confirmation early stopping",
                          "forward_folds":["march","may","july","august"],"forward_mean_fan_delta_max_exclusive":0.0,
                          "minimum_improving_forward_folds":3,"each_forward_fan_delta_max":.01,"winter_retrospective_fan_delta_max":.01,
                          "no_new_hyperparameters_weights_or_counts":True},
          "projection_diagnostics":["sum_gt1_fraction","mean_excess_all_rows","max_excess","fraction_excess_gt_point05"],
          "runtime":{"maximum_processes":1,"threads":3,"launch_requires_root_heavy_slot_release":True},
          "launch_gate":{"path":str((CAPACITY/"selection.json").relative_to(ROOT)),"required_development_passed":False,
                         "capacity_plan_sha256":sha(CAPACITY/"plan.json"),"also_recompute_capacity_rejection_from_saved_metrics":True},
          "actual_cache_sha256":cache,"source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))},
          "versions":{"lightgbm":lgb.__version__,"numpy":np.__version__,"pandas":pd.__version__},
          "scope":"Preparation and development only; no new confirmation scoring or production submission without separate frozen implementation/authorization"}
    path=OUT/"plan.json"
    if path.exists():
        plan["declared_utc"]=read(path)["declared_utc"]
        assert read(path)==plan,"Frozen preparation changed"
    else:
        plan["declared_utc"]=datetime.now(timezone.utc).isoformat(); save(path,plan)
        shutil.copy2(Path(__file__),OUT/"source.py")
    check={"source_sha256":sha(Path(__file__)),"results":checks,"no_training":True}
    if (OUT/"projection_selfcheck.json").exists(): assert read(OUT/"projection_selfcheck.json")==check
    else: save(OUT/"projection_selfcheck.json",check)
    print(json.dumps({"prepared":str(path),"source_sha256":sha(Path(__file__)),"selfcheck":checks},indent=2),flush=True)


def verify(plan):
    for name,expected in plan["source_sha256"].items(): assert sha(ROOT/name)==expected,name


def rejection_gate(plan):
    path=ROOT/plan["launch_gate"]["path"]
    if not path.exists(): raise ValueError("Capacity branch must finish and be rejected before any endpoint fit")
    selection=read(path)
    if selection.get("development_passed") is not False: raise ValueError("Capacity branch was not rejected; endpoint launch forbidden")
    assert selection["plan_sha256"]==plan["launch_gate"]["capacity_plan_sha256"]
    assert set(selection["fan_deltas"])==set(blend.FOLDS)
    metrics={f:read(CAPACITY/f/"metrics.json") for f in blend.FOLDS}
    for fold,m in metrics.items():
        delta=m["candidate"]["overall"]["mae"]-m["baseline"]["overall"]["mae"]
        assert np.isfinite(delta) and delta==m["fan_mae_delta"]==selection["fan_deltas"][fold]
    deltas=list(selection["fan_deltas"].values()); mean=.2*float(np.mean(deltas))
    assert mean==selection["mean_weighted_delta"]
    assert not (max(deltas)<=0 and mean<=-.001),"Claimed rejection contradicts frozen capacity gate"
    result={"capacity_selection_sha256":sha(path),"capacity_metrics_sha256":{f:sha(CAPACITY/f/"metrics.json") for f in blend.FOLDS},
            "capacity_plan_sha256":plan["launch_gate"]["capacity_plan_sha256"],"rejection_verified":True}
    if (OUT/"launch_gate.json").exists(): assert read(OUT/"launch_gate.json")==result
    else: save(OUT/"launch_gate.json",result)
    return result


def fit_binary(head,event,x,y,xv,yv,vo,fit,valid,observed_ids,directory,plan,replay):
    label=(y==event).astype(np.int32); vlabel=(yv==event).astype(np.int32)
    if len(np.unique(label))!=2: raise ValueError(f"Training lacks both classes for {head}; no adaptive fallback")
    contract={"plan_sha256":sha(OUT/"plan.json"),"head":head,"positive_event":event,
              "fit_ids_sha256":ahash(fit.id.to_numpy()),"observed_fit_ids_sha256":ahash(observed_ids),
              "fit_labels_sha256":ahash(y),"binary_labels_sha256":ahash(label),
              "valid_ids_sha256":ahash(valid.id.to_numpy()),"observed_validation_binary_labels_sha256":ahash(vlabel),
              "parameters":plan["binary_parameters"],"features":plan["features"]}
    path=directory/f"{head}.txt"; meta=directory/f"{head}.json"; pred_path=directory/f"{head}_probability.npy"
    if meta.exists():
        record=read(meta); assert record["contract"]==contract and sha(path)==record["model_sha256"]
        model=lgb.Booster(model_file=str(path)); prediction=model.predict(xv,num_threads=3)
        np.testing.assert_array_equal(prediction,np.load(pred_path))
    else:
        if replay: raise ValueError(f"Replay cannot fit missing {head}")
        assert not path.exists() and not pred_path.exists(),"Inspect partial head output before retrying"
        start=time.monotonic(); print(f"Fit {directory.parent.name} {head}: {len(label):,} labels, cap1500/patience100",flush=True)
        ds=lgb.Dataset(x,label=label,categorical_feature=plan["categorical_features"])
        vs=lgb.Dataset(xv.loc[vo],label=vlabel,reference=ds); history={}
        model=lgb.train(plan["binary_parameters"],ds,num_boost_round=1500,valid_sets=[vs],valid_names=["development"],
                        callbacks=[lgb.early_stopping(100),lgb.log_evaluation(250),lgb.record_evaluation(history)])
        prediction=model.predict(xv,num_threads=3); selected=int(model.best_iteration)
        model.save_model(str(path),num_iteration=selected)
        loaded=lgb.Booster(model_file=str(path))
        np.testing.assert_array_equal(prediction,loaded.predict(xv,num_threads=3))
        assert loaded.num_trees()==selected and loaded.feature_name()==plan["features"]
        assert loaded.params["objective"]=="binary" and loaded.num_model_per_iteration()==1
        record={"contract":contract,"selected_rounds":selected,"model_sha256":sha(path),
                "best_logloss":float(model.best_score["development"]["binary_logloss"]),
                "seconds":time.monotonic()-start,"saved_reload_exact":True,
                "observed_positive_rows":int(label.sum()),"observed_negative_rows":int((1-label).sum()),
                "evaluated_rounds":len(history["development"]["binary_logloss"]),"selected_at_cap":selected==1500}
        np.save(pred_path,prediction);save(meta,record);save(directory/f"{head}_history.json",history)
        del loaded,ds,vs
    assert model.feature_name()==plan["features"] and model.num_trees()==record["selected_rounds"]
    assert model.params["objective"]=="binary"
    del model;gc.collect()
    return prediction,record


def run(replay=False):
    plan=read(OUT/"plan.json"); verify(plan); gate=rejection_gate(plan)
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl"); features=load_features("train","thermal")
    assert features.index.equals(raw.index) and list(features.columns)==plan["features"]
    old_plan=read(blend.OUT/"plan.json"); results={}
    for fold,month in blend.FOLDS.items():
        valid,_,base,oldp,q,slices,oldmeta=blend.read_fold(fold,raw,old_plan)
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month); observed=fm&raw.fan_energy.notna()
        fit=raw.loc[fm].reset_index(drop=True);vo=valid.fan_energy.notna().to_numpy()
        assert ahash(fit.id.to_numpy())==oldmeta["fit_id_sha256"]
        y=raw.loc[observed,"fan_energy"].to_numpy();yv=valid.loc[vo,"fan_energy"].to_numpy()
        assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all()
        assert np.isfinite(yv).all() and ((yv>=0)&(yv<=30)).all()
        x=features.loc[observed].reset_index(drop=True);xv=features.loc[vm].reset_index(drop=True)
        directory=OUT/fold;models=directory/"models";models.mkdir(parents=True,exist_ok=True)
        outputs={};heads={}
        for head,event in [("zero",0),("thirty",30)]:
            outputs[head],heads[head]=fit_binary(head,event,x,y,xv,yv,vo,fit,valid,raw.loc[observed,"id"].to_numpy(),models,plan,replay)
        p=project_endpoints(outputs["zero"],outputs["thirty"])
        component=mass.three_mass_median(p,q)
        baseline=blend.processed(.25*base+.75*mass.three_mass_median(oldp,q))
        np.testing.assert_array_equal(baseline,np.load(blend.OUT/fold/"weight_0.75_fan.npy"))
        candidate=blend.processed(.25*base+.75*component)
        target=valid.fan_energy.to_numpy(dtype=float)
        slices.update(truth_zero=target==0,truth_thirty=target==30,truth_interior=(target>0)&(target<30))
        baseline_metrics=blend.score_slices(target,baseline,slices);candidate_metrics=blend.score_slices(target,candidate,slices)
        delta=candidate_metrics["overall"]["mae"]-baseline_metrics["overall"]["mae"]
        excess=np.maximum(outputs["zero"]+outputs["thirty"]-1,0)
        result={"fold":fold,"baseline":baseline_metrics,"candidate":candidate_metrics,"fan_mae_delta":delta,"weighted_delta":.2*delta,
                "heads":heads,"projection":{"sum_gt1_fraction":float((excess>0).mean()),"mean_excess_all_rows":float(excess.mean()),
                    "max_excess":float(excess.max()),"fraction_excess_gt_point05":float((excess>.05).mean())},
                "quantiles_sha256":sha(OLD/fold/"quantiles.npy"),"original_quantile_models_and_base_unchanged":True,
                "actual_cache_sha256":plan["actual_cache_sha256"],"launch_gate":gate}
        for name,value in [("ids",valid.id.to_numpy()),("probability",p),("component",component),("baseline_fan",baseline),("candidate_fan",candidate)]:
            path=directory/f"{name}.npy"
            if path.exists():np.testing.assert_array_equal(np.load(path),value)
            else:np.save(path,value)
        if (directory/"metrics.json").exists():assert read(directory/"metrics.json")==result
        else:save(directory/"metrics.json",result)
        results[fold]=result;print(json.dumps({"fold":fold,"fan_delta":delta,"rounds":{h:r["selected_rounds"] for h,r in heads.items()},"projection":result["projection"]}),flush=True)
        del x,xv;gc.collect()
    deltas=[r["fan_mae_delta"] for r in results.values()];mean=.2*float(np.mean(deltas))
    passed=max(deltas)<=0 and mean<=-.001
    selection={"development_passed":bool(passed),"fan_deltas":dict(zip(results,deltas)),"mean_weighted_delta":mean,
               "plan_sha256":sha(OUT/"plan.json"),"fixed_september_binary_rounds":{h:r["selected_rounds"] for h,r in results["september"]["heads"].items()},
               "next_step":"Freeze head-specific four-forward/winter confirmation contract" if passed else "Reject; no further weights/counts searched"}
    if (OUT/"selection.json").exists():assert read(OUT/"selection.json")==selection
    else:save(OUT/"selection.json",selection)
    verify(plan);print(json.dumps(selection,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare",action="store_true");group.add_argument("--run",action="store_true")
    group.add_argument("--replay",action="store_true");group.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.self_check:print(json.dumps(projection_selfcheck(),indent=2))
    else:run(replay=args.replay)
