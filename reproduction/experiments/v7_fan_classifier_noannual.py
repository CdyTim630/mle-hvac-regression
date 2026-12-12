"""Fixed-count fan-state classifier annual-coordinate ablation: development.

Only remove year_sin/year_cos from the original63-leaf classifier. April196
and September432 rounds are copied from original metadata, with no validation
early stopping. Keep the accepted q5+fan75 control and all its quantiles/base.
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
import tempfile
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v6_fan75_q5_combo as sources
from experiments.v6_distribution_blend import sha, array_sha, processed, score_slices, bootstrap, write_json
from experiments.hurdle import load_features, mixture_median
from experiments.fan_three_mass import three_mass_median

OUT = ROOT / "experiments/results/optimization_v7/fan_classifier_noannual"
FOLDS = {"april":4,"september":9}
ROUNDS = {"april":196,"september":432}
REMOVED = ["year_sin","year_cos"]
NEW_KEY = "fan_energy__three_mass_noannual_classifier"


def read(path): return json.loads(Path(path).read_text())


def verify(mapping):
    for name,digest in mapping.items(): assert sha(ROOT/name)==digest, f"Frozen input changed: {name}"


def immutable(path,value):
    if path.exists():
        if path.suffix==".npy": np.testing.assert_array_equal(np.load(path),value)
        else: assert read(path)==value, f"Existing artifact differs: {path}"
    elif path.suffix==".npy":
        path.parent.mkdir(parents=True,exist_ok=True);np.save(path,value)
    else: write_json(path,value)


def states(y):
    assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all()
    return np.where(y==0,0,np.where(y==30,2,1)).astype(np.int32)


def gates(deltas):
    values=np.array([deltas[f] for f in FOLDS],dtype=float)
    assert np.isfinite(values).all()
    return {"each_month_nonworse":bool((values<=0).all()),"mean_weighted_delta_le_minus0.001":bool((.2*values).mean()<=-.001)}


def prepare():
    recipe_path=sources.OUT/"candidate_recipe.json"
    recipe=read(recipe_path);spec=recipe["components"][sources.NEW_KEY]
    assert spec["rounds"]["classifier"]==432 and spec["rounds"]["0.5"]==4140
    assert recipe["targets"]["fan_energy"]["members"]==[
        {"component":"fan_energy__hurdle_base","weight":.25},{"component":sources.NEW_KEY,"weight":.75}]
    metadata={fold:read(sources.OLD/fold/"models/classifier.json") for fold in FOLDS}
    par=metadata["september"]["contract"]["parameters"]
    assert par["num_leaves"]==63 and par["max_bin"]==127 and par["num_threads"]==3
    for fold,m in metadata.items():
        assert m["selected_rounds"]==ROUNDS[fold] and m["contract"]["parameters"]==par
        assert m["contract"]["features"]==spec["features"]
        model=sources.OLD/fold/"models/classifier.txt"
        assert sha(model)==m["model_sha256"]
        assert sum(line.startswith("Tree=") for line in model.open())==3*ROUNDS[fold]
    mapping=dict(read(sources.OUT/"plan.json")["source_sha256"])
    files=[Path(__file__),ROOT/"experiments/v6_fan75_q5_combo.py",ROOT/"experiments/v6_distribution_blend.py",
        ROOT/"experiments/hurdle.py",ROOT/"experiments/fan_three_mass.py",ROOT/"train_hvac.py",
        ROOT/"experiments/feature_search.py",recipe_path,sources.OUT/"confirmation/acceptance.json",
        sources.OUT/"confirmation_input_inventory.json"]
    files += [ROOT/"experiments/cache"/name for name in ["train.pkl","train_features.pkl","extra_features_train.pkl",
        "thermal_features_train.pkl","frozen_runner_cache_manifest.json"]]
    for fold in FOLDS:
        files += [sources.OLD/fold/"models"/name for name in ["classifier.json","classifier.txt"]]
        files += [sources.OUT/"development"/fold/name for name in ["ids.npy","candidate_fan.npy","metrics.json"]]
        files += [sources.DEV/fold/"models"/name for name in ["q0.5.txt","q0.5.json","q0.5_prediction.npy"]]
    for p in files:
        key,value=str(p.relative_to(ROOT)),sha(p)
        if key in mapping: assert mapping[key]==value
        mapping[key]=value
    verify(mapping)
    plan={"hypothesis":"Remove only annual sine/cosine from the original classifier to test calendar/cohort shortcuts; capacity and all other heads remain fixed.",
        "variant_count":1,"baseline_recipe_sha256":sha(recipe_path),"baseline_spec":spec,
        "classifier_parameters":par,"all_features":spec["features"],
        "classifier_features":[n for n in spec["features"] if n not in REMOVED],"removed_features":REMOVED,
        "categorical_features":spec["categorical_features"],"fixed_development_rounds":ROUNDS,
        "development_folds":FOLDS,"early_stopping":False,"no_hyperparameter_or_round_search":True,
        "training":"Observed finite fan labels only, three states 0/interior/30; no validation labels in fit or count choice.",
        "comparison":"Accepted q5-only+fan75: exact old p/q/base source arrays and IDs. April retains its selected q5=918, September q5=4140.",
        "weights":{"base":.25,"three_mass":.75},"postprocess":"Same 0/30 masses, sorted five-quantile median, blend, clip0..30, nearest.25.",
        "development_gate":{"each_fan_delta_le":0.,"equal_month_mean_weighted_delta_le":-.001},
        "if_passes_confirmation":{"fixed_classifier_rounds":432,"forward_folds":["march","may","july","august"],
            "retrospective":"Train April-September, evaluate February with matched saved legacy winter base.",
            "gates":{"mean_forward_fan_delta_lt":0.,"minimum_improving_forward_folds":3,"each_forward_fan_delta_le":.01,"winter_fan_delta_le":0.}},
        "if_five_folds_pass_Q1_extension":{"fit":"Reuse SAME April-September winter models, no additional fitting.",
            "evaluation":"January-March whole quarter; before this gate no January/March retrospective scores are computed.",
            "gates":{"whole_quarter_fan_delta_lt":0.,"each_month_fan_delta_le":.01},
            "scope":"Reused retrospective diagnostic, not an independent holdout; matched legacy winter base for both candidates."},
        "stopping_rule":"Any gate failure stops branch. No new weights, head selection, thresholds, grids or extra fits to rescue failure.",
        "other_three_targets":"Exactly unchanged; weighted score difference is0.2*fan MAE difference.",
        "threads":3,"training_processes":1,"no_submission":True,"no_test_labels":True,
        "public":"No row attribution or tuning from aggregate Public score. Best q5+fan75 is fixed comparator.",
        "lightgbm":lgb.__version__,"numpy":np.__version__,"pandas":pd.__version__,"source_sha256":mapping}
    path=OUT/"plan.json"
    if path.exists():
        plan["declared_utc"]=read(path)["declared_utc"];assert read(path)==plan
        assert sha(OUT/"source.py")==sha(Path(__file__))
    else:
        plan["declared_utc"]=datetime.now(timezone.utc).isoformat()
        write_json(path,plan);shutil.copy2(Path(__file__),OUT/"source.py")
    print(json.dumps({"plan_sha256":sha(path),"source_sha256":sha(Path(__file__)),"training_or_scoring":False}),flush=True)


def controls(fold,fit,valid,plan):
    prefix=ROOT/"experiments/results/hurdle/base"
    for p in [sources.OLD/fold/"id.npy",sources.DEV/fold/"ids.npy",sources.OUT/"development"/fold/"ids.npy",prefix/f"{fold}_id.npy"]:
        np.testing.assert_array_equal(np.load(p),valid.id.to_numpy())
    base=np.load(prefix/f"{fold}_prediction.npy")[:,3]
    rebuilt=mixture_median(np.load(prefix/f"{fold}_fan_energy_probability.npy"),np.load(prefix/f"{fold}_fan_energy_quantiles.npy"),[.1,.3,.5])
    np.testing.assert_allclose(base,rebuilt,rtol=1e-10,atol=1e-10)
    oldp=np.load(sources.OLD/fold/"probability.npy");oldq=np.load(sources.OLD/fold/"quantiles.npy")
    q=np.load(sources.DEV/fold/"q5_only_quantiles.npy")
    np.testing.assert_array_equal(q[:,[0,1,3,4]],oldq[:,[0,1,3,4]])
    info=read(sources.DEV/fold/"models/q0.5.json")
    assert sha(sources.DEV/fold/"models/q0.5.txt")==info["model_sha256"]
    c=info["contract"];take=fit.fan_energy.gt(0)&fit.fan_energy.lt(30)
    assert c["fit_ids_sha256"]==array_sha(fit.id.to_numpy())
    assert c["interior_fit_ids_sha256"]==array_sha(fit.loc[take,"id"].to_numpy())
    assert c["interior_fit_labels_sha256"]==array_sha(fit.loc[take,"fan_energy"].to_numpy())
    assert c["evaluation_ids_sha256"]==array_sha(valid.id.to_numpy()) and c["features"]==plan["all_features"]
    assert info["selected_rounds"]==(918 if fold=="april" else 4140)
    np.testing.assert_array_equal(q[:,2],np.load(sources.DEV/fold/"models/q0.5_prediction.npy"))
    control=processed(.25*base+.75*three_mass_median(oldp,q))
    np.testing.assert_array_equal(control,np.load(sources.OUT/"development"/fold/"candidate_fan.npy"))
    return base,oldp,q,control


def fit_classifier(fold,fit,valid,xx,xv,plan,replay):
    folder=OUT/fold;folder.mkdir(parents=True,exist_ok=True)
    modelpath,meta=folder/"classifier.txt",folder/"classifier.json"
    observed=fit.fan_energy.notna().to_numpy();y=fit.loc[observed,"fan_energy"].to_numpy();labels=states(y)
    contract={"plan_sha256":sha(OUT/"plan.json"),"parameters":plan["classifier_parameters"],"rounds":ROUNDS[fold],
        "features":plan["classifier_features"],"categorical_features":plan["categorical_features"],
        "fit_ids_sha256":array_sha(fit.id.to_numpy()),"fit_labels_sha256":array_sha(fit.fan_energy.to_numpy()),
        "observed_fit_ids_sha256":array_sha(fit.loc[observed,"id"].to_numpy()),"class_labels_sha256":array_sha(labels),
        "evaluation_ids_sha256":array_sha(valid.id.to_numpy()),"validation_labels_used_for_training":False,
        "early_stopping":False,"lightgbm":lgb.__version__}
    if meta.exists():
        info=read(meta);assert info["contract"]==contract and sha(modelpath)==info["model_sha256"]
        assert sha(folder/"probability.npy")==info["probability_sha256"]
        model=lgb.Booster(model_file=str(modelpath));p=np.load(folder/"probability.npy")
        if replay: np.testing.assert_array_equal(p,model.predict(xv,num_threads=3))
    else:
        if replay: raise FileNotFoundError("Replay cannot train missing classifier")
        assert not modelpath.exists(), "Inspect incomplete existing model before resuming"
        begin=time.monotonic()
        print(f"Fit ONLY {fold} noannual classifier: {len(y):,} observed labels, fixed{ROUNDS[fold]},3threads,noearlystop",flush=True)
        data=lgb.Dataset(xx.loc[observed],label=labels,categorical_feature=plan["categorical_features"])
        original=lgb.train(plan["classifier_parameters"],data,num_boost_round=ROUNDS[fold])
        first=original.predict(xv,num_threads=3)
        original.save_model(str(modelpath))
        model=lgb.Booster(model_file=str(modelpath));p=model.predict(xv,num_threads=3)
        np.testing.assert_array_equal(first,p)
        immutable(folder/"probability.npy",p)
        info={"contract":contract,"iterations":model.current_iteration(),"trees":model.num_trees(),
            "model_sha256":sha(modelpath),"probability_sha256":sha(folder/"probability.npy"),
            "save_load_prediction_exact":True,"trained_heads":["classifier"],"quantile_training_calls":0,
            "seconds":time.monotonic()-begin}
        immutable(meta,info);del original,data,first
    assert model.feature_name()==plan["classifier_features"] and model.current_iteration()==ROUNDS[fold]
    assert model.num_trees()==3*ROUNDS[fold] and model.params["objective"]=="multiclass"
    assert p.shape==(len(valid),3) and np.isfinite(p).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=1e-14)
    del model;gc.collect()
    return p,info


def run(replay=False):
    plan=read(OUT/"plan.json");verify(plan["source_sha256"])
    assert sha(OUT/"source.py")==sha(Path(__file__))
    assert plan["lightgbm"]==lgb.__version__ and plan["numpy"]==np.__version__ and plan["pandas"]==pd.__version__
    if replay:
        assert (OUT/"selection.json").is_file()
        for fold in FOLDS: assert (OUT/fold/"classifier.json").is_file()
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl");x=load_features("train","thermal")
    assert list(x.columns)==plan["all_features"] and len(x)==len(raw) and x.index.equals(raw.index)
    x=x.loc[:,plan["classifier_features"]]
    reports={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        fit,valid=[raw.loc[m].reset_index(drop=True) for m in [fm,vm]]
        assert fit.timestamp.max()<valid.timestamp.min() and not fit.id.isin(valid.id).any()
        xx,xv=[x.loc[m].reset_index(drop=True) for m in [fm,vm]]
        base,oldp,q,before=controls(fold,fit,valid,plan)
        p,info=fit_classifier(fold,fit,valid,xx,xv,plan,replay)
        component=three_mass_median(p,q);after=processed(.25*base+.75*component)
        masks=sources.slices(fit,valid);truth=valid.fan_energy.to_numpy(dtype=float)
        a,b=score_slices(truth,before,masks),score_slices(truth,after,masks)
        delta=b["overall"]["mae"]-a["overall"]["mae"]
        report={"fold":fold,"baseline":a,"candidate":b,"fan_delta":delta,"weighted_delta":.2*delta,
            "bootstrap":bootstrap(valid,before,after,seed=20261011,repetitions=2000),
            "plan_sha256":sha(OUT/"plan.json"),"fixed_rounds":ROUNDS[fold],"classifier_sha256":info["model_sha256"],
            "quantile_sha256":array_sha(q),"base_sha256":array_sha(base),"old_probability_sha256":array_sha(oldp),
            "old_fan75_q5_reconstructed_exact":True,"only_annual_classifier_features_removed":True,
            "new_heads_trained":["classifier"],"validation_labels_in_training":False,
            "other_three_targets_unchanged":True}
        folder=OUT/fold
        for name,value in {"ids":valid.id.to_numpy(),"quantiles":q,"base":base,"component":component,
                           "baseline_fan":before,"candidate_fan":after}.items(): immutable(folder/f"{name}.npy",value)
        immutable(folder/"metrics.json",report);reports[fold]=report
        print(json.dumps({"fold":fold,"fan_delta":delta,"weighted_delta":.2*delta,"fixed_rounds":ROUNDS[fold]}),flush=True)
        del xx,xv;gc.collect()
    deltas={f:r["fan_delta"] for f,r in reports.items()};gate=gates(deltas);passed=all(gate.values())
    result={"passed":passed,"gates":gate,"deltas":deltas,"mean_weighted_delta":float(np.mean([.2*d for d in deltas.values()])),
        "plan_sha256":sha(OUT/"plan.json"),"metrics_sha256":{f:sha(OUT/f/"metrics.json") for f in FOLDS},
        "no_round_or_hyperparameter_search":True,"all_protected_inputs_unchanged":True,
        "next_action":"Freeze432 classifier, existing five-fold confirmation, then gated same-model Q1 extension." if passed else "STOP; reject and do not run confirmation or Q1."}
    if passed:
        recipe=copy.deepcopy(read(sources.OUT/"candidate_recipe.json"));spec=recipe["components"].pop(sources.NEW_KEY)
        spec.update(kind="fan_three_mass_classifier_feature_subset",source="optimization_v7/fan_classifier_noannual",
            classifier_features=plan["classifier_features"],classifier_parameters=plan["classifier_parameters"])
        recipe["components"][NEW_KEY]=spec
        for m in recipe["targets"]["fan_energy"]["members"]:
            if m["component"]==sources.NEW_KEY:m["component"]=NEW_KEY
        recipe["description"]="Development-passed fixed-count noannual classifier; requires same-five-fold and Q1 retrospective gates before production."
        immutable(OUT/"candidate_recipe.json",recipe);result["candidate_recipe_sha256"]=sha(OUT/"candidate_recipe.json")
    else: assert not (OUT/"candidate_recipe.json").exists()
    verify(plan["source_sha256"]);immutable(OUT/"selection.json",result)
    if replay:write_json(OUT/"replay_audit.json",{"training_calls":0,"classifier_predictions_exact":True,
        "all_arrays_metrics_selection_exact":True,"selection_sha256":sha(OUT/"selection.json")})
    print(json.dumps(result,indent=2),flush=True)


def selfcheck():
    np.testing.assert_array_equal(states(np.array([0.,.25,29.75,30.])),[0,1,1,2])
    assert all(gates({"april":0.,"september":-.01}).values())
    assert not all(gates({"april":.001,"september":-.1}).values())
    assert not all(gates({"april":-.001,"september":-.001}).values())
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"v.npy";immutable(p,np.array([1,2]))
        try:immutable(p,np.array([2,1]))
        except AssertionError:pass
        else:raise AssertionError("Changed row order accepted")
    print("PASS: class labels, fixed gate boundaries, exact artifact row guards; no fitting, inference or real scoring.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only",action="store_true");group.add_argument("--selfcheck",action="store_true")
    group.add_argument("--run",action="store_true");group.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.prepare_only:prepare()
    elif args.selfcheck:selfcheck()
    else:run(replay=args.replay)
