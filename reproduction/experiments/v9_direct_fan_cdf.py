"""One fixed direct fan-CDF hypothesis: 14 binary heads,432 rounds each."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v7_fan_four_mass as four
import lightgbm as lgb
import numpy as np
import pandas as pd

OUT=ROOT/"experiments/results/optimization_v9/direct_fan_cdf"
THRESHOLDS=[0.,1.,2.,3.,4.,4.75,5.,5.25,7.5,10.,15.,20.,25.,29.75]
FOLDS={"april":4,"september":9}
ROUNDS=432


def pava(probabilities, weights=None):
    """Rowwise weighted least-squares isotonic projection, equal weights by default."""
    p=np.asarray(probabilities,dtype=float)
    if p.ndim!=2 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError("Invalid probabilities")
    w=np.ones(p.shape[1]) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=(p.shape[1],) or not np.isfinite(w).all() or (w<=0).any():raise ValueError("Invalid weights")
    result=np.empty_like(p)
    for start in range(0,len(p),20000):
        batch=p[start:start+20000];n,k=batch.shape;rows=np.arange(n)
        values=np.zeros_like(batch);mass=np.zeros_like(batch)
        begins=np.zeros((n,k),dtype=np.int32);ends=np.zeros((n,k),dtype=np.int32)
        size=np.zeros(n,dtype=np.int32)
        for j in range(k):
            values[rows,size]=batch[:,j];mass[rows,size]=w[j]
            begins[rows,size]=j;ends[rows,size]=j+1;size+=1
            while True:
                last=size-1;previous=np.maximum(last-1,0)
                bad=(size>1)&(values[rows,previous]>values[rows,last])
                if not bad.any():break
                r=rows[bad];left=previous[bad];right=last[bad]
                newmass=mass[r,left]+mass[r,right]
                values[r,left]=(values[r,left]*mass[r,left]+values[r,right]*mass[r,right])/newmass
                mass[r,left]=newmass;ends[r,left]=ends[r,right];size[bad]-=1
        fixed=np.empty_like(batch)
        for j in range(k):
            active=size>j
            for column in range(k):
                take=active&(begins[:,j]<=column)&(ends[:,j]>column)
                fixed[take,column]=values[take,j]
        result[start:start+n]=fixed
    assert np.isfinite(result).all() and (np.diff(result,axis=1)>=-1e-15).all()
    return np.clip(result,0,1)


def cdf_median(probabilities):
    """Invert piecewise-linear CDF; exact jumps across4.75->5 and29.75->30.

    Labels lie on the quarter grid, so F(4.75) is F(5-), and F(29.75)
    is F(30-). All other adjacent reported CDF points use linear interpolation.
    F(0-) =0,F(30)=1. At a median interval choose the leftmost crossing.
    """
    p=np.asarray(probabilities,dtype=float)
    if p.ndim!=2 or p.shape[1]!=len(THRESHOLDS) or not np.isfinite(p).all():raise ValueError("Invalid CDF shape/values")
    if ((p<0)|(p>1)).any() or (np.diff(p,axis=1)<-1e-15).any():raise ValueError("CDF is not monotone")
    cdf=np.column_stack([p,np.ones(len(p))]);knots=np.array([*THRESHOLDS,30.])
    index=np.argmax(cdf>=.5,axis=1);previous=np.maximum(index-1,0);rows=np.arange(len(p))
    lo=cdf[rows,previous];hi=cdf[rows,index]
    fraction=np.divide(.5-lo,hi-lo,out=np.zeros(len(p)),where=hi>lo).clip(0,1)
    result=knots[previous]+fraction*(knots[index]-knots[previous])
    atom=(index==0)|(knots[index]==5)|(knots[index]==30)
    result=np.where(atom,knots[index],result)
    assert np.isfinite(result).all() and ((result>=0)&(result<=30)).all()
    return result


def brute_isotonic(y,w):
    best=None;best_loss=np.inf
    for bits in itertools.product([False,True],repeat=len(y)-1):
        breaks=[0,*[i+1 for i,bit in enumerate(bits) if bit],len(y)]
        answer=np.empty(len(y));means=[]
        for left,right in zip(breaks[:-1],breaks[1:]):
            mean=float(np.sum(y[left:right]*w[left:right])/np.sum(w[left:right]))
            answer[left:right]=mean;means.append(mean)
        if (np.diff(means)<-1e-15).any():continue
        loss=float(np.sum(w*(answer-y)**2))
        if loss<best_loss:best,best_loss=answer,loss
    return best


def selfcheck():
    rng=np.random.default_rng(20261015)
    for w in [np.ones(6),np.array([.1,2.,1.,3.,.7,4.])]:
        y=rng.uniform(0,1,(100,6));actual=pava(y,w)
        expected=np.array([brute_isotonic(row,w) for row in y])
        np.testing.assert_allclose(actual,expected,atol=5e-16,rtol=0)
    thresholds=np.array(THRESHOLDS)
    uniform=thresholds[None,:]/30
    np.testing.assert_allclose(cdf_median(uniform),[15.],atol=1e-12,rtol=0)
    atoms=np.array([(thresholds>=a).astype(float) for a in [0.,5.,30.]])
    np.testing.assert_array_equal(cdf_median(atoms),[0.,5.,30.])
    tie=np.array([np.where(thresholds<5,.5,1.),np.where(thresholds<5,0.,.5)])
    np.testing.assert_array_equal(cdf_median(tie),[0.,5.])
    cdf=.2*(thresholds[None,:]>=0)+.4*(thresholds[None,:]>=5)+.4*thresholds[None,:]/30
    np.testing.assert_array_equal(cdf_median(cdf),[5.])
    try:cdf_median(np.tile(np.linspace(1,0,14),(2,1)))
    except ValueError:pass
    else:raise AssertionError("Accepted decreasing CDF")
    return {"PAVA_matches_all_partitions_100random_each_uniform_and_nonuniform":True,
        "uniform_median":True,"atoms_0_5_30":True,"median_ties_leftmost":True,
        "interior_atom_jump":True,"decreasing_CDF_rejected":True,"no_real_fit_or_score":True}


def prepare():
    old=four.read(four.OUT/"plan.json");four.verify(old["source_sha256"])
    assert four.read(four.OUT/"development/selection.json")["passed"]
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl")
    preflight={}
    for fold,month in FOLDS.items():
        y=raw.loc[raw.timestamp.dt.month.lt(month),"fan_energy"].dropna().to_numpy()
        assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all() and np.equal(y*4,np.rint(y*4)).all()
        preflight[fold]={"observed_fit_rows":len(y),"non_quarter_grid_rows":0,
            "positive_binary_label_counts":[int((y<=threshold).sum()) for threshold in THRESHOLDS]}
    del raw
    files=[Path(__file__),ROOT/"experiments/v7_fan_four_mass.py",four.OUT/"plan.json",four.OUT/"development/selection.json"]
    files += [p for p in (four.OUT/"development").rglob("*") if p.is_file()]
    inventory=dict(old["source_sha256"])
    for path in files:
        name=str(path.relative_to(ROOT));digest=four.sha(path)
        if name in inventory:assert inventory[name]==digest
        inventory[name]=digest
    parameters=dict(old["parameters"],objective="binary",metric="binary_logloss")
    plan={"hypothesis":"Direct cumulative binary classifiers learn the entire fan distribution, avoiding separate atom-state and conditional-quantile models.",
        "candidate_count":1,"baseline":"Same-fold accepted v7 four-state final fan arrays; not CatBoost or v9CDFpool.",
        "thresholds":THRESHOLDS,"head_label":"1[finite fan label<=threshold], training rows only",
        "parameters":parameters,"rounds_every_head_every_fold":ROUNDS,"total_trees_per_fold":len(THRESHOLDS)*ROUNDS,
        "features":old["features"],"categorical_features":old["categorical_features"],
        "training_cohort":"All and only finite fan fit labels strictly before validation month; assert quarter grid and0..30.",
        "monotonicity":"Weighted least-squares PAVA, each of14 thresholds has weight1; merged block means use total block weight (not unweighted averaging of blocks).",
        "inverse":"F(0-)=0,F(30)=1; first crossing. Linear CDF interpolation except F(4.75)->F(5) jump at5 and F(29.75)->F(30) jump at30, using quarter-grid support. Leftmost median on ties.",
        "fixed_postprocessing":".25 legacy base median+.75 directCDF median; clip0..30; nearest.25",
        "weights":{"base":.25,"direct_CDF":.75},"no_probability_pool_with_v9_or_CatBoost":True,
        "development":FOLDS,"development_gate":{"both_fan_deltas_le":0,"mean_equal_month_weighted_delta_le":-.001},
        "confirmation_policy":"Only after fixed development passes and separately frozen runner: same432 heads; March/May/July/August mean<0,>=3/4 improve,every<=.01,winter<=0; then same winter-model Q1.",
        "early_stopping":False,"eval_set":None,"sample_weights":None,"class_weights":None,
        "failure_policy":"Complete both folds; reject if gates fail, no rescued counts/thresholds/weights or unplanned model combinations.",
        "threads":3,"maximum_own_heavy_processes":1,"launch_condition":"CatBoost development and saved-model replay have completed and released its3thread slot.",
        "no_test_or_submission":True,"fit_only_label_support_preflight":preflight,"source_sha256":inventory,"selfcheck":selfcheck(),
        "versions":{"lightgbm":lgb.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    path=OUT/"plan.json"
    if path.exists():plan["declared_utc"]=four.read(path)["declared_utc"];assert four.read(path)==plan
    else:
        plan["declared_utc"]=datetime.now(timezone.utc).isoformat();four.immutable(path,plan);shutil.copy2(Path(__file__),OUT/"source.py")
    print(json.dumps({"plan_sha256":four.sha(path),"source_sha256":four.sha(Path(__file__)),"no_fit_or_score":True}),flush=True)


def control(fold,fit,valid):
    directory=four.OUT/"development"/fold;meta=four.read(directory/"metrics.json")
    assert meta["fit_ids_sha256"]==four.array_sha(fit.id.to_numpy())
    assert meta["fit_labels_sha256"]==four.array_sha(fit.fan_energy.to_numpy())
    np.testing.assert_array_equal(valid.id.to_numpy(),np.load(directory/"ids.npy"))
    base=np.load(directory/"base.npy");p=np.load(directory/"probability.npy");q=np.load(directory/"quantiles.npy")
    baseline=four.processed(.25*base+.75*four.four_mass_median(p,q))
    np.testing.assert_array_equal(baseline,np.load(directory/"candidate_fan.npy"))
    return base,baseline


def head(index,fit,valid_ids,X,XV,plan,folder,predict_only=False):
    threshold=THRESHOLDS[index];observed=np.isfinite(fit.fan_energy.to_numpy())
    y=fit.loc[observed,"fan_energy"].to_numpy()
    assert ((y>=0)&(y<=30)).all() and np.equal(y*4,np.rint(y*4)).all()
    labels=(y<=threshold).astype(np.int32);assert 0<labels.sum()<len(labels)
    contract={"plan_sha256":four.sha(OUT/"plan.json"),"threshold":threshold,"parameters":plan["parameters"],"rounds":ROUNDS,
        "features":plan["features"],"categorical_features":plan["categorical_features"],
        "fit_ids_sha256":four.array_sha(fit.id.to_numpy()),"fit_fan_labels_sha256":four.array_sha(fit.fan_energy.to_numpy()),
        "head_fit_ids_sha256":four.array_sha(fit.loc[observed,"id"].to_numpy()),"head_binary_labels_sha256":four.array_sha(labels),
        "evaluation_ids_sha256":four.array_sha(valid_ids),"class_counts":np.bincount(labels,minlength=2).tolist(),
        "training_rows":len(y),"no_validation_dataset":True,"lightgbm":lgb.__version__}
    folder.mkdir(parents=True,exist_ok=True)
    name=f"cdf_{index:02d}";path=folder/f"{name}.txt";meta_path=folder/f"{name}.json";predpath=folder/f"{name}_first_prediction.npy"
    if meta_path.exists():
        metadata=four.read(meta_path);assert metadata["contract"]==contract
        assert four.sha(path)==metadata["model_sha256"] and four.sha(predpath)==metadata["prediction_sha256"]
        model=lgb.Booster(model_file=str(path))
    else:
        assert not predict_only and not path.exists() and not predpath.exists(),"No silent fit or partial-output overwrite"
        print(f"Fit directCDF/{folder.parent.name}/t={threshold}: {len(y):,} rows432rounds3threads",flush=True)
        start=time.monotonic();dataset=lgb.Dataset(X.loc[observed],label=labels,categorical_feature=plan["categorical_features"])
        model=lgb.train(plan["parameters"],dataset,num_boost_round=ROUNDS)
        first=model.predict(XV,num_threads=3);model.save_model(str(path),num_iteration=ROUNDS)
        model=lgb.Booster(model_file=str(path));np.testing.assert_array_equal(first,model.predict(XV,num_threads=3))
        four.immutable(predpath,first)
        metadata={"contract":contract,"model_sha256":four.sha(path),"prediction_sha256":four.sha(predpath),
            "save_reload_max_absolute_difference":0.,"seconds":time.monotonic()-start}
        four.immutable(meta_path,metadata);del dataset
    assert model.feature_name()==plan["features"] and model.current_iteration()==ROUNDS and model.num_trees()==ROUNDS
    assert model.params["objective"]=="binary"
    result=model.predict(XV,num_threads=3);np.testing.assert_array_equal(result,np.load(predpath))
    assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()
    del model;gc.collect();return result,metadata


def run(predict_only=False):
    plan=four.read(OUT/"plan.json");four.verify(plan["source_sha256"])
    assert four.sha(Path(__file__))==four.sha(OUT/"source.py")
    if predict_only:
        def forbidden(*args,**kwargs):raise RuntimeError("Predict-only forbids every training call")
        lgb.train=forbidden
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl");features=four.load_features("train","thermal")
    assert raw.index.equals(features.index) and list(features.columns)==plan["features"]
    reports={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        fit=raw.loc[fm].drop(columns=["indoor_temperature","cooling_energy","heating_energy"]).reset_index(drop=True)
        valid=raw.loc[vm].drop(columns=["indoor_temperature","cooling_energy","heating_energy"]).reset_index(drop=True)
        X=features.loc[fm].reset_index(drop=True);XV=features.loc[vm].reset_index(drop=True)
        directory=OUT/"development"/fold
        if predict_only:four.verify(four.read(directory/"integrity.json")["files_sha256"])
        base,baseline=control(fold,fit,valid);probabilities=[];heads={}
        for index,threshold in enumerate(THRESHOLDS):
            probability,metadata=head(index,fit,valid.id.to_numpy(),X,XV,plan,directory/"models",predict_only)
            probabilities.append(probability);heads[str(threshold)]=metadata
        rawp=np.column_stack(probabilities);fixed=pava(rawp);component=cdf_median(fixed)
        candidate=four.processed(.25*base+.75*component)
        masks=four.original.slices(fit,valid);masks.update(truth_five=valid.fan_energy.eq(5).to_numpy(),outdoor_le30=valid.Outdoor_Temperature.le(30).to_numpy())
        y=valid.fan_energy.to_numpy(dtype=float);before,after=[four.score_slices(y,v,masks) for v in [baseline,candidate]]
        delta=after["overall"]["mae"]-before["overall"]["mae"]
        report={"fold":fold,"plan_sha256":four.sha(OUT/"plan.json"),"heads":heads,"baseline":before,"candidate":after,
            "fan_delta":delta,"weighted_delta":.2*delta,"rows_with_raw_crossing":int((np.diff(rawp,axis=1)<0).any(1).sum()),
            "bootstrap":four.bootstrap(valid,baseline,candidate,seed=20261015,repetitions=2000),"baseline_v7_exact":True}
        for name,value in [("ids",valid.id.to_numpy()),("raw_cdf",rawp),("isotonic_cdf",fixed),("component",component),
                            ("base",base),("baseline_fan",baseline),("candidate_fan",candidate)]:
            four.immutable(directory/f"{name}.npy",value)
        four.immutable(directory/"metrics.json",report)
        inventory={str(p.relative_to(ROOT)):four.sha(p) for p in sorted(directory.rglob("*")) if p.is_file() and p.name!="integrity.json"}
        four.immutable(directory/"integrity.json",{"files_sha256":inventory});reports[fold]=report
        print(json.dumps({"fold":fold,"fan_delta":delta,"baseline":before["overall"],"candidate":after["overall"]}),flush=True)
        del fit,valid,X,XV;gc.collect()
    deltas={f:r["fan_delta"] for f,r in reports.items()};gates=four.development_gates(deltas)
    result={"passed":all(gates.values()),"gates":gates,"deltas":deltas,"mean_weighted_delta":float(np.mean(list(deltas.values())))*.2,
        "plan_sha256":four.sha(OUT/"plan.json"),"all_inputs_unchanged":True,"confirmation_scored":False,
        "next_action":"Freeze separate confirmation plan" if all(gates.values()) else "REJECT; no extensions/rescued settings/CSV"}
    four.verify(plan["source_sha256"]);four.immutable(OUT/"development/selection.json",result)
    if predict_only:four.immutable(OUT/"predict_only_audit.json",{"passed":True,"training_calls":0,"all_models_arrays_metrics_exact":True,
        "source_sha256":four.sha(Path(__file__)),"plan_sha256":four.sha(OUT/"plan.json"),"selection_sha256":four.sha(OUT/"development/selection.json")})
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selfcheck",action="store_true");group.add_argument("--prepare-only",action="store_true")
    group.add_argument("--development",action="store_true");group.add_argument("--predict-only",action="store_true")
    args=parser.parse_args()
    if args.selfcheck:print(json.dumps(selfcheck(),indent=2))
    elif args.prepare_only:prepare()
    else:run(args.predict_only)
