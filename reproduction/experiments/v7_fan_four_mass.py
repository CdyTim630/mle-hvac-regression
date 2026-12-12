"""One fixed four-state fan hypothesis: explicit atoms at 0, 5 and 30.

Development only. No early stopping, new weights, production changes or CSVs.
Further confirmation/whole-winter policy is frozen before development scores.
"""
from __future__ import annotations
import argparse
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
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import load_features, mixture_median
from experiments.v6_distribution_blend import sha, array_sha, write_json, processed, score_slices, bootstrap
from experiments import v6_fan75_q5_combo as original

OUT = ROOT / "experiments/results/optimization_v7/fan_four_mass"
LEVELS = [.1, .3, .5, .7, .9]
FOLDS = {"april": 4, "september": 9}
COUNTS = {"april": {"classifier":196,"0.1":449,"0.3":1082,"0.5":918,"0.7":1559,"0.9":515},
          "september": {"classifier":432,"0.1":448,"0.3":1063,"0.5":4140,"0.7":2000,"0.9":1599}}
KEY = "fan_energy__fan_four_mass_fixed5"


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Refusing to replace immutable output: {path}"
    elif path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value)
    else: write_json(path, value)


def verify(mapping):
    for name, expected in mapping.items():
        assert sha(ROOT/name) == expected, f"Changed input: {name}"


def conditional_quantile(q, alpha):
    curve = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q,0,30),axis=1), np.full(len(q),30.)])
    levels = np.array([0,*LEVELS,1])
    alpha = np.clip(alpha,0,1)
    right = np.searchsorted(levels,alpha,side="right").clip(1,len(levels)-1)
    left = right-1
    fraction = (alpha-levels[left])/(levels[right]-levels[left])
    rows = np.arange(len(q))
    return curve[rows,left]*(1-fraction)+curve[rows,right]*fraction


def four_mass_median(probability, quantiles):
    """Class order zero/five/other-interior/thirty; invert the full mixture CDF.

    First invert without the internal atom. If that result is below5 it stands;
    otherwise remove p5 and either choose the5 jump or the remaining quantile.
    At a median interval touching5 choose5 when p5>=.5. With p5=0 retain the
    original three-state tie rule and its exact floating-point implementation.
    """
    p=np.asarray(probability,dtype=float);q=np.asarray(quantiles,dtype=float)
    if p.ndim!=2 or p.shape[1]!=4 or q.shape!=(len(p),5): raise ValueError("Invalid p/q dimensions")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or (p<0).any() or (p>1).any():
        raise ValueError("Invalid p/q values")
    np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=1e-12)
    p0,p5,pmid,p30=p.T
    before=conditional_quantile(q,(.5-p0)/np.maximum(pmid,1e-15))
    after=conditional_quantile(q,(.5-p0-p5)/np.maximum(pmid,1e-15))
    result=np.where(before<5,before,np.maximum(5,after))
    result=np.where(p30>=.5,30,result)
    result=np.where(p0>=.5,0,result)
    result=np.where(p5>=.5,5,result)
    absent=p5==0
    if absent.any(): result[absent]=three_mass_median(p[absent][:,[0,2,3]],q[absent])
    # Convex interpolation can exceed30 by a few ulps; final processing clips.
    # Keep the p5=0 branch bitwise equal to the frozen three-state median.
    assert np.isfinite(result).all() and ((result>=0)&(result<=30+1e-12)).all()
    return result


def classes(y):
    y=np.asarray(y)
    assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all()
    return np.where(y==0,0,np.where(y==5,1,np.where(y==30,3,2))).astype(np.int32)


def development_gates(deltas):
    values=np.array([deltas[f] for f in FOLDS])
    assert np.isfinite(values).all()
    return {"both_nonworse":bool((values<=0).all()),"mean_weighted_le_minus0.001":float(values.mean())*.2<=-.001}


def selfcheck():
    rng=np.random.default_rng(20261011)
    p3=rng.dirichlet([1,1,1],200);q=rng.uniform(-5,35,(200,5))
    p4=np.column_stack([p3[:,0],np.zeros(200),p3[:,1],p3[:,2]])
    np.testing.assert_array_equal(four_mass_median(p4,q),three_mass_median(p3,q))
    p=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[.5,.5,0,0],[0,.5,0,.5],
                [.5,0,0,.5],[.4,.4,0,.2],[.1,.1,.7,.1],[.1,.3,.6,0],[0,0,1,0]])
    linear=np.tile(np.array(LEVELS)*30,(len(p),1))
    np.testing.assert_allclose(four_mass_median(p,linear),[0,5,30,5,5,0,5,90/7,5,15],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(four_mass_median(p,linear[:,::-1]),four_mass_median(p,linear))
    pr=rng.dirichlet(np.ones(4),200);v=four_mass_median(pr,np.tile(np.array(LEVELS)*30,(200,1)))
    left=pr[:,0]*(v>0)+pr[:,1]*(v>5)+pr[:,2]*v/30+pr[:,3]*(v>30)
    right=pr[:,0]*(v>=0)+pr[:,1]*(v>=5)+pr[:,2]*v/30+pr[:,3]*(v>=30)
    assert (left<=.5+1e-12).all() and (right>=.5-1e-12).all()
    heavy=np.column_stack([np.full(20,.1),np.linspace(.5,.8,20),np.linspace(.3,0,20),np.full(20,.1)])
    np.testing.assert_array_equal(four_mass_median(heavy,rng.uniform(-5,35,(20,5))),np.full(20,5.))
    for bad in [np.full((2,4),np.nan),np.array([[-.1,.3,.3,.5],[0,0,1,0]])]:
        try:four_mass_median(bad,np.ones((2,5)))
        except (ValueError,AssertionError):pass
        else:raise AssertionError("Accepted invalid probabilities")
    np.testing.assert_array_equal(classes([0,5,.25,29.75,30]),[0,1,2,2,3])
    assert all(development_gates(dict(april=-.005,september=-.005)).values())
    assert not all(development_gates(dict(april=.000001,september=-.1)).values())
    return {"p5_zero_three_mass_bitwise":True,"p5_atleast_half_selects5":True,"atom_ties":True,
            "crossings_sorted":True,"linear_CDF_median_inequalities":True,"finite_nonnegative":True,
            "invalid_inputs_rejected":True,"class_order":True,"selection_boundary":True}


def paths():
    names=[Path(__file__),ROOT/"experiments/fan_three_mass.py",ROOT/"experiments/hurdle.py",
        ROOT/"experiments/v6_distribution_blend.py",ROOT/"experiments/v6_fan75_q5_combo.py",ROOT/"train_hvac.py",
        original.OUT/"candidate_recipe.json",original.OUT/"development/acceptance.json",
        original.OUT/"confirmation/acceptance.json",ROOT/"optimized/fan75_q5_candidate/production_plan.json",
        ROOT/"experiments/cache/frozen_runner_cache_manifest.json"]
    names += [ROOT/"experiments/cache"/s for s in ["train.pkl","train_features.pkl","extra_features_train.pkl","thermal_features_train.pkl"]]
    for f in FOLDS:
        old=original.OLD/f;ext=original.DEV/f
        names += [old/n for n in ["id.npy","probability.npy","quantiles.npy","metrics.json"]]
        names += list((old/"models").glob("*.txt"))+list((old/"models").glob("*.json"))
        names += [ext/n for n in ["ids.npy","q5_only_quantiles.npy"]]
        names += [ext/"models"/n for n in ["q0.5.txt","q0.5.json","q0.5_prediction.npy"]]
        names += [original.OUT/"development"/f/n for n in ["ids.npy","candidate_fan.npy","metrics.json"]]
        names += [ROOT/"experiments/results/hurdle/base"/f"{f}_{s}.npy" for s in ["id","prediction","fan_energy_probability","fan_energy_quantiles"]]
    return sorted(set(names))


def prepare():
    assert read(original.OUT/"development/acceptance.json")["passed"]
    assert read(original.OUT/"confirmation/acceptance.json")["passed"]
    recipe=read(original.OUT/"candidate_recipe.json");spec=recipe["components"][original.NEW_KEY]
    assert len(spec["features"])==141 and spec["levels"]==LEVELS
    assert spec["parameters"]["num_leaves"]==63 and spec["parameters"]["max_bin"]==127
    assert spec["rounds"]==COUNTS["september"]
    for fold in FOLDS:
        heads=read(original.OLD/fold/"metrics.json")["heads"]
        counts={h:m["selected_rounds"] for h,m in heads.items()}
        q5=read(original.DEV/fold/"models/q0.5.json")
        counts["0.5"]=q5["selected_rounds"]
        assert counts==COUNTS[fold]
    production=read(ROOT/"optimized/fan75_q5_candidate/production_plan.json")
    for n in ["train.pkl","train_features.pkl","extra_features_train.pkl","thermal_features_train.pkl"]:
        path=f"experiments/cache/{n}"
        assert sha(ROOT/path)==production["source_sha256"][path],f"Cache differs from audited production: {n}"
    par=dict(spec["parameters"],num_threads=3)
    plan={"hypothesis":"Model the interior fan=5 atom explicitly, distinct from larger classifiers or denser quantiles.",
        "candidate_count":1,"baseline":"Accepted fan75+q5, same-fold saved arrays; no capacity classifier",
        "baseline_recipe_sha256":sha(original.OUT/"candidate_recipe.json"),"features":spec["features"],
        "categorical_features":spec["categorical_features"],"parameters":par,"class_labels":{"zero":0,"five":1,"other_interior":2,"thirty":3},
        "conditional_labels":"Observed0<Y<30 excludingY=5; no label-derived inputs","levels":LEVELS,
        "rounds":COUNTS,"early_stopping":False,"maximum_heavy_processes":1,"threads":3,
        "weights":{"base":.25,"four_mass":.75},"postprocessing":"clip0..30 then nearest.25",
        "median":"Q((.5-p0)/pmid) if <5, else max(5,Q((.5-p0-p5)/pmid)); endpoint overrides; p5>=.5 tie chooses5; p5=0 exact old implementation",
        "development":FOLDS,"development_gate":{"both_fan_deltas_le":0,"mean_equal_month_weighted_delta_le":-.001},
        "confirmation":{"order":["winter","march","may","july","august"],"rounds":COUNTS["september"],
            "mean_forward_fan_delta_lt":0,"minimum_forward_improving":3,"each_forward_delta_le":.01,"winter_delta_le":0,
            "inputs":"Freeze complete matching controls and runner before new confirmation scores","no_early_stopping":True},
        "whole_cold_season":{"requires":"All five confirmation gates pass","fit":"April1 through September30",
            "evaluate":"January1 through March31","reuse":"Same winter-trained candidate and matching baseline models; inference only, no refit",
            "aggregate_fan_delta_lt":0,"each_month_delta_le":.01,"limitation":"Retrospective stress, not independent holdout; shared base uses historical April counts"},
        "failure_policy":"Reject if development or later gates fail; no weight/count/atom search to rescue",
        "future_scope":"This source runs development only; confirmation runner may be separately frozen only after development passes",
        "no_test_inference_or_submission":True,"selfcheck":selfcheck(),
        "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in paths()},
        "cache_signature":read(ROOT/"experiments/cache/frozen_runner_cache_manifest.json"),
        "versions":{"lightgbm":lgb.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    file=OUT/"plan.json"
    if file.exists():plan["declared_utc"]=read(file)["declared_utc"];assert read(file)==plan
    else:
        plan["declared_utc"]=datetime.now(timezone.utc).isoformat();write_json(file,plan)
        shutil.copy2(Path(__file__),OUT/"source.py")
    print(json.dumps({"plan_sha256":sha(file),"source_sha256":sha(Path(__file__)),"no_scores_computed":True}),flush=True)


def control(fold,fit,valid,plan):
    old=original.OLD/fold;ext=original.DEV/fold;ids=valid.id.to_numpy()
    for path in [old/"id.npy",ext/"ids.npy",original.OUT/"development"/fold/"ids.npy",
                 ROOT/"experiments/results/hurdle/base"/f"{fold}_id.npy"]:
        np.testing.assert_array_equal(np.load(path),ids)
    meta=read(old/"metrics.json")
    assert meta["fit_id_sha256"]==array_sha(fit.id.to_numpy()) and meta["fit_labels_sha256"]==array_sha(fit.fan_energy.to_numpy())
    assert meta["evaluation_id_sha256"]==array_sha(ids) and meta["cache_signature"]==plan["cache_signature"]
    for head,m in meta["heads"].items():
        path=old/"models"/("classifier.txt" if head=="classifier" else f"q{head}.txt")
        assert sha(path)==m["model_sha256"] and m["contract"]["features"]==plan["features"]
        model=lgb.Booster(model_file=str(path));n=m["selected_rounds"]
        assert model.feature_name()==plan["features"] and model.current_iteration()==n
        assert model.num_trees()==n*(3 if head=="classifier" else 1)
        assert model.params["objective"]==("multiclass" if head=="classifier" else "quantile")
        if head!="classifier":assert float(model.params["alpha"])==float(head)
        del model
    m=read(ext/"models/q0.5.json");take=fit.fan_energy.gt(0)&fit.fan_energy.lt(30)
    assert m["selected_rounds"]==COUNTS[fold]["0.5"] and sha(ext/"models/q0.5.txt")==m["model_sha256"]
    assert m["contract"]["fit_ids_sha256"]==array_sha(fit.id.to_numpy())
    assert m["contract"]["interior_fit_ids_sha256"]==array_sha(fit.loc[take,"id"].to_numpy())
    assert m["contract"]["interior_fit_labels_sha256"]==array_sha(fit.loc[take,"fan_energy"].to_numpy())
    assert m["contract"]["evaluation_ids_sha256"]==array_sha(ids) and m["contract"]["features"]==plan["features"]
    p=np.load(old/"probability.npy");q=np.load(ext/"q5_only_quantiles.npy")
    np.testing.assert_array_equal(q[:,2],np.load(ext/"models/q0.5_prediction.npy"))
    np.testing.assert_array_equal(q[:,[0,1,3,4]],np.load(old/"quantiles.npy")[:,[0,1,3,4]])
    bdir=ROOT/"experiments/results/hurdle/base"
    base=np.load(bdir/f"{fold}_prediction.npy")[:,3]
    rebuilt=mixture_median(np.load(bdir/f"{fold}_fan_energy_probability.npy"),np.load(bdir/f"{fold}_fan_energy_quantiles.npy"),[.1,.3,.5])
    np.testing.assert_allclose(base,rebuilt,rtol=1e-10,atol=1e-10)
    result=processed(.25*base+.75*three_mass_median(p,q))
    np.testing.assert_array_equal(result,np.load(original.OUT/"development"/fold/"candidate_fan.npy"))
    return base,result


def fit_head(head,fit,valid_ids,X,XV,mask,labels,rounds,folder,plan,predict_only=False):
    par=dict(plan["parameters"])
    if head=="classifier":par.update(objective="multiclass",metric="multi_logloss",num_class=4)
    else:par.update(objective="quantile",metric="quantile",alpha=float(head))
    contract={"plan_sha256":sha(OUT/"plan.json"),"parameters":par,"rounds":rounds,"features":plan["features"],
        "categorical_features":plan["categorical_features"],"fit_ids_sha256":array_sha(fit.id.to_numpy()),
        "fit_labels_sha256":array_sha(fit.fan_energy.to_numpy()),"head_fit_ids_sha256":array_sha(fit.loc[mask,"id"].to_numpy()),
        "head_fit_labels_sha256":array_sha(np.asarray(labels)),"evaluation_ids_sha256":array_sha(valid_ids),
        "head_training_rows":int(mask.sum()),"no_validation_dataset":True,"lightgbm":lgb.__version__}
    folder.mkdir(parents=True,exist_ok=True);name="classifier" if head=="classifier" else f"q{head}"
    path=folder/f"{name}.txt";meta_path=folder/f"{name}.json";predpath=folder/f"{name}_first_prediction.npy"
    if meta_path.exists():
        meta=read(meta_path);assert meta["contract"]==contract
        assert sha(path)==meta["model_sha256"] and sha(predpath)==meta["prediction_sha256"]
        model=lgb.Booster(model_file=str(path))
    else:
        assert not predict_only,"Missing head in predict-only mode"
        assert not path.exists() and not predpath.exists(),"Incomplete head bundle: preserve and inspect before retry"
        print(f"Fit {folder.parent.name}/{head}: {int(mask.sum()):,} rows, fixed{rounds}",flush=True)
        start=time.monotonic();ds=lgb.Dataset(X.loc[mask],label=labels,categorical_feature=plan["categorical_features"])
        model=lgb.train(par,ds,num_boost_round=rounds)
        first=model.predict(XV,num_threads=3)
        model.save_model(str(path),num_iteration=rounds)
        model=lgb.Booster(model_file=str(path));reloaded=model.predict(XV,num_threads=3)
        np.testing.assert_array_equal(first,reloaded)
        immutable(predpath,first)
        meta={"contract":contract,"model_sha256":sha(path),"prediction_sha256":sha(predpath),
              "save_reload_max_absolute_difference":0.,"seconds":time.monotonic()-start}
        immutable(meta_path,meta);del ds
    assert model.feature_name()==plan["features"] and model.current_iteration()==rounds
    assert model.num_trees()==rounds*(4 if head=="classifier" else 1)
    assert model.params["objective"]==par["objective"]
    if head!="classifier":assert float(model.params["alpha"])==float(head)
    result=model.predict(XV,num_threads=3)
    np.testing.assert_array_equal(result,np.load(predpath));assert np.isfinite(result).all()
    del model;gc.collect()
    return result,meta


def run(predict_only=False):
    plan=read(OUT/"plan.json");verify(plan["source_sha256"])
    assert sha(Path(__file__))==sha(OUT/"source.py")
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl");features=load_features("train","thermal")
    assert len(raw)==len(features) and list(features.columns)==plan["features"]
    reports={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        fit=raw.loc[fm].reset_index(drop=True);valid=raw.loc[vm].reset_index(drop=True)
        X=features.loc[fm].reset_index(drop=True);XV=features.loc[vm].reset_index(drop=True)
        base,baseline=control(fold,fit,valid,plan)
        observed=fit.fan_energy.notna().to_numpy();interior=observed&(fit.fan_energy>0)&(fit.fan_energy<30)&fit.fan_energy.ne(5)
        directory=OUT/"development"/fold
        p,cm=fit_head("classifier",fit,valid.id.to_numpy(),X,XV,observed,classes(fit.loc[observed,"fan_energy"]),COUNTS[fold]["classifier"],directory/"models",plan,predict_only)
        q=[];heads={"classifier":cm}
        for alpha in LEVELS:
            values,meta=fit_head(str(alpha),fit,valid.id.to_numpy(),X,XV,interior,fit.loc[interior,"fan_energy"].to_numpy(),COUNTS[fold][str(alpha)],directory/"models",plan,predict_only)
            q.append(values);heads[str(alpha)]=meta
        q=np.column_stack(q);component=four_mass_median(p,q);candidate=processed(.25*base+.75*component)
        masks=original.slices(fit,valid);masks.update(truth_five=valid.fan_energy.eq(5).to_numpy(),truth_other_interior=((valid.fan_energy>0)&(valid.fan_energy<30)&valid.fan_energy.ne(5)).to_numpy())
        y=valid.fan_energy.to_numpy(dtype=float)
        before,after=[score_slices(y,z,masks) for z in [baseline,candidate]]
        delta=after["overall"]["mae"]-before["overall"]["mae"]
        report={"fold":fold,"plan_sha256":sha(OUT/"plan.json"),"fit_ids_sha256":array_sha(fit.id.to_numpy()),
            "fit_labels_sha256":array_sha(fit.fan_energy.to_numpy()),"evaluation_ids_sha256":array_sha(valid.id.to_numpy()),
            "fit_rows":len(fit),"evaluation_rows":len(valid),"fit_class_counts":np.bincount(classes(fit.loc[observed,"fan_energy"]),minlength=4).tolist(),
            "heads":heads,"baseline":before,"candidate":after,"fan_delta":delta,"weighted_delta":.2*delta,
            "bootstrap":bootstrap(valid,baseline,candidate,seed=20261011,repetitions=2000),
            "baseline_reconstruction_exact":True,"fixed_counts_no_early_stopping":True}
        for name,array in [("ids",valid.id.to_numpy()),("probability",p),("quantiles",q),("component",component),("base",base),("baseline_fan",baseline),("candidate_fan",candidate)]:
            immutable(directory/f"{name}.npy",array)
        immutable(directory/"metrics.json",report);reports[fold]=report
        print(json.dumps({"fold":fold,"baseline":before["overall"],"candidate":after["overall"],"fan_delta":delta}),flush=True)
        del fit,valid,X,XV;gc.collect()
    deltas={f:r["fan_delta"] for f,r in reports.items()};gates=development_gates(deltas)
    result={"passed":all(gates.values()),"gates":gates,"deltas":deltas,"mean_weighted_delta":float(np.mean(list(deltas.values())))*.2,
        "plan_sha256":sha(OUT/"plan.json"),"all_inputs_unchanged":True,"confirmation_scored":False,
        "next_action":"Freeze confirmation runner and complete inputs; same September counts" if all(gates.values()) else "REJECT; no confirmation, altered atoms/counts/weights or CSV"}
    verify(plan["source_sha256"]);immutable(OUT/"development/selection.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selfcheck",action="store_true");group.add_argument("--prepare-only",action="store_true")
    group.add_argument("--development",action="store_true");group.add_argument("--predict-only",action="store_true")
    args=parser.parse_args()
    if args.selfcheck:print(json.dumps(selfcheck(),indent=2))
    elif args.prepare_only:prepare()
    else:run(predict_only=args.predict_only)
