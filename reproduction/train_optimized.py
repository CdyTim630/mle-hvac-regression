"""Fit a frozen HVAC ensemble recipe, confirm forward folds, and reload models.

No early stopping or weight search occurs here: all choices are explicit in the
recipe. Validation labels are read only after predictions have been produced.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import gc
import platform
import shutil
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import train_hvac as core
from experiments.hurdle import ensure_cache, load_features, mixture_median, params as hurdle_params
from experiments.global_search import thermal_anchor

ROOT=Path(__file__).resolve().parent
FOLDS={"march":("2017-03-01","2017-04-01"),
       "april":("2017-04-01","2017-05-01"),
       "august":("2017-08-01","2017-09-01"),
       "september":("2017-09-01","2017-10-01"),
       "test":("2017-10-01","2018-01-01")}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def checked_cache():
    """Invalidate generated features if either raw data or feature code changes."""
    cache=ROOT/"experiments/cache";cache.mkdir(parents=True,exist_ok=True)
    files=[ROOT/"ntu-115-1-ml-learning-tech-reg-game"/f"{s}.csv" for s in ["train","test"]]
    files += [ROOT/"train_hvac.py",ROOT/"experiments/feature_search.py",ROOT/"experiments/global_search.py"]
    signature={str(p.relative_to(ROOT)):file_digest(p) for p in files}
    path=cache/"frozen_runner_cache_manifest.json"
    if not path.exists() or json.loads(path.read_text())!=signature:
        core.log("Rebuild verified feature cache for current data and source")
        from experiments.feature_search import extra_features,thermal_features
        raw,test=core.read_data(ROOT/"ntu-115-1-ml-learning-tech-reg-game")
        raw.to_pickle(cache/"train.pkl");test.to_pickle(cache/"test.pkl")
        for function,pattern in [(core.make_features,"{split}_features.pkl"),
                                 (extra_features,"extra_features_{split}.pkl"),
                                 (thermal_features,"thermal_features_{split}.pkl")]:
            a,b=function(raw,test)
            for split,frame in [("train",a),("test",b)]:
                destination=cache/pattern.format(split=split)
                temporary=destination.with_suffix(".tmp.pkl")
                frame.to_pickle(temporary);temporary.replace(destination)
            del a,b;gc.collect()
        core.save_json(path,signature)
    ensure_cache("thermal")
    return signature


def freeze_component(source, target, source_fold=None):
    """Resolve experiment metadata to a self-contained model specification."""
    source_fold=source_fold or ("april" if target=="heating_energy" else "september")
    family,name=source.split("/",1)
    directory=ROOT/"experiments/results"/family/name
    spec={"source":source,"target":target,"rounds_selected_on":source_fold,"anchor":"none"}
    if family=="global":
        m=json.loads((directory/f"{source_fold}_{target}.json").read_text())
        if name=="catboost":raise ValueError("CatBoost was not selected for the frozen LGB ensemble")
        spec.update(kind="lgb",features=m["features"],parameters=m["parameters"],rounds=m["best_iteration"])
        if name=="thermal_residual":spec["anchor"]="thermal"
        elif name=="indoor_residual":spec["anchor"]="midpoint"
    elif family=="feature_search":
        m=json.loads((directory/"metrics.json").read_text())[source_fold]
        if any(c.startswith("future_") for c in m["features"]):
            raise ValueError("Frozen production candidate currently supports causal features only")
        spec.update(kind="lgb",features=m["features"],parameters=m["parameters"],rounds=m["rounds"][target])
    elif family=="hurdle":
        config=json.loads((directory/"configuration.json").read_text())
        m=json.loads((directory/"metrics.json").read_text())[source_fold]
        spec.update(kind="hurdle",features=config["features"],
                    parameters=hurdle_params(SimpleNamespace(threads=3),"binary"),
                    rounds=m["rounds"][target],levels=config["levels"])
    else:raise ValueError(source)
    spec["categorical_features"]=[c for c in core.CATEGORICAL if c in spec["features"]]
    return spec


def anchor(X, kind):
    if kind=="thermal":return thermal_anchor(X)
    if kind=="midpoint":return ((X.Indoor_CoolSetpoint+X.Indoor_HeatSetpoint)/2).fillna(72).to_numpy()
    return np.zeros(len(X))


def component_prediction(spec, fit, valid, X, XV, directory, threads, predict_only=False,feature_signature=None):
    directory.mkdir(parents=True,exist_ok=True)
    target=spec["target"]
    observed=fit[target].notna().to_numpy()
    xx=X.loc[:,spec["features"]]
    xp=XV.loc[:,spec["features"]]
    parameters=dict(spec["parameters"],num_threads=threads)
    manifest={"spec":spec,"fit_ids_sha256":hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest(),
              "fit_labels_sha256":hashlib.sha256(fit[target].to_numpy().tobytes()).hexdigest(),
              "lightgbm":lgb.__version__,"feature_signature":feature_signature}
    manifest_path=directory/"manifest.json"
    compatible=manifest_path.exists() and json.loads(manifest_path.read_text())==manifest
    if predict_only and not compatible:
        raise ValueError(f"Missing/incompatible persisted model: {directory}")
    if not compatible:
        # A failed refit must never leave old metadata blessing mixed model files.
        manifest_path.unlink(missing_ok=True)
    if spec["kind"]=="lgb":
        path=directory/"model.txt"
        if predict_only and not path.exists():raise ValueError(f"Missing persisted model: {path}")
        if compatible and path.exists():model=lgb.Booster(model_file=str(path))
        else:
            y=fit.loc[observed,target].to_numpy()-anchor(xx.loc[observed],spec["anchor"])
            assert np.isfinite(y).all()
            ds=lgb.Dataset(xx.loc[observed],label=y,categorical_feature=spec["categorical_features"])
            model=lgb.train(parameters,ds,num_boost_round=int(spec["rounds"]))
            model.save_model(str(path));del ds
        pred=model.predict(xp,num_threads=threads)+anchor(xp,spec["anchor"])
    elif spec["kind"]=="hurdle":
        path=directory/"classifier.txt"
        if predict_only and not path.exists():raise ValueError(f"Missing persisted classifier: {path}")
        if compatible and path.exists():model=lgb.Booster(model_file=str(path))
        else:
            ds=lgb.Dataset(xx.loc[observed],label=fit.loc[observed,target].gt(0).astype(int),categorical_feature=spec["categorical_features"])
            model=lgb.train(dict(parameters,objective="binary"),ds,num_boost_round=int(spec["rounds"]["classifier"]))
            model.save_model(str(path));del ds
        probability=model.predict(xp,num_threads=threads)
        np.save(directory/"probability.npy",probability)
        positive=observed & fit[target].gt(0).to_numpy()
        qp=[]
        for alpha in spec["levels"]:
            path=directory/f"q{alpha}.txt"
            if predict_only and not path.exists():raise ValueError(f"Missing persisted quantile model: {path}")
            if compatible and path.exists():model=lgb.Booster(model_file=str(path))
            else:
                ds=lgb.Dataset(xx.loc[positive],label=fit.loc[positive,target],categorical_feature=spec["categorical_features"])
                model=lgb.train(dict(parameters,objective="quantile",alpha=alpha),ds,num_boost_round=int(spec["rounds"][str(alpha)]))
                model.save_model(str(path));del ds
            qp.append(model.predict(xp,num_threads=threads))
        quantiles=np.column_stack(qp)
        np.save(directory/"quantiles.npy",quantiles)
        pred=mixture_median(probability,quantiles,spec["levels"])
    else:raise ValueError(spec["kind"])
    if target!="indoor_temperature":pred=np.maximum(pred,0)
    assert np.isfinite(pred).all()
    core.save_json(manifest_path,manifest)
    np.save(directory/"predictions.npy",pred)
    np.save(directory/"prediction_ids.npy",valid.id.to_numpy())
    del model;gc.collect()
    return pred


def local_prediction(target, fit, valid, X, XV, directory, predict_only,feature_signature=None):
    """Original fixed220 local model, with persisted models and explicit fallback."""
    from experiments.per_household import OWN_TARGETS
    if target not in OWN_TARGETS:raise ValueError("No local heating model")
    cols=[c for c in core.CATEGORICAL if c!="household_id"]
    base_names=list(pd.read_pickle(ROOT/"experiments/cache/train_features.pkl").columns)
    features=[c for c in base_names if c not in ["household_id","year_sin","year_cos"]]
    p=dict(objective="regression_l1",metric="l1",learning_rate=.05,num_leaves=15,
           min_data_in_leaf=25,feature_fraction=.9,lambda_l2=5,max_bin=63,verbosity=-1,
           num_threads=1,seed=20261008,deterministic=True,force_col_wise=True)
    signature={"fit_ids_sha256":hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest(),
               "fit_labels_sha256":hashlib.sha256(fit[target].to_numpy().tobytes()).hexdigest(),
               "parameters":p,"features":features,"rounds":220,"minimum_rows":672,
               "feature_signature":feature_signature}
    directory=directory/digest(signature)[:12]
    predictions=np.zeros(len(valid));available=np.zeros(len(valid),dtype=bool)
    directory.mkdir(parents=True,exist_ok=True)
    core.save_json(directory/"manifest.json",signature)
    for hh, idx in valid.groupby("household_id").indices.items():
        select=fit.household_id.eq(hh)&fit[target].notna()
        if select.sum()<672:continue
        model_path=directory/f"{hh}.txt";constant_path=directory/f"{hh}.json"
        y=fit.loc[select,target]
        if model_path.exists():
            model=lgb.Booster(model_file=str(model_path));pred=model.predict(XV.iloc[idx][features],num_threads=1)
        elif constant_path.exists():pred=np.full(len(idx),json.loads(constant_path.read_text())["constant"])
        else:
            if predict_only:raise ValueError(f"Missing local model: {model_path}")
            if y.nunique()==1:
                pred=np.full(len(idx),float(y.iloc[0]));core.save_json(constant_path,{"constant":float(y.iloc[0])})
            else:
                # Select a small household before selecting its feature columns.
                ds=lgb.Dataset(X.loc[select].loc[:,features],label=y,categorical_feature=cols)
                model=lgb.train(p,ds,num_boost_round=220);model.save_model(str(model_path))
                pred=model.predict(XV.iloc[idx][features],num_threads=1)
        predictions[idx]=np.maximum(pred,0) if target!="indoor_temperature" else pred
        available[idx]=True
    return predictions,available


def finalize_prediction(tree_prediction, recipe, neural_prediction=None):
    """Mix fixed components and apply the recorded output constraints."""
    prediction=np.asarray(tree_prediction,dtype=float).copy()
    if prediction.ndim!=2 or prediction.shape[1]!=4:raise ValueError("Expected four prediction columns")
    if recipe.get("neural"):
        weights=np.asarray(recipe["neural"]["weights"],dtype=float)
        if weights.shape!=(4,) or not np.isfinite(weights).all() or ((weights<0)|(weights>1)).any():
            raise ValueError("Neural weights must contain four values between zero and one")
        if neural_prediction is None or np.shape(neural_prediction)!=prediction.shape:
            raise ValueError("Missing or misaligned neural predictions")
        prediction=(1-weights)*prediction+weights*neural_prediction
    for j,target in enumerate(core.TARGETS[1:],start=1):
        prediction[:,j]=np.clip(prediction[:,j],0,recipe["targets"][target].get("cap",np.inf))
    if recipe.get("energy_quantum") is not None:
        quantum=float(recipe["energy_quantum"])
        if not np.isfinite(quantum) or quantum<=0:raise ValueError("Invalid energy quantum")
        prediction[:,1:]=np.round(prediction[:,1:]/quantum)*quantum
    if not np.isfinite(prediction).all():raise ValueError("Non-finite ensemble prediction")
    return prediction


def run(args):
    recipe=json.loads(args.recipe.read_text())
    signature=checked_cache()
    source_names=["train_optimized.py","train_hvac.py","experiments/hurdle.py",
                  "experiments/per_household.py","experiments/global_search.py","experiments/feature_search.py"]
    versions={"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"lightgbm":lgb.__version__}
    if recipe.get("neural"):
        import torch
        versions["torch"]=torch.__version__
        source_names += ["experiments/neural_baseline.py","experiments/neural_frozen.py"]
    sources={name:file_digest(ROOT/name) for name in source_names}
    snapshot=args.output_dir/"source_snapshots"/digest(sources)[:12]
    for name in source_names:
        destination=snapshot/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,destination)
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl")
    test=pd.read_pickle(ROOT/"experiments/cache/test.pkl")
    X=load_features("train","thermal")
    XT=load_features("test","thermal") if args.mode in ["train","predict"] else None
    folds=["test"] if args.mode in ["train","predict"] else args.folds
    for fold in folds:
        start,end=FOLDS[fold]
        train_mask=raw.timestamp.lt(pd.Timestamp(start,tz="UTC"))
        if fold=="test":valid=test;XV=XT
        else:
            vm=raw.timestamp.ge(pd.Timestamp(start,tz="UTC"))&raw.timestamp.lt(pd.Timestamp(end,tz="UTC"))
            valid=raw.loc[vm].reset_index(drop=True);XV=X.loc[vm].reset_index(drop=True)
        fit=raw.loc[train_mask].reset_index(drop=True);XX=X.loc[train_mask].reset_index(drop=True)
        fold_dir=args.output_dir/fold;fold_dir.mkdir(parents=True,exist_ok=True)
        provenance={"started_utc":datetime.now(timezone.utc).isoformat(),"mode":args.mode,"fold":fold,
                    "recipe_sha256":digest(recipe),"versions":versions,"sources_sha256":sources,
                    "feature_signature":signature,"threads":args.threads,"training_rows":len(fit),
                    "prediction_rows":len(valid),"training_before":start,"status":"started"}
        core.save_json(fold_dir/f"run_{args.mode}.json",provenance)
        prediction=np.zeros((len(valid),4))
        for j,target in enumerate(core.TARGETS):
            cfg=recipe["targets"][target]
            assert abs(sum(m["weight"] for m in cfg["members"])-1)<1e-8
            for member in cfg["members"]:
                spec=recipe["components"][member["component"]]
                assert spec["target"]==target
                core.log(f"{fold} {target} {spec['source']}: frozen rounds {spec['rounds']}")
                directory=fold_dir/"models"/target/member["component"]
                prediction[:,j]+=member["weight"]*component_prediction(spec,fit,valid,XX,XV,directory,args.threads,args.mode=="predict",signature)
            if cfg.get("local_weight",0):
                local,available=local_prediction(target,fit,valid,XX,XV,fold_dir/"models"/target/"local",args.mode=="predict",signature)
                prediction[:,j]+=cfg["local_weight"]*available*(local-prediction[:,j])
            if j:
                prediction[:,j]=np.clip(prediction[:,j],0,cfg.get("cap",np.inf))
                prediction[:,j]=np.where(prediction[:,j]<cfg.get("zero_threshold",0),0,prediction[:,j])
        npred=None
        if recipe.get("neural"):
            from experiments.neural_frozen import fit_predict
            neural=recipe["neural"]
            npred=fit_predict(fit,valid,XX,XV,fold_dir/"models/neural",neural["spec"],
                              predict_only=args.mode=="predict",feature_signature=signature)
        prediction=finalize_prediction(prediction,recipe,npred)
        np.save(fold_dir/"predictions.npy",prediction);np.save(fold_dir/"ids.npy",valid.id.to_numpy())
        core.save_json(fold_dir/"recipe.json",recipe)
        if fold!="test":
            seen=valid.household_id.isin(fit.household_id.unique())
            report={"recipe_sha256":digest(recipe),"fixed_rounds_no_validation_selection":True,
                    "overall":core.score(valid,prediction),"seen":core.score(valid,prediction,seen),
                    "cold":core.score(valid,prediction,valid.Outdoor_Temperature.lt(50)),
                    "new_households":core.score(valid,prediction,~seen)}
            core.save_json(fold_dir/"metrics.json",report)
            core.log(f"{fold}: {report['overall']}")
        else:
            sample=pd.read_csv(ROOT/"ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv")
            if (not sample.id.is_unique or not valid.id.is_unique or len(sample)!=len(valid)
                    or set(sample.id)!=set(valid.id)):
                raise ValueError("Sample and test must contain the same unique IDs exactly once")
            if list(sample.columns)!=["id",*core.TARGETS]:
                raise ValueError("Unexpected submission column order")
            frame=pd.DataFrame(prediction,index=pd.Index(valid.id,name="id"),columns=core.TARGETS).reindex(sample.id).reset_index()
            args.submission.parent.mkdir(parents=True,exist_ok=True)
            frame.to_csv(args.submission,index=False,float_format="%.8f")
            saved=pd.read_csv(args.submission)
            assert list(saved.columns)==list(sample.columns) and saved.id.equals(sample.id)
            assert np.isfinite(saved[core.TARGETS].to_numpy()).all() and saved[core.TARGETS[1:]].ge(0).all().all()
            core.save_json(fold_dir/"submission_checks.json",{"rows":len(saved),"all_finite":True,"hvac_nonnegative":True,
                          "id_order_matches_sample":True,"sha256":hashlib.sha256(args.submission.read_bytes()).hexdigest(),
                          "recipe_sha256":digest(recipe)})
            core.log(f"Saved and verified {args.submission}")
        provenance.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat())
        core.save_json(fold_dir/f"run_{args.mode}.json",provenance)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["validate","train","predict"],default="validate")
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--folds",nargs="+",default=["march","august"],choices=[f for f in FOLDS if f!="test"])
    p.add_argument("--output-dir",type=Path,default=ROOT/"optimized")
    p.add_argument("--submission",type=Path,default=ROOT/"submission_optimized.csv")
    p.add_argument("--threads",type=int,default=4)
    run(p.parse_args())
