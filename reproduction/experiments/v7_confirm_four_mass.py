"""Fixed four-mass confirmations against fan75+q5; winter first, no tuning.

Prepare/run require both development gates. Warm-to-winter is retrospective,
uses the original April-count base, and must not regress before forward fits.
Whole-Q1 inference requires all five gates and a separately frozen runner.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v7_fan_four_mass as model
from experiments import v6_fan75_q5_combo as prior
import lightgbm as lgb
import numpy as np
import pandas as pd

OUT=model.OUT/"confirmation"
FOLDS={"winter":2,"march":3,"may":5,"july":7,"august":8}
FORWARD=["march","may","july","august"]
LEGACY=ROOT/"experiments/results/hurdle/cold_transfer"
BASE_COUNTS={"classifier":307,"0.1":434,"0.3":471,"0.5":1000}


def read(path):return model.read(path)


def development_passed():
    dev=read(model.OUT/"development/selection.json")
    gates=model.development_gates(dev["deltas"])
    assert dev["gates"]==gates and all(gates.values()) and dev["passed"] is True,"Development failed or incomplete"
    assert dev["plan_sha256"]==model.sha(model.OUT/"plan.json")
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl")
    for fold,month in model.FOLDS.items():
        directory=model.OUT/"development"/fold;r=read(directory/"metrics.json")
        valid=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        np.testing.assert_array_equal(np.load(directory/"ids.npy"),valid.id.to_numpy())
        p=np.load(directory/"probability.npy");q=np.load(directory/"quantiles.npy")
        for j,(head,metadata) in enumerate(r["heads"].items()):
            name="classifier" if head=="classifier" else f"q{head}"
            path=directory/"models"/f"{name}_first_prediction.npy"
            assert model.sha(path)==metadata["prediction_sha256"]
            assert model.sha(directory/"models"/f"{name}.txt")==metadata["model_sha256"]
            np.testing.assert_array_equal(p if head=="classifier" else q[:,model.LEVELS.index(float(head))],np.load(path))
        candidate=model.processed(.25*np.load(directory/"base.npy")+.75*model.four_mass_median(p,q))
        baseline=np.load(prior.OUT/"development"/fold/"candidate_fan.npy")
        np.testing.assert_array_equal(candidate,np.load(directory/"candidate_fan.npy"))
        np.testing.assert_array_equal(baseline,np.load(directory/"baseline_fan.npy"))
        y=valid.fan_energy.to_numpy(dtype=float);take=np.isfinite(y)
        a=float(np.abs(y[take]-baseline[take]).mean());b=float(np.abs(y[take]-candidate[take]).mean())
        assert a==r["baseline"]["overall"]["mae"] and b==r["candidate"]["overall"]["mae"]
        assert b-a==r["fan_delta"]==dev["deltas"][fold]
    return dev


def locations():
    oldrecipe=read(prior.FAN75/"candidate_recipe.json")
    result={}
    for fold in FOLDS:
        base,_=prior.old_locations(fold,oldrecipe)
        result[fold]={"base":str(base.relative_to(ROOT)) if base else None,
            "mass":str((prior.Q5CONF/fold/"new_component").relative_to(ROOT)),
            "reference":str((prior.OUT/"confirmation"/fold).relative_to(ROOT))}
    return result


def paths(locs):
    files=[Path(__file__),ROOT/"experiments/v7_fan_four_mass.py",model.OUT/"source.py",model.OUT/"plan.json",
        model.OUT/"development/selection.json",prior.OUT/"candidate_recipe.json",prior.OUT/"plan.json",
        prior.OUT/"confirmation/acceptance.json",prior.OUT/"confirmation_input_inventory.json",prior.FAN75/"candidate_recipe.json",
        LEGACY/"configuration.json",LEGACY/"metrics.json"]
    for fold in model.FOLDS:
        folder=model.OUT/"development"/fold
        files += [p for p in folder.rglob("*") if p.is_file()]
    for fold,loc in locs.items():
        for kind in ["base","mass"]:
            if loc[kind]:files += [p for p in (ROOT/loc[kind]).iterdir() if p.is_file()]
        files += [ROOT/loc["reference"]/n for n in ["ids.npy","candidate_fan.npy","metrics.json"]]
    files += [LEGACY/n for n in ["cold_transfer_id.npy","cold_transfer_prediction.npy","cold_transfer_fan_energy_probability.npy","cold_transfer_fan_energy_quantiles.npy"]]
    files += [LEGACY/"models/cold_transfer"/f"fan_energy_{s}.txt" for s in ["classifier","q0.1","q0.3","q0.5"]]
    files += [ROOT/"experiments/results/optimization_v5/existing_folds_three_mass/winter/control_provenance.json"]
    return sorted(set(files))


def prepare():
    development_passed();plan=read(model.OUT/"plan.json");model.verify(plan["source_sha256"])
    recipe=read(prior.OUT/"candidate_recipe.json");old=recipe["components"][prior.NEW_KEY]
    assert old["rounds"]==model.COUNTS["september"]
    assert old["features"]==plan["features"] and old["parameters"]==plan["parameters"]
    assert recipe["targets"]["fan_energy"]["members"]==[{"component":prior.BASE_KEY,"weight":.25},{"component":prior.NEW_KEY,"weight":.75}]
    assert read(LEGACY/"metrics.json")["cold_transfer"]["rounds"]["fan_energy"]==BASE_COUNTS
    accepted=read(prior.OUT/"confirmation/acceptance.json")
    assert accepted["passed"] and model.sha(prior.OUT/"confirmation_input_inventory.json")==accepted["artifact_inventory_sha256"]
    upstream=read(prior.OUT/"confirmation_input_inventory.json");model.verify(upstream)
    locs=locations()
    contract={"development_plan_sha256":model.sha(model.OUT/"plan.json"),"development_selection_sha256":model.sha(model.OUT/"development/selection.json"),
        "baseline_recipe_sha256":model.sha(prior.OUT/"candidate_recipe.json"),"locations":locs,
        "rounds":model.COUNTS["september"],"policy":plan["confirmation"],"whole_cold_season_policy":plan["whole_cold_season"],
        "winter_base_counts":BASE_COUNTS,"winter_provenance_limit":"Legacy base lacks original fit-ID/label manifest; retain historical source and exact counts; replay all4 heads, invent no manifest",
        "order":"Winter first; failure stops family. Forward fits require saved winter fan delta<=0. Any parallel processes must own disjoint folds, maximum2x3threads authorized externally",
        "training":"Only six new four-state heads; strict prior-period masks, fixed September rounds, no valid_set/early stop; no other-target fits",
        "folds":FOLDS,"no_test_inference_or_CSV":True,"acceptance":"Five-fold pass is preliminary; production remains gated by separately frozen whole-Q1 inference",
        "source_sha256":{**upstream,**{str(p.relative_to(ROOT)):model.sha(p) for p in paths(locs)}},"lightgbm":lgb.__version__}
    file=OUT/"plan.json"
    if file.exists():contract["declared_utc"]=read(file)["declared_utc"];assert read(file)==contract
    else:
        contract["declared_utc"]=datetime.now(timezone.utc).isoformat();model.write_json(file,contract)
        shutil.copy2(Path(__file__),OUT/"source.py")
    print(json.dumps({"confirmation_plan_sha256":model.sha(file),"source_sha256":model.sha(Path(__file__)),"no_confirmation_scores_computed":True}),flush=True)


def validate_controls(fold,fit,valid,XV,plan):
    loc=plan["locations"][fold];signature=read(ROOT/"experiments/cache/frozen_runner_cache_manifest.json")
    recipe=read(prior.OUT/"candidate_recipe.json");mass=ROOT/loc["mass"]
    # Original extension manifest retains its source/key; check that exact spec.
    oldspec=read(prior.OUT/"plan.json")["q5_spec"]
    value,p,q=prior.component(mass,oldspec,fit,valid,signature)
    for head,count in oldspec["rounds"].items():
        path=mass/("classifier.txt" if head=="classifier" else f"q{head}.txt")
        booster=lgb.Booster(model_file=str(path));assert booster.feature_name()==oldspec["features"]
        assert booster.current_iteration()==count and booster.num_trees()==count*(3 if head=="classifier" else 1)
        assert booster.params["objective"]==("multiclass" if head=="classifier" else "quantile")
        if head!="classifier":assert float(booster.params["alpha"])==float(head)
        del booster
    if loc["base"]:
        base,_,_=prior.component(ROOT/loc["base"],recipe["components"][prior.BASE_KEY],fit,valid,signature)
        replay={"legacy_base":False}
    else:
        config=read(LEGACY/"configuration.json");assert config["levels"]==[.1,.3,.5]
        np.testing.assert_array_equal(np.load(LEGACY/"cold_transfer_id.npy"),valid.id.to_numpy())
        base=np.load(LEGACY/"cold_transfer_prediction.npy")[:,3]
        bp=np.load(LEGACY/"cold_transfer_fan_energy_probability.npy");bq=np.load(LEGACY/"cold_transfer_fan_energy_quantiles.npy")
        rp=[];replay={"legacy_base":True,"counts":BASE_COUNTS,"max_head_absolute_differences":{},
            "provenance_limit":plan["winter_provenance_limit"],"existing_raw_array_used_without_cast":True}
        for j,(head,count) in enumerate(BASE_COUNTS.items()):
            path=LEGACY/"models/cold_transfer"/f"fan_energy_{'classifier' if head=='classifier' else 'q'+head}.txt"
            booster=lgb.Booster(model_file=str(path));assert booster.feature_name()==config["features"]
            assert booster.current_iteration()==count and booster.num_trees()==count
            assert booster.params["objective"]==("binary" if head=="classifier" else "quantile")
            if head!="classifier":assert float(booster.params["alpha"])==float(head)
            a=booster.predict(XV[config["features"]],num_threads=3);expected=bp if head=="classifier" else bq[:,j-1]
            np.testing.assert_allclose(a,expected,rtol=1e-7,atol=1e-5)
            replay["max_head_absolute_differences"][head]=float(np.max(np.abs(a-expected)));rp.append(a);del booster
        rebuilt=model.mixture_median(bp,bq,config["levels"])
        np.testing.assert_allclose(base,rebuilt,rtol=1e-7,atol=1e-5)
    baseline=model.processed(.25*base+.75*value);reference=ROOT/loc["reference"]
    np.testing.assert_array_equal(np.load(reference/"ids.npy"),valid.id.to_numpy())
    np.testing.assert_array_equal(baseline,np.load(reference/"candidate_fan.npy"))
    return base,baseline,replay


def require_winter():
    integrity=read(OUT/"winter/integrity.json");model.verify(integrity["files_sha256"])
    result=read(OUT/"winter/metrics.json")
    assert result["confirmation_plan_sha256"]==model.sha(OUT/"plan.json")
    assert result["fan_delta"]<=0,"Winter regressed: all later fits/whole-season inference forbidden"


def run(folds,predict_only=False,owner="model_review"):
    development_passed();plan=read(OUT/"plan.json");dev=read(model.OUT/"plan.json")
    model.verify(plan["source_sha256"]);model.verify(dev["source_sha256"])
    accepted=read(prior.OUT/"confirmation/acceptance.json")
    assert accepted["passed"] and model.sha(prior.OUT/"confirmation_input_inventory.json")==accepted["artifact_inventory_sha256"]
    model.verify(read(prior.OUT/"confirmation_input_inventory.json"))
    assert model.sha(Path(__file__))==model.sha(OUT/"source.py")
    if folds[0]!="winter":require_winter()
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl");features=model.load_features("train","thermal")
    assert len(raw)==len(features) and list(features.columns)==dev["features"]
    for fold in folds:
        if fold!="winter":require_winter()
        directory=OUT/fold;lock=OUT/f".{fold}.lock"
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        lease={"owner":owner,"pid":__import__("os").getpid(),"fold":fold,"mode":"predict_only" if predict_only else "fixed_fit",
            "started_utc":datetime.now(timezone.utc).isoformat(),"confirmation_plan_sha256":model.sha(OUT/"plan.json")}
        with lock.open("x") as stream:
            json.dump(lease,stream)
        model.immutable(OUT/"scheduler"/f"{fold}_{stamp}_started.json",lease)
        completed=False
        try:
            if predict_only or (directory/"integrity.json").exists():
                model.verify(read(directory/"integrity.json")["files_sha256"])
            month=FOLDS[fold];fm=raw.timestamp.dt.month.ge(4) if fold=="winter" else raw.timestamp.dt.month.lt(month)
            vm=raw.timestamp.dt.month.eq(month)
            assert not (fm&vm).any()
            fit=raw.loc[fm].reset_index(drop=True);valid=raw.loc[vm].reset_index(drop=True)
            X=features.loc[fm].reset_index(drop=True);XV=features.loc[vm].reset_index(drop=True)
            base,baseline,replay=validate_controls(fold,fit,valid,XV,plan)
            observed=fit.fan_energy.notna().to_numpy();inside=observed&(fit.fan_energy>0)&(fit.fan_energy<30)&fit.fan_energy.ne(5)
            p,cm=model.fit_head("classifier",fit,valid.id.to_numpy(),X,XV,observed,model.classes(fit.loc[observed,"fan_energy"]),plan["rounds"]["classifier"],directory/"models",dev,predict_only)
            q=[];heads={"classifier":cm}
            for a in model.LEVELS:
                z,meta=model.fit_head(str(a),fit,valid.id.to_numpy(),X,XV,inside,fit.loc[inside,"fan_energy"].to_numpy(),plan["rounds"][str(a)],directory/"models",dev,predict_only)
                q.append(z);heads[str(a)]=meta
            q=np.column_stack(q);component=model.four_mass_median(p,q);candidate=model.processed(.25*base+.75*component)
            masks=prior.slices(fit,valid);masks.update(truth_five=valid.fan_energy.eq(5).to_numpy(),outdoor_le30=valid.Outdoor_Temperature.le(30).to_numpy())
            y=valid.fan_energy.to_numpy(dtype=float);before,after=[model.score_slices(y,a,masks) for a in [baseline,candidate]]
            delta=after["overall"]["mae"]-before["overall"]["mae"]
            report={"fold":fold,"confirmation_plan_sha256":model.sha(OUT/"plan.json"),"fit_ids_sha256":model.array_sha(fit.id.to_numpy()),
                "fit_labels_sha256":model.array_sha(fit.fan_energy.to_numpy()),"evaluation_ids_sha256":model.array_sha(valid.id.to_numpy()),
                "fit_rows":len(fit),"evaluation_rows":len(valid),"heads":heads,"baseline":before,"candidate":after,"fan_delta":delta,"weighted_delta":.2*delta,
                "bootstrap":model.bootstrap(valid,baseline,candidate,seed=20261011,repetitions=2000),"control_replay":replay,"baseline_reconstruction_exact":True}
            for name,a in [("ids",valid.id.to_numpy()),("probability",p),("quantiles",q),("component",component),("base",base),("baseline_fan",baseline),("candidate_fan",candidate)]:
                model.immutable(directory/f"{name}.npy",a)
            model.immutable(directory/"metrics.json",report)
            files=sorted(p for p in directory.rglob("*") if p.is_file() and p.name!="integrity.json")
            model.immutable(directory/"integrity.json",{"confirmation_plan_sha256":model.sha(OUT/"plan.json"),
                "files_sha256":{str(p.relative_to(ROOT)):model.sha(p) for p in files}})
            completed=True
            print(json.dumps({"fold":fold,"fan_delta":delta,"baseline":before["overall"],"candidate":after["overall"]}),flush=True)
            del fit,valid,X,XV;gc.collect()
            if fold=="winter" and delta>0:
                model.immutable(OUT/"winter_rejection.json",{"passed":False,"reason":"strict winter delta<=0 failed; no forward fits or Q1", "fan_delta":delta,"confirmation_plan_sha256":model.sha(OUT/"plan.json")})
                break
        finally:
            model.immutable(OUT/"scheduler"/f"{fold}_{stamp}_finished.json",dict(lease,completed=completed,finished_utc=datetime.now(timezone.utc).isoformat()))
            lock.unlink()
    model.verify(plan["source_sha256"]);model.verify(dev["source_sha256"])


def assess():
    plan=read(OUT/"plan.json");model.verify(plan["source_sha256"])
    results={f:read(OUT/f/"metrics.json") for f in FOLDS}
    for f in FOLDS:model.verify(read(OUT/f/"integrity.json")["files_sha256"])
    assert all(r["confirmation_plan_sha256"]==model.sha(OUT/"plan.json") for r in results.values())
    deltas={f:r["fan_delta"] for f,r in results.items()};values=[deltas[f] for f in FORWARD]
    gates={"mean_forward_lt0":float(np.mean(values))<0,"at_least3of4_improve":sum(v<0 for v in values)>=3,
        "each_forward_le0.01":all(v<=.01 for v in values),"winter_le0":deltas["winter"]<=0}
    record={"passed":all(gates.values()),"gates":gates,"deltas":deltas,"mean_forward_weighted_delta":float(np.mean(values))*.2,
        "result_sha256":{str((OUT/f/n).relative_to(ROOT)):model.sha(OUT/f/n) for f in FOLDS for n in ["metrics.json","integrity.json"]},
        "confirmation_plan_sha256":model.sha(OUT/"plan.json"),"whole_Q1_pending":all(gates.values()),"production_accepted":False,
        "next_action":"Freeze Q1 inference-only runner; require total delta<0 and each Jan/Feb/Mar<=.01" if all(gates.values()) else "REJECT; no Q1 or production"}
    model.immutable(OUT/"acceptance.json",record);print(json.dumps(record,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only",action="store_true");group.add_argument("--run",action="store_true")
    group.add_argument("--predict-only",action="store_true");group.add_argument("--assess",action="store_true")
    parser.add_argument("--folds",nargs="+",choices=list(FOLDS),default=list(FOLDS))
    parser.add_argument("--owner",default="model_review",choices=["model_review","feature_search","root"]);args=parser.parse_args()
    assert len(args.folds)==len(set(args.folds)),"Duplicate requested fold"
    if args.prepare_only:prepare()
    elif args.assess:assess()
    else:run(args.folds,predict_only=args.predict_only,owner=args.owner)
