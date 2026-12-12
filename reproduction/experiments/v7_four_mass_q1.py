"""Gated whole-Q1 retrospective, inference only from identical winter models.

Preparation is forbidden until development and all five confirmations pass.
Freeze every source/model/input before prediction. Reproduce February exactly
before selecting January/March evaluation targets or computing their scores.
No model training, optimizer, test-data inference, submission or parameter search.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v7_fan_four_mass as four
from experiments import v7_confirm_four_mass as confirmation
from experiments import v6_fan75_q5_combo as prior

OUT=four.OUT/"whole_q1"
WINTER=confirmation.OUT/"winter"
NEW=WINTER/"models"
OLD=prior.Q5CONF/"winter/new_component"
BASE=confirmation.LEGACY
HEADS=["classifier","0.1","0.3","0.5","0.7","0.9"]


def read(path):return four.read(path)


def immutable(path,value):return four.immutable(path,value)


def acceptance_gates(deltas):
    values=np.asarray([deltas[f] for f in confirmation.FORWARD],dtype=float)
    assert np.isfinite(values).all() and np.isfinite(deltas["winter"])
    return {"mean_forward_lt0":float(values.mean())<0,"at_least3of4_improve":int((values<0).sum())>=3,
            "each_forward_le0.01":bool((values<=.01).all()),"winter_le0":deltas["winter"]<=0}


def require_all_five():
    """Read existing accepted metrics only; do not load Q1 labels/predictions."""
    dev=read(four.OUT/"development/selection.json")
    assert dev["passed"] is True and dev["gates"]==four.development_gates(dev["deltas"])
    assert all(dev["gates"].values()) and dev["plan_sha256"]==four.sha(four.OUT/"plan.json")
    accept=read(confirmation.OUT/"acceptance.json")
    gate=acceptance_gates(accept["deltas"])
    assert accept["gates"]==gate and all(gate.values()) and accept["passed"] is True
    assert accept["production_accepted"] is False and accept["whole_Q1_pending"] is True
    assert accept["confirmation_plan_sha256"]==four.sha(confirmation.OUT/"plan.json")
    four.verify(accept["result_sha256"])
    for fold in confirmation.FOLDS:
        directory=confirmation.OUT/fold;meta=read(directory/"metrics.json")
        integrity=read(directory/"integrity.json")
        assert meta["confirmation_plan_sha256"]==integrity["confirmation_plan_sha256"]==four.sha(confirmation.OUT/"plan.json")
        four.verify(integrity["files_sha256"])
        delta=meta["candidate"]["overall"]["mae"]-meta["baseline"]["overall"]["mae"]
        assert delta==meta["fan_delta"]==accept["deltas"][fold]
        assert meta["weighted_delta"]==.2*delta
    four.verify(read(four.OUT/"plan.json")["source_sha256"])
    four.verify(read(confirmation.OUT/"plan.json")["source_sha256"])
    return accept


def prepare():
    require_all_five()
    dev=read(four.OUT/"plan.json");cp=read(confirmation.OUT/"plan.json")
    assert dev["whole_cold_season"]==cp["whole_cold_season_policy"]
    mapping={}
    def merge(values):
        for k,v in values.items():
            if k in mapping:assert mapping[k]==v,k
            mapping[k]=v
    merge(dev["source_sha256"]);merge(cp["source_sha256"])
    merge(read(confirmation.OUT/"acceptance.json")["result_sha256"])
    for fold in confirmation.FOLDS:merge(read(confirmation.OUT/fold/"integrity.json")["files_sha256"])
    files=[Path(__file__),ROOT/"experiments/v7_fan_four_mass.py",ROOT/"experiments/v7_confirm_four_mass.py",
        four.OUT/"plan.json",four.OUT/"source.py",four.OUT/"development/selection.json",confirmation.OUT/"plan.json",
        confirmation.OUT/"source.py",confirmation.OUT/"acceptance.json",WINTER/"integrity.json",
        ROOT/"experiments/cache/frozen_runner_cache_manifest.json",prior.OUT/"plan.json",prior.OUT/"confirmation_input_inventory.json"]
    files += [p for folder in [OLD,NEW] for p in folder.rglob("*") if p.is_file()]
    merge({str(p.relative_to(ROOT)):four.sha(p) for p in files});four.verify(mapping)
    plan={"purpose":"Same-model Apr-Sep -> Jan-Mar retrospective, no new fitting or tuning.",
        "required_five_fold_acceptance_sha256":four.sha(confirmation.OUT/"acceptance.json"),
        "development_plan_sha256":four.sha(four.OUT/"plan.json"),"confirmation_plan_sha256":four.sha(confirmation.OUT/"plan.json"),
        "frozen_policy":dev["whole_cold_season"],"fit_mask":"2017-04-01 <= timestamp < 2017-10-01",
        "evaluation_mask":"2017-01-01 <= timestamp < 2017-04-01","new_model_directory":str(NEW.relative_to(ROOT)),
        "old_q5_model_directory":str(OLD.relative_to(ROOT)),"legacy_base_directory":str(BASE.relative_to(ROOT)),
        "new_counts":four.COUNTS["september"],"old_counts":read(prior.OUT/"plan.json")["q5_spec"]["rounds"],
        "legacy_base_counts":confirmation.BASE_COUNTS,"features":dev["features"],"weights":{"base":.25,"mass":.75},
        "legacy_base_provenance_limit":cp["winter_provenance_limit"],
        "legacy_february_raw_check":"Stored original float64 raw base and head predictions may have historical numeric differences; require original established rtol1e-7/atol1e-5 and record maximum differences. Final February baseline and candidate fan predictions MUST be bitwise equal; no overriding or patching to force equality.",
        "first_gate":"Reproduce February IDs, all new/old mass p/q and component predictions exactly; final baseline/candidate fan exact to already scored winter arrays BEFORE evaluating any January/March errors.",
        "scoring":"Quarter MAE is row-weighted over finite fan labels. Also report each month observed/missing coverage and raw-unit MAE. Weighted delta=.2*fan delta.",
        "gates":{"quarter_fan_delta_lt":0.,"each_month_fan_delta_le":.01},
        "scope":"Retrospective stress using already reused data, NOT an independent or pristine holdout. Shared legacy base remains April-count model for BOTH controls.",
        "no_training_or_optimizer":True,"no_test_labels_or_inference":True,"no_CSV_or_submission":True,
        "threads":3,"numpy":np.__version__,"pandas":pd.__version__,"lightgbm":lgb.__version__,"source_sha256":mapping}
    path=OUT/"plan.json"
    if path.exists():plan["declared_utc"]=read(path)["declared_utc"];assert read(path)==plan
    else:
        plan["declared_utc"]=datetime.now(timezone.utc).isoformat();four.write_json(path,plan)
        shutil.copy2(Path(__file__),OUT/"source.py")
    print(json.dumps({"plan_sha256":four.sha(path),"source_sha256":four.sha(Path(__file__)),"Q1_predictions_or_scores_computed":False}),flush=True)


def checked_model(path,features,count,objective,classes=1,alpha=None):
    model=lgb.Booster(model_file=str(path))
    assert model.feature_name()==features and model.current_iteration()==count and model.num_trees()==count*classes
    assert model.params["objective"]==objective
    if alpha is not None:assert float(model.params["alpha"])==alpha
    return model


def check_first_month_parts(ids,p,q,component,folder,old=False):
    idsfile="prediction_ids.npy" if old else "ids.npy"
    valuefile="predictions.npy" if old else "component.npy"
    for actual,name in [(ids,idsfile),(p,"probability.npy"),(q,"quantiles.npy"),(component,valuefile)]:
        np.testing.assert_array_equal(actual,np.load(folder/name))


def predict_mass(new,fit,valid,features,plan,feb):
    directory=NEW if new else OLD;output=[]
    dev=read(four.OUT/"plan.json");signature=read(ROOT/"experiments/cache/frozen_runner_cache_manifest.json")
    if not new:
        manifest=read(directory/"manifest.json");spec=read(prior.OUT/"plan.json")["q5_spec"]
        assert manifest["spec"]==spec and manifest["feature_signature"]==signature
        assert manifest["fit_ids_sha256"]==four.array_sha(fit.id.to_numpy())
        assert manifest["fit_labels_sha256"]==four.array_sha(fit.fan_energy.to_numpy())
        np.testing.assert_array_equal(np.load(directory/"prediction_ids.npy"),valid.loc[feb,"id"].to_numpy())
    for head in HEADS:
        name="classifier" if head=="classifier" else f"q{head}"
        count=plan["new_counts" if new else "old_counts"][head]
        if new:
            metadata=read(directory/f"{name}.json");c=metadata["contract"]
            assert c["plan_sha256"]==four.sha(four.OUT/"plan.json") and c["rounds"]==count
            assert c["features"]==plan["features"] and c["categorical_features"]==dev["categorical_features"]
            assert c["fit_ids_sha256"]==four.array_sha(fit.id.to_numpy())
            assert c["fit_labels_sha256"]==four.array_sha(fit.fan_energy.to_numpy())
            assert c["evaluation_ids_sha256"]==four.array_sha(valid.loc[feb,"id"].to_numpy())
            observed=fit.fan_energy.notna().to_numpy()
            mask=observed if head=="classifier" else observed&fit.fan_energy.gt(0)&fit.fan_energy.lt(30)&fit.fan_energy.ne(5)
            labels=four.classes(fit.loc[mask,"fan_energy"]) if head=="classifier" else fit.loc[mask,"fan_energy"].to_numpy()
            assert c["head_fit_ids_sha256"]==four.array_sha(fit.loc[mask,"id"].to_numpy())
            assert c["head_fit_labels_sha256"]==four.array_sha(labels)
            assert four.sha(directory/f"{name}.txt")==metadata["model_sha256"]
            assert four.sha(directory/f"{name}_first_prediction.npy")==metadata["prediction_sha256"]
        booster=checked_model(directory/f"{name}.txt",plan["features"],count,
            "multiclass" if head=="classifier" else "quantile",4 if new and head=="classifier" else 3 if head=="classifier" else 1,
            None if head=="classifier" else float(head))
        values=booster.predict(features,num_threads=3);assert np.isfinite(values).all()
        if new:np.testing.assert_array_equal(values[feb],np.load(directory/f"{name}_first_prediction.npy"))
        output.append(values);del booster
    p,q=output[0],np.column_stack(output[1:])
    component=four.four_mass_median(p,q) if new else four.three_mass_median(p,q)
    check_first_month_parts(valid.loc[feb,"id"].to_numpy(),p[feb],q[feb],component[feb],WINTER if new else OLD,old=not new)
    return p,q,component


def predict_base(valid,x,feb,plan):
    config=read(BASE/"configuration.json");assert config["levels"]==[.1,.3,.5]
    np.testing.assert_array_equal(valid.loc[feb,"id"].to_numpy(),np.load(BASE/"cold_transfer_id.npy"))
    expected_p=np.load(BASE/"cold_transfer_fan_energy_probability.npy");expected_q=np.load(BASE/"cold_transfer_fan_energy_quantiles.npy")
    output=[];differences={}
    for j,(head,count) in enumerate(plan["legacy_base_counts"].items()):
        name="classifier" if head=="classifier" else f"q{head}"
        booster=checked_model(BASE/"models/cold_transfer"/f"fan_energy_{name}.txt",config["features"],count,
            "binary" if head=="classifier" else "quantile",alpha=None if head=="classifier" else float(head))
        values=booster.predict(x[config["features"]],num_threads=3)
        expected=expected_p if head=="classifier" else expected_q[:,j-1]
        np.testing.assert_allclose(values[feb],expected,rtol=1e-7,atol=1e-5)
        differences[head]=float(np.max(np.abs(values[feb]-expected)));output.append(values);del booster
    p,q=output[0],np.column_stack(output[1:]);base=four.mixture_median(p,q,[.1,.3,.5])
    original=np.load(BASE/"cold_transfer_prediction.npy")[:,3]
    assert str(original.dtype)=="float64"
    np.testing.assert_allclose(base[feb],original,rtol=1e-7,atol=1e-5)
    differences["base_raw"]=float(np.max(np.abs(base[feb]-original)))
    return p,q,base,differences


def score(y,before,after,take):
    take=np.asarray(take,dtype=bool);observed=take&np.isfinite(y)
    assert observed.any()
    a=float(np.abs(y[observed]-before[observed]).mean());b=float(np.abs(y[observed]-after[observed]).mean())
    return {"rows":int(take.sum()),"observed_rows":int(observed.sum()),"missing_target_rows":int((take&~np.isfinite(y)).sum()),
        "baseline_mae":a,"candidate_mae":b,"fan_delta":b-a,"weighted_delta":.2*(b-a)}


def run(replay=False):
    require_all_five();plan=read(OUT/"plan.json");four.verify(plan["source_sha256"])
    assert four.sha(Path(__file__))==four.sha(OUT/"source.py")
    assert plan["required_five_fold_acceptance_sha256"]==four.sha(confirmation.OUT/"acceptance.json")
    assert plan["numpy"]==np.__version__ and plan["pandas"]==pd.__version__ and plan["lightgbm"]==lgb.__version__
    if replay:four.verify(read(OUT/"integrity.json")["files_sha256"])
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl");x=four.load_features("train","thermal")
    assert raw.timestamp.dt.year.eq(2017).all() and len(raw)==len(x) and raw.index.equals(x.index)
    assert list(x.columns)==plan["features"]
    fm=raw.timestamp.dt.month.between(4,9);vm=raw.timestamp.dt.month.between(1,3)
    fit,valid=raw.loc[fm].reset_index(drop=True),raw.loc[vm].reset_index(drop=True)
    xv=x.loc[vm].reset_index(drop=True);feb=valid.timestamp.dt.month.eq(2).to_numpy()
    assert not fit.id.isin(valid.id).any() and fit.id.is_unique and valid.id.is_unique
    newp,newq,newcomponent=predict_mass(True,fit,valid,xv,plan,feb)
    oldp,oldq,oldcomponent=predict_mass(False,fit,valid,xv,plan,feb)
    bp,bq,base,legacy_differences=predict_base(valid,xv,feb,plan)
    before=four.processed(.25*base+.75*oldcomponent);after=four.processed(.25*base+.75*newcomponent)
    # This check MUST precede reading validation y or evaluating Jan/March loss.
    np.testing.assert_array_equal(before[feb],np.load(WINTER/"baseline_fan.npy"))
    np.testing.assert_array_equal(after[feb],np.load(WINTER/"candidate_fan.npy"))
    feb_audit={"February_ids_new_and_old_mass_p_q_component_exact":True,
        "February_final_baseline_and_candidate_bitwise_exact":True,"legacy_head_max_absolute_differences":legacy_differences,
        "no_February_array_override":True,"plan_sha256":four.sha(OUT/"plan.json")}
    immutable(OUT/"february_replay_audit.json",feb_audit)
    y=valid.fan_energy.to_numpy(dtype=float)
    quarterly=score(y,before,after,np.ones(len(valid),dtype=bool))
    monthly={str(m):score(y,before,after,valid.timestamp.dt.month.eq(m).to_numpy()) for m in [1,2,3]}
    win=read(WINTER/"metrics.json")
    assert monthly["2"]["baseline_mae"]==win["baseline"]["overall"]["mae"]
    assert monthly["2"]["candidate_mae"]==win["candidate"]["overall"]["mae"]
    assert sum(m["observed_rows"] for m in monthly.values())==quarterly["observed_rows"]
    weighted=sum(m["fan_delta"]*m["observed_rows"] for m in monthly.values())/quarterly["observed_rows"]
    np.testing.assert_allclose(weighted,quarterly["fan_delta"],rtol=0,atol=1e-12)
    gates={"whole_quarter_fan_delta_lt0":quarterly["fan_delta"]<0,
        "each_Jan_Feb_Mar_delta_le0.01":all(m["fan_delta"]<=.01 for m in monthly.values())}
    metrics={"quarter":quarterly,"monthly":monthly,"gates":gates,"passed":all(gates.values()),
        "plan_sha256":four.sha(OUT/"plan.json"),"fit_ids_sha256":four.array_sha(fit.id.to_numpy()),
        "fit_labels_sha256":four.array_sha(fit.fan_energy.to_numpy()),"evaluation_ids_sha256":four.array_sha(valid.id.to_numpy()),
        "February_exact_replay_before_Q1_loss":True,"new_training_calls":0,"retrospective_not_independent_holdout":True,
        "baseline_uses_original_shared_April_count_legacy_base":True,"all_other_targets_unchanged":True}
    for name,arr in {"ids":valid.id.to_numpy(),"new_probability":newp,"new_quantiles":newq,"old_probability":oldp,"old_quantiles":oldq,
        "base_probability":bp,"base_quantiles":bq,"base":base,"baseline_fan":before,"candidate_fan":after}.items():immutable(OUT/f"{name}.npy",arr)
    immutable(OUT/"metrics.json",metrics)
    acceptance={"passed":all(gates.values()),"gates":gates,"five_fold_acceptance_sha256":four.sha(confirmation.OUT/"acceptance.json"),
        "Q1_metrics_sha256":four.sha(OUT/"metrics.json"),"February_replay_sha256":four.sha(OUT/"february_replay_audit.json"),
        "plan_sha256":four.sha(OUT/"plan.json"),"no_production_model_or_CSV_created":True,
        "next_action":"Eligible for separate production review; no automatic full fit or upload." if all(gates.values()) else "REJECT; no production."}
    immutable(OUT/"acceptance.json",acceptance);four.verify(plan["source_sha256"])
    names=["metrics.json","acceptance.json","february_replay_audit.json"]+[p.name for p in OUT.glob("*.npy")]
    immutable(OUT/"integrity.json",{"files_sha256":{str((OUT/n).relative_to(ROOT)):four.sha(OUT/n) for n in sorted(names)}})
    if replay:four.write_json(OUT/"replay_audit.json",{"all_arrays_metrics_acceptance_exact":True,"training_calls":0,"acceptance_sha256":four.sha(OUT/"acceptance.json")})
    print(json.dumps(metrics,indent=2),flush=True)


def selfcheck():
    good={"march":-.02,"may":-.01,"july":0.,"august":-.001,"winter":0.}
    assert all(acceptance_gates(good).values())
    assert not all(acceptance_gates(dict(good,winter=1e-12)).values())
    assert not all(acceptance_gates(dict(good,august=.010001)).values())
    y=np.array([0.,1.,np.nan,2.,5.]);a=np.zeros(5);b=np.ones(5)
    whole=score(y,a,b,np.ones(5,dtype=bool));m1=score(y,a,b,[1,1,0,0,0]);m2=score(y,a,b,[0,0,1,1,1])
    assert whole["observed_rows"]==4 and whole["missing_target_rows"]==1
    assert whole["fan_delta"]==(m1["fan_delta"]*2+m2["fan_delta"]*2)/4
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"ids.npy";immutable(p,np.array([10,20]))
        try:immutable(p,np.array([20,10]))
        except AssertionError:pass
        else:raise AssertionError("Row reordering accepted")
    print("PASS synthetic gates, strict winter, row-weighted finite-label coverage, changed-ID guard; no real arrays/inference/scoring.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only",action="store_true");group.add_argument("--selfcheck",action="store_true")
    group.add_argument("--run",action="store_true");group.add_argument("--replay",action="store_true")
    args=parser.parse_args()
    if args.prepare_only:prepare()
    elif args.selfcheck:selfcheck()
    else:run(replay=args.replay)
