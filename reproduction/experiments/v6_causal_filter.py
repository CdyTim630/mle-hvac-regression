"""Small predeclared causal postprocessing diagnostic; never fits target labels."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/optimization_v6/causal_filter"
COVARIATES = ["household_id", "timestamp", "Schedule", "Indoor_CoolSetpoint",
              "Indoor_HeatSetpoint", "Outdoor_Temperature"]
WEIGHTS = {"indoor_temperature": .4, "fan_energy": .2}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != serialized:
            raise ValueError(f"Refusing to overwrite different evidence: {path}")
    else:
        path.write_text(serialized)


def filtered(rows, prediction, weight, target):
    """One previous ORIGINAL prediction, same home, no future or target reads."""
    if not 0 <= weight <= 1:
        raise ValueError("Invalid weight")
    x = rows[COVARIATES].copy().reset_index(drop=True)
    x["timestamp"] = pd.to_datetime(x.timestamp, utc=True)
    if x.duplicated(["household_id", "timestamp"]).any():
        raise ValueError("Duplicate household timestamps")
    x["row"] = np.arange(len(x))
    x = x.sort_values(["household_id", "timestamp"], kind="stable")
    y = np.asarray(prediction, dtype=float)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("Invalid predictions")
    ordered = y[x.row.to_numpy()]
    previous = x.shift(1)
    gate = (x.household_id.eq(previous.household_id)
            & x.timestamp.sub(previous.timestamp).eq(pd.Timedelta(minutes=30)))
    for col in ["Schedule", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]:
        gate &= x[col].notna() & x[col].eq(previous[col])
    gate &= x.Outdoor_Temperature.sub(previous.Outdoor_Temperature).abs().le(3)
    use = gate.to_numpy()
    shifted = np.roll(ordered, 1)
    result = np.where(use, (1-weight)*ordered + weight*shifted, ordered)
    if target == "fan_energy":
        result = np.round(np.clip(result, 0, 30)/.25)*.25
    restored = np.empty_like(result)
    restored[x.row.to_numpy()] = result
    return restored, int(use.sum())


def selfcheck():
    rows = pd.DataFrame({"household_id": [1,1,1,2],
        "timestamp": pd.to_datetime(["2017-01-01 00:00", "2017-01-01 00:30", "2017-01-01 01:00", "2017-01-01 00:30"],utc=True),
        "Schedule": ["Home"]*4, "Indoor_CoolSetpoint": [75]*4,
        "Indoor_HeatSetpoint": [65]*4, "Outdoor_Temperature": [55]*4,
        "indoor_temperature": [999]*4})
    pred=np.array([10.,20.,30.,40.])
    a,_=filtered(rows,pred,.25,"indoor_temperature")
    np.testing.assert_array_equal(a,[10,17.5,27.5,40])
    order=[2,0,3,1]
    b,_=filtered(rows.iloc[order],pred[order],.25,"indoor_temperature")
    np.testing.assert_array_equal(b,a[order])
    changed=pred.copy(); changed[2]=999
    c,_=filtered(rows,changed,.25,"indoor_temperature")
    np.testing.assert_array_equal(c[:2],a[:2])
    rows.indoor_temperature=-999
    np.testing.assert_array_equal(filtered(rows,pred,.25,"indoor_temperature")[0],a)
    rows.loc[1,"Schedule"]="Away"
    np.testing.assert_array_equal(filtered(rows,pred,.25,"indoor_temperature")[0],pred)
    return {"causal":True,"target_independent":True,"arbitrary_order":True,
            "household_boundary":True,"schedule_reset":True}


def sources(fold,target):
    if fold in ["april","september"]:
        if target == "fan_energy":
            base=ROOT/"experiments/results/fan_three_mass"/fold
            return base/"id.npy",base/"replace_thermal_processed.npy",None
        base=ROOT/"experiments/results/neural"
        return base/"residual_mlp_long"/f"{fold}_ids.npy",base/f"{fold}_frozen_v3_development.npy",0
    if target == "indoor_temperature":
        if fold == "winter":
            base=ROOT/"optimized/winter_indoor"
            return base/"ids.npy",base/"blend_25pct_neural.npy",None
        base=ROOT/"optimized/frozen_v4"/fold
        return base/"ids.npy",base/"predictions.npy",0
    base=ROOT/"experiments/results/optimization_v5"
    new=fold in ["may","july"]
    base=base/("new_forward_three_mass" if new else "existing_folds_three_mass")/fold
    return base/"ids.npy",base/("candidate_fan_energy.npy" if new else "candidate_fan.npy"),None


def evaluate(raw,fold,target,weight):
    ids_path,pred_path,col=sources(fold,target)
    ids=np.load(ids_path); pred=np.load(pred_path)
    if col is not None: pred=pred[:,col]
    rows=raw.loc[ids].reset_index()
    np.testing.assert_array_equal(rows.id,ids)
    actual=rows[target].to_numpy(); valid=np.isfinite(actual)
    candidate,gated=filtered(rows,pred,weight,target)
    masks={"overall":valid,"cold_lt50":valid & rows.Outdoor_Temperature.lt(50).to_numpy(),
           "warm_ge80":valid & rows.Outdoor_Temperature.ge(80).to_numpy()}
    report={"fold":fold,"target":target,"previous_weight":weight,"gated_rows":gated,
            "input_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [ids_path,pred_path]},"slices":{}}
    for name,take in masks.items():
        if not take.any(): continue
        b=float(np.mean(np.abs(actual[take]-pred[take])))
        c=float(np.mean(np.abs(actual[take]-candidate[take])))
        report["slices"][name]={"rows":int(take.sum()),"baseline_mae":b,"candidate_mae":c,
                                  "weighted_delta":WEIGHTS[target]*(c-b)}
    return report,candidate,ids


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--confirm",action="store_true")
    args=parser.parse_args()
    plan_path=OUT/"plan.json"
    if not plan_path.exists():
        save(plan_path,{"declared_utc":datetime.now(timezone.utc).isoformat(),
            "hypothesis":"Suppress small point-prediction jitter in stable covariate regimes using only previous original prediction.",
            "targets":list(WEIGHTS),"variants_previous_weight":[.1,.25],
            "gate":"same home; consecutive30min; nonmissing unchanged Schedule and both setpoints; outdoor change <=3F",
            "development":["april","september"],"selection":"Each target: both development weighted deltas <=0 and mean < -0.0002; choose smallest mean, then smaller weight.",
            "confirmations":{"indoor_temperature":["march","august","winter"],"fan_energy":["march","may","july","august","winter"]},
            "acceptance":"mean forward weighted delta<0; each forward<=0.001; winter<=0.002. No retuning after confirmations.",
            "fitting":"none","baseline":"current three-mass fan + unchanged v4 indoor; development analogues on April/Sep",
            "selfcheck":selfcheck(),"source_sha256":sha(__file__)})
    plan=json.loads(plan_path.read_text());assert plan["source_sha256"]==sha(__file__)
    raw=pd.read_csv(ROOT/"ntu-115-1-ml-learning-tech-reg-game/train.csv",usecols=["id",*COVARIATES,*WEIGHTS]).set_index("id",verify_integrity=True)
    if not args.confirm:
        all_results={};selected={}
        for target in WEIGHTS:
            alternatives=[]
            for weight in [.1,.25]:
                metrics=[evaluate(raw,fold,target,weight)[0] for fold in ["april","september"]]
                all_results[f"{target}_{weight}"]=metrics
                deltas=[m["slices"]["overall"]["weighted_delta"] for m in metrics]
                if max(deltas)<=0 and np.mean(deltas)<-.0002:
                    alternatives.append((float(np.mean(deltas)),weight))
            if alternatives:
                mean,weight=min(alternatives);selected[target]={"weight":weight,"development_mean_weighted_delta":mean}
        save(OUT/"development.json",all_results)
        save(OUT/"selection.json",{"plan_sha256":sha(plan_path),"selected":selected,"status":"selected" if selected else "rejected"})
        print(json.dumps({"selected":selected,"development":all_results},indent=2))
    else:
        selection=json.loads((OUT/"selection.json").read_text());checks={}
        for target,config in selection["selected"].items():
            reports=[]
            for fold in plan["confirmations"][target]:
                metrics,pred,ids=evaluate(raw,fold,target,config["weight"])
                reports.append(metrics)
                folder=OUT/"confirmation"/target/fold;folder.mkdir(parents=True,exist_ok=True)
                np.save(folder/"predictions.npy",pred);np.save(folder/"ids.npy",ids);save(folder/"metrics.json",metrics)
            deltas={m["fold"]:m["slices"]["overall"]["weighted_delta"] for m in reports}
            forward=[v for k,v in deltas.items() if k!="winter"]
            checks[target]={"deltas":deltas,"accepted":bool(np.mean(forward)<0 and max(forward)<=.001 and deltas["winter"]<=.002)}
        save(OUT/"acceptance.json",{"selection_sha256":sha(OUT/"selection.json"),"checks":checks})
        print(json.dumps(checks,indent=2))


if __name__ == "__main__": main()
