"""Compare target-wise blends on development folds, never on test labels.

Results are exploratory selections. Confirm their frozen recipe on additional
forward folds before using it for the final submission.
"""
from pathlib import Path
import sys
import json
import itertools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import train_hvac as core

FOLDS=["april","september"]


def collect():
    truth={}; base={}
    for fold in FOLDS:
        df=pd.read_csv(ROOT/f"artifacts/validation_{fold}.csv.gz")
        truth[fold]=df
        base[fold]=df[[f"pred_{t}" for t in core.TARGETS]].to_numpy()
    candidates={t:{"baseline":{f:base[f][:,j] for f in FOLDS}} for j,t in enumerate(core.TARGETS)}
    for family in ["global","feature_search"]:
        for folder in (ROOT/"experiments/results"/family).iterdir():
            if not folder.is_dir():continue
            for t in core.TARGETS:
                paths={f:folder/f"{f}_{t}.npy" for f in FOLDS}
                if all(p.exists() for p in paths.values()):
                    candidates[t][f"{family}/{folder.name}"]={f:np.load(p) for f,p in paths.items()}
    for folder in (ROOT/"experiments/results/hurdle").iterdir():
        metrics=folder/"metrics.json"
        if not metrics.exists():continue
        m=json.loads(metrics.read_text())
        for j,t in enumerate(core.TARGETS):
            if all(t in m.get(f,{}).get("details",{}) for f in FOLDS):
                candidates[t][f"hurdle/{folder.name}"]={f:np.load(folder/f"{f}_prediction.npy")[:,j] for f in FOLDS}
    for t, models in candidates.items():
        for name,preds in models.items():
            for f,pred in preds.items():
                assert pred.shape==(len(truth[f]),),(name,t,f,pred.shape)
                assert np.isfinite(pred).all(),(name,t,f)
    return truth,candidates


def main():
    truth, candidates=collect()
    out=ROOT/"experiments/results/blends";out.mkdir(exist_ok=True)
    all_rows=[]; selections={}
    for j,t in enumerate(core.TARGETS):
        ys={f:truth[f][t].to_numpy() for f in FOLDS}
        observed={f:np.isfinite(ys[f]) for f in FOLDS}
        limits=[0] if j==0 else ([0,1,2,3,4] if t=="fan_energy" else [0,.5,1,2,3])
        cap=30 if t=="fan_energy" else 60
        rows=[]
        names=list(candidates[t])
        for ia,a in enumerate(names):
            for b in names[ia:]:
                weights=[1.] if a==b else [.25,.5,.75]
                for w in weights:
                    ps={f:w*candidates[t][a][f]+(1-w)*candidates[t][b][f] for f in FOLDS}
                    for threshold in limits:
                        maes={}
                        for f in FOLDS:
                            pred=ps[f]
                            if j:
                                pred=np.clip(pred,0,cap)
                                pred=np.where(pred<threshold,0,pred)
                            maes[f]=float(np.mean(np.abs(ys[f][observed[f]]-pred[observed[f]])))
                        row=dict(target=t,a=a,b=b,weight_a=w,zero_threshold=threshold,
                                 **{f"mae_{f}":v for f,v in maes.items()},mean_mae=float(np.mean(list(maes.values()))))
                        rows.append(row)
        rows.sort(key=lambda r:r["mean_mae"])
        best=rows[0]
        # Local models are fit solely on the training period. For unavailable
        # household-targets preserve this NEW global blend (not old fallback).
        local_improvements=[]
        for alpha in [0,.1,.25,.5]:
            maes={}
            for f in FOLDS:
                pred=best["weight_a"]*candidates[t][best["a"]][f]+(1-best["weight_a"])*candidates[t][best["b"]][f]
                local=np.load(ROOT/f"experiments/results/per_household/fixed220/{f}_local.npy")[:,j]
                available=np.load(ROOT/f"experiments/results/per_household/fixed220/{f}_available.npy")[:,j]
                pred=pred+alpha*available*(local-pred)
                if j:
                    pred=np.clip(pred,0,cap)
                    pred=np.where(pred<best["zero_threshold"],0,pred)
                maes[f]=float(np.mean(np.abs(ys[f][observed[f]]-pred[observed[f]])))
            local_improvements.append(dict(best,local_weight=alpha,mean_mae=float(np.mean(list(maes.values()))),
                                            **{f"mae_{f}":v for f,v in maes.items()}))
        local_improvements.sort(key=lambda r:r["mean_mae"])
        selections[t]=local_improvements[0]
        all_rows.extend(rows)
        print(t,json.dumps(selections[t]),flush=True)
    pd.DataFrame(all_rows).to_csv(out/"pairwise_grid.csv",index=False)
    core.save_json(out/"development_selection.json",selections)
    for f in FOLDS:
        pred=np.zeros((len(truth[f]),4))
        for j,t in enumerate(core.TARGETS):
            s=selections[t]
            p=s["weight_a"]*candidates[t][s["a"]][f]+(1-s["weight_a"])*candidates[t][s["b"]][f]
            local=np.load(ROOT/f"experiments/results/per_household/fixed220/{f}_local.npy")[:,j]
            available=np.load(ROOT/f"experiments/results/per_household/fixed220/{f}_available.npy")[:,j]
            p=p+s["local_weight"]*available*(local-p)
            if j:
                p=np.clip(p,0,30 if j==3 else 60)
                p=np.where(p<s["zero_threshold"],0,p)
            pred[:,j]=p
        np.save(out/f"{f}_development_prediction.npy",pred)
        print(f,core.score(truth[f],pred))


if __name__=="__main__":main()
