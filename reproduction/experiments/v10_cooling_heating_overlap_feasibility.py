"""Read-only warm-period C/H overlap description; no model or candidate scores."""
from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/cooling_heating_overlap_feasibility'
p=ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv'
r=pd.read_csv(p,usecols=['timestamp','household_id','Schedule','Outdoor_Temperature','cooling_energy','heating_energy'],dtype={'cooling_energy':'float32','heating_energy':'float32','Outdoor_Temperature':'float32'})
t=pd.to_datetime(r.timestamp,utc=True)
r=r.loc[(t>=pd.Timestamp('2017-04-01',tz='UTC'))&(t<pd.Timestamp('2017-10-01',tz='UTC'))].copy()
r=r.loc[np.isfinite(r.cooling_energy)&np.isfinite(r.heating_energy)]
r['C']=r.cooling_energy>0;r['H']=r.heating_energy>0;r['both']=r.C&r.H
r['tempbin']=(r.Outdoor_Temperature//5).astype('Int64')
a=r.groupby(['household_id','Schedule','tempbin'],dropna=False).agg(n=('C','size'),c=('C','mean'),h=('H','mean'),both=('both','mean'))
a=a.loc[a.n>=96].copy();a['min_possible']=np.maximum(a.c+a.h-1,0);a['extra_overlap']=a.both-a.min_possible
report={'fit_scope':'2017-04-01 <= time < 2017-10-01, finite C/H; descriptive only, no model, predictions or held scores','n':len(r),'both_positive':int(r.both.sum()),'both_rate':float(r.both.mean()),'C_rate':float(r.C.mean()),'H_rate':float(r.H.mean()),'households_with_any_both':int(r.loc[r.both,'household_id'].nunique()),'contexts_n96':len(a),'context_weighted_extra_overlap':float(np.average(a.extra_overlap,weights=a.n)),'contexts_extra_overlap_gt_01':int((a.extra_overlap>.01).sum()),'contexts_extra_overlap_gt_05':int((a.extra_overlap>.05).sum()),'max_extra_overlap':float(a.extra_overlap.max()),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'raw_csv_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'limitations':['Coarsely conditioned descriptive rates, not validation of counter-rank predictions or all conditional dependence.','Threshold96 only describes supported groups; no new candidate or model selection.','No Q1 or test target rows included.']}
OUT.mkdir(parents=True,exist_ok=True);target=OUT/'description.json'
if target.exists():assert json.loads(target.read_text())==report
else:target.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
