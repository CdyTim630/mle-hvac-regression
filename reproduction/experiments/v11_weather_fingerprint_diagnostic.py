"""Covariate-only station/climate sharing diagnostic; no target column reads.

One fixed diagnostic: all supplied 2017 weather is permitted descriptive input.
No candidate, acceptance score, target profile, or model is produced here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v11/weather_fingerprint_feasibility'
COLS=['id','timestamp','household_id','Outdoor_Temperature','Outdoor_Humidity']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def dump(p,obj):
    txt=json.dumps(obj,indent=2,allow_nan=False)+'\n'
    if p.exists():assert p.read_text()==txt,p
    else:p.write_text(txt)

def prepare():
    assert not (OUT/'description.json').exists()
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__)]+[ROOT/'ntu-115-1-ml-learning-tech-reg-game'/f'{part}.csv' for part in ['train','test']]
    dump(OUT/'plan.json',{'scope':'Read only id,timestamp,household_id,Outdoor_Temperature,Outdoor_Humidity from supplied train/test. All2017 covariates are descriptive transductive context; no target columns parsed.',
        'candidate_predictions_training_scores':False,'fixed_descriptions':['Monthly per-household weather mean,std,quantiles10/50/90 and counts.','October common-time pairwise exact temperature+humidity agreement, at least1000commonfinite rows.','Graph edge requires exact agreement fraction>=.99; report components and pairwise RMS temperature.','OLS weather harmonic coefficients annual1/2 and daily1/2 plus intercept, fixed ridge1e-6; for description only, no targets.'],
        'limitations':['Shared climate need not imply shared HVAC equipment or fan policy.','Full2017weather contains suppliedfuturecovariates; this is not a causal deployment feature claim.','Different residence coverage may change harmonic estimates; October is complete across200HH.'],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}})

def run():
    plan=json.loads((OUT/'plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    parts=[pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game'/f'{part}.csv',usecols=COLS) for part in ['train','test']]
    raw=pd.concat(parts,ignore_index=True);raw.timestamp=pd.to_datetime(raw.timestamp,utc=True)
    assert raw.id.is_unique and raw[['household_id','timestamp']].duplicated().sum()==0
    raw['month']=raw.timestamp.dt.month
    monthly=raw.groupby(['household_id','month'])[['Outdoor_Temperature','Outdoor_Humidity']].agg(['count','mean','std','min','max'])
    monthly.columns=['_'.join(c) for c in monthly.columns]
    path=OUT/'monthly_covariates.csv';txt=monthly.to_csv(float_format='%.12g')
    if path.exists():assert path.read_text()==txt
    else:path.write_text(txt)
    oct_=raw.loc[raw.month.eq(10)]
    temp=oct_.pivot(index='timestamp',columns='household_id',values='Outdoor_Temperature')
    humid=oct_.pivot(index='timestamp',columns='household_id',values='Outdoor_Humidity').reindex_like(temp)
    vocab=temp.columns.to_numpy();t=temp.to_numpy();h=humid.to_numpy();pairs=[]
    root=np.arange(len(vocab))
    def find(i):
        while root[i]!=i:i=int(root[i])
        return i
    for i in range(len(vocab)):
        for j in range(i+1,len(vocab)):
            ok=np.isfinite(t[:,i])&np.isfinite(t[:,j])&np.isfinite(h[:,i])&np.isfinite(h[:,j])
            if ok.sum()<1000:continue
            exact=float(((t[ok,i]==t[ok,j])&(h[ok,i]==h[ok,j])).mean())
            delta=t[ok,i]-t[ok,j]
            pairs.append({'hh1':int(vocab[i]),'hh2':int(vocab[j]),'common_n':int(ok.sum()),'exact_weather_fraction':exact,'temperature_rms':float(np.sqrt(np.mean(delta**2))),'temperature_bias':float(delta.mean()),'temperature_correlation':float(np.corrcoef(t[ok,i],t[ok,j])[0,1])})
            if exact>=.99:root[find(j)]=find(i)
    components={}
    for i,hh in enumerate(vocab):components.setdefault(str(int(vocab[find(i)])),[]).append(int(hh))
    pairs=pd.DataFrame(pairs);pairpath=OUT/'october_pairs.csv';txt=pairs.to_csv(index=False,float_format='%.12g')
    if pairpath.exists():assert pairpath.read_text()==txt
    else:pairpath.write_text(txt)
    rows=[]
    for hh,g in raw.groupby('household_id',sort=True):
        seconds=(g.timestamp-pd.Timestamp('2017-01-01',tz='UTC')).dt.total_seconds().to_numpy()
        annual=seconds/(365*86400);daily=seconds/86400
        design=np.column_stack([np.ones(len(g)),*[f(2*np.pi*k*v) for v in [annual,daily] for k in [1,2] for f in [np.sin,np.cos]]])
        row={'household_id':int(hh),'rows':len(g),'months':int(g.month.nunique())}
        for c in ['Outdoor_Temperature','Outdoor_Humidity']:
            y=g[c].to_numpy();finite=np.isfinite(y);x=design[finite]
            beta=np.linalg.solve(x.T@x+1e-6*np.eye(9),x.T@y[finite])
            for k,v in enumerate(beta):row[f'{c}_harmonic_{k}']=float(v)
        rows.append(row)
    harmonicpath=OUT/'harmonic_covariates.csv';txt=pd.DataFrame(rows).to_csv(index=False,float_format='%.12g')
    if harmonicpath.exists():assert harmonicpath.read_text()==txt
    else:harmonicpath.write_text(txt)
    paircols=['exact_weather_fraction','temperature_rms','temperature_correlation']
    summary={'passed':True,'plan_sha256':sha(OUT/'plan.json'),'no_target_columns_parsed':True,'no_model_training_predictions_or_scores':True,
        'supplied_rows':len(raw),'households':len(vocab),'october_rows':len(oct_),'october_common_pair_count':len(pairs),
        'weather_components_at_99percent_exact':components,'component_sizes':sorted([len(v) for v in components.values()],reverse=True),
        'pairwise_quantiles':{c:{str(q):float(pairs[c].quantile(q)) for q in [0,.01,.1,.5,.9,.99,1]} for c in paircols},
        'large_shared_weather_components_do_not_prove_target_sharing':True,
        'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [path,pairpath,harmonicpath]}}
    dump(OUT/'description.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['weather_components_at_99percent_exact','artifacts_sha256']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);a=p.parse_args()
    prepare() if a.mode=='prepare' else run()
