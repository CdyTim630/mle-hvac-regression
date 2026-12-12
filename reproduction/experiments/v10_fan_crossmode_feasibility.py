"""Fit-only descriptive fan policy sharing across cooling/heating; no candidate."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/fan_crossmode_feasibility'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    rawpath=ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv'
    raw=pd.read_csv(rawpath,usecols=['id','timestamp','household_id','cooling_energy','heating_energy','fan_energy'])
    raw.timestamp=pd.to_datetime(raw.timestamp,utc=True)
    targets=['cooling_energy','heating_energy','fan_energy']
    fit=raw.loc[raw.timestamp.dt.month.between(4,9)&np.isfinite(raw[targets].to_numpy()).all(1)].copy()
    c,h,f=[fit[t].to_numpy() for t in targets]
    fit['mode']=(c>0).astype(int)+2*(h>0).astype(int)
    fit['bin']=np.searchsorted([5.,15.,25.,30.],np.minimum(c+h,30),side='right')
    for name,v in [('zero',f==0),('five',f==5),('thirty',f==30),('interior',(f>0)&(f<30)&(f!=5))]:fit[name]=v.astype(float)
    fit['residual']=f-np.minimum(c+h,30)
    groups=fit.groupby(['household_id','mode','bin']).agg(n=('id','size'),zero=('zero','mean'),five=('five','mean'),thirty=('thirty','mean'),interior=('interior','mean'),residual_median=('residual','median'))
    answer={'source_sha256':sha(__file__),'raw_csv_sha256':sha(rawpath),'scope':'Apr-Sep jointly finite C/H/F only; this is the existing winter-fit slice, no Q1 labels.',
            'fit_rows':len(fit),'fit_ids_sha256':hashlib.sha256(fit.id.to_numpy().tobytes()).hexdigest(),
            'no_candidate_predictions_training_or_validation_scores':True,'description_only_not_acceptance_evidence':True,'paired_support_threshold':32,'per_bin':{}}
    for b in range(5):
        rows=[]
        for hh in sorted(fit.household_id.unique()):
            if (hh,1,b) not in groups.index or (hh,2,b) not in groups.index:continue
            cold,warm=groups.loc[(hh,1,b)],groups.loc[(hh,2,b)]
            if min(cold.n,warm.n)<32:continue
            rows.append({'household_id':int(hh),'cooling_n':int(cold.n),'heating_n':int(warm.n),**{f'cooling_{k}':float(cold[k]) for k in ['zero','five','thirty','interior','residual_median']},**{f'heating_{k}':float(warm[k]) for k in ['zero','five','thirty','interior','residual_median']}})
        summary={'paired_households':len(rows),'rows':rows,'correlation':{}}
        if len(rows)>2:
            table=pd.DataFrame(rows)
            for k in ['zero','five','thirty','interior','residual_median']:
                x,y=table[f'cooling_{k}'],table[f'heating_{k}']
                summary['correlation'][k]=float(x.corr(y)) if x.std()>0 and y.std()>0 else None
        answer['per_bin'][str(b)]=summary
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'description.json';text=json.dumps(answer,indent=2,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    print(json.dumps({k:{n:v for n,v in d.items() if n!='rows'} for k,d in answer['per_bin'].items()},indent=2))

if __name__=='__main__':main()
