"""Fit-only empirical HVAC upper tails, descriptive rather than validation."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/energy_tail_feasibility'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def summarize(values):
    q=np.quantile(values,[.1,.3,.5,.7,.9,.99])
    return {'positive_rows':len(values),'quantiles':dict(zip(['.1','.3','.5','.7','.9','.99'],q.tolist())),
            'fraction_above30':float(np.mean(values>30)),
            'linear_cap60_tail_from_empirical_median':{'.7':float(q[2]+.4*(60-q[2])),'.9':float(q[2]+.8*(60-q[2]))}}

def main():
    p=ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv';raw=pd.read_csv(p,usecols=['id','timestamp','household_id','cooling_energy','heating_energy'])
    raw.timestamp=pd.to_datetime(raw.timestamp,utc=True);fit=raw.loc[raw.timestamp.dt.month.between(4,9)].copy()
    report={'scope':'Apr-Sep existing winter-fit rows only; no Q1 labels, candidate predictions or validation scores.',
            'source_sha256':sha(__file__),'raw_csv_sha256':sha(p),'minimum_household_positive_count':64,'targets':{},
            'interpretation':'The empirical unconditional tail does not establish conditional model calibration. This only motivates testing learned upper quantiles instead of assuming a straight line from q.5 to60.'}
    for target in ['cooling_energy','heating_energy']:
        positive=fit.loc[np.isfinite(fit[target])&fit[target].gt(0)]
        households={}
        for hh,g in positive.groupby('household_id'):
            if len(g)>=64:households[str(hh)]=summarize(g[target].to_numpy())
        report['targets'][target]={'overall':summarize(positive[target].to_numpy()),'households':households,
            'positive_fit_ids_sha256':hashlib.sha256(positive.id.to_numpy().tobytes()).hexdigest()}
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'description.json';text=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    print(json.dumps({k:v['overall'] for k,v in report['targets'].items()},indent=2))

if __name__=='__main__':main()
