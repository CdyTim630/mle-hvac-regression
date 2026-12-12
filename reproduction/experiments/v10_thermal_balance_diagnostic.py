"""Training-period descriptive diagnostic; no forecasting or held-label input."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/optimization_v10/thermal_balance_diagnostic'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {'scope': 'Descriptive April-August training-period only. No test, Q1, September or candidate validation scores. Observed prior indoor and HVAC labels are diagnostics, never deployable forecast inputs.',
            'hypothesis': 'Shared thermal energy balance might explain indoor dynamics more than thermostat gaps alone.',
            'fits': 'OLS descriptive per-household, dt = intercept + a*(outdoor-prior_indoor) + h*heating - c*cooling; compare HVAC same interval or previous interval.',
            'comparators': ['persistence dT=0', 'outdoor and intercept only', 'outdoor plus observed energy'],
            'restrictions': 'All source/destination timestamps within Apr1-Sep1, exact30min within same household, complete variables, at least672 pairs per household. No coefficient constraints; flags disclose nonphysical signs. Fit error is not validation or recursive forecast accuracy.',
            'source_sha256': sha(__file__), 'raw_cache_sha256': sha(ROOT/'experiments/cache/train.pkl')}
    p = OUT/'plan.json'
    assert not p.exists(), 'Single-use diagnostic, preserve prior outputs'
    plan['declared_utc'] = datetime.now(timezone.utc).isoformat()
    p.write_text(json.dumps(plan, indent=2)+'\n')
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    raw = raw.loc[raw.timestamp.dt.month.between(4, 8)].sort_values(['household_id','timestamp']).copy()
    prior = raw.groupby('household_id').shift(1)
    adjacent = (raw.timestamp-prior.timestamp).eq(pd.Timedelta(minutes=30))
    rows=[]
    for lag in [0,1]:
        energy = raw if lag == 0 else prior
        x = np.column_stack([np.ones(len(raw)), raw.Outdoor_Temperature-prior.indoor_temperature,
                             energy.heating_energy, -energy.cooling_energy]).astype(float)
        y = (raw.indoor_temperature-prior.indoor_temperature).to_numpy(float)
        good = adjacent.to_numpy() & np.isfinite(y) & np.isfinite(x).all(1)
        for hh in sorted(raw.household_id.unique()):
            use=good & raw.household_id.eq(hh).to_numpy()
            if use.sum()<672:
                continue
            xx,yy=x[use],y[use]
            simple=np.linalg.lstsq(xx[:,:2],yy,rcond=None)[0]
            coef=np.linalg.lstsq(xx,yy,rcond=None)[0]
            row={'household_id':int(hh),'energy_lag':lag,'pairs':int(use.sum()),
                 'heating_positive_pairs':int((xx[:,2]>0).sum()),'cooling_positive_pairs':int((xx[:,3]<0).sum()),
                 'persistence_mae':float(np.abs(yy).mean()),
                 'outdoor_only_mae':float(np.abs(yy-xx[:,:2]@simple).mean()),
                 'observed_energy_mae':float(np.abs(yy-xx@coef).mean()),
                 'explained_variance':float(1-np.mean((yy-xx@coef)**2)/max(np.var(yy),1e-12)),
                 'intercept':float(coef[0]),'outdoor_gain':float(coef[1]),'heating_gain':float(coef[2]),'cooling_gain':float(coef[3])}
            rows.append(row)
    frame=pd.DataFrame(rows); frame.to_csv(OUT/'households.csv',index=False)
    report={'plan_sha256':sha(p),'fit_error_only_not_validation':True,'by_energy_lag':{}}
    for lag,part in frame.groupby('energy_lag'):
        row={'households':len(part),'pairs':int(part.pairs.sum())}
        for col in ['persistence_mae','outdoor_only_mae','observed_energy_mae','explained_variance']:
            row[col]=float(np.average(part[col],weights=part.pairs))
        support=part.heating_positive_pairs.ge(48)&part.cooling_positive_pairs.ge(48)
        row['both_energy_supported_households']=int(support.sum())
        row['supported_hh_with_positive_gains']=int((support & part.outdoor_gain.gt(0)&part.heating_gain.gt(0)&part.cooling_gain.gt(0)).sum())
        row['coefficient_quantiles_all_hh']={c:part[c].quantile([.1,.5,.9]).tolist() for c in ['outdoor_gain','heating_gain','cooling_gain']}
        report['by_energy_lag'][str(lag)]=row
    report['artifacts']={'households.csv':sha(OUT/'households.csv')}
    (OUT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
