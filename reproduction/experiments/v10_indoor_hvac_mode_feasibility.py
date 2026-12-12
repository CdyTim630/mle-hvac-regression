"""Fit-only descriptive mode/temperature association; no candidate or model fit."""
from pathlib import Path
import hashlib
import json
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[k] = '1'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/optimization_v10/indoor_hvac_mode_feasibility'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    csv = ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv'
    thermal = ROOT/'experiments/cache/thermal_features_train.pkl'
    raw = pd.read_csv(csv, usecols=['id','timestamp','household_id','Schedule',
        'Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature',
        'indoor_temperature','cooling_energy','heating_energy'])
    month = pd.to_datetime(raw.timestamp, utc=True).dt.month
    # Scope is applied before any target/statistical analysis. No Q1/Sep/test.
    d = raw.loc[month.between(4,8)].copy()
    anchor = pd.read_pickle(thermal)['thermal_tau72_gain10_state']
    d['anchor'] = anchor.loc[d.index].to_numpy(float)
    columns = ['Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature',
        'indoor_temperature','cooling_energy','heating_energy','anchor']
    d = d.loc[np.isfinite(d[columns].to_numpy()).all(1)].copy()
    d['residual'] = d.indoor_temperature - d.anchor
    d['mode'] = d.cooling_energy.gt(0).astype(int)+2*d.heating_energy.gt(0).astype(int)
    d['period'] = np.where(month.loc[d.index].le(6), 'AprJun', 'JulAug')
    schedule = d.Schedule.fillna('missing')
    d['kind'] = schedule.where(schedule.isin(['Home','Sleep','Away','missing']), 'custom')
    d['outdoor_bin'] = np.floor(d.Outdoor_Temperature/5).astype(int)
    d['anchor_bin'] = np.floor(d.anchor).astype(int)
    keys = ['household_id','Indoor_CoolSetpoint','Indoor_HeatSetpoint','kind','outdoor_bin','anchor_bin']
    grouped = d.groupby(keys+['period','mode'],observed=True).residual.agg(['size','median'])
    pairs = []
    for active in [1,2]:
        idle = grouped.xs(0, level='mode').rename(columns={'size':'idle_n','median':'idle_median'})
        relevant = grouped.xs(active, level='mode').rename(columns={'size':'active_n','median':'active_median'})
        joined = idle.join(relevant, how='inner')
        joined = joined.loc[(joined.idle_n>=32)&(joined.active_n>=32)].reset_index()
        joined['active_mode'] = active
        joined['median_difference'] = joined.active_median-joined.idle_median
        pairs.append(joined)
    pairs = pd.concat(pairs,ignore_index=True)
    summaries = {}
    for active, title in [(1,'cool_vs_idle'),(2,'heat_vs_idle')]:
        rows = pairs.loc[pairs.active_mode.eq(active)]
        a = rows.loc[rows.period.eq('AprJun')].set_index(keys)
        b = rows.loc[rows.period.eq('JulAug')].set_index(keys)
        matched = a[['median_difference']].join(b[['median_difference']],lsuffix='_early',rsuffix='_late',how='inner')
        strong = matched.loc[matched.median_difference_early.abs().ge(.5)]
        summaries[title] = {'period_contexts':len(rows),'households':int(rows.household_id.nunique()),
            'absolute_median_difference_quantiles':rows.median_difference.abs().quantile([.25,.5,.75,.9]).to_dict(),
            'contexts_abs_difference_ge_half_degree':int(rows.median_difference.abs().ge(.5).sum()),
            'contexts_abs_difference_ge_one_degree':int(rows.median_difference.abs().ge(1).sum()),
            'matched_contexts_both_periods':len(matched),
            'same_direction_both_periods':int((matched.median_difference_early*matched.median_difference_late>0).sum()),
            'early_strong_matched_contexts':len(strong),
            'early_strong_same_direction':int((strong.median_difference_early*strong.median_difference_late>0).sum()),
            'matched_households':int(matched.index.get_level_values('household_id').nunique())}
    aggregate = d.groupby(['period','mode'],observed=True).residual.agg(['size','median',lambda a:a.abs().median()])
    aggregate.columns=['rows','median_thermal_residual','median_absolute_thermal_residual']
    result={'scope':'Only raw training April-August; AprJun vs JulAug descriptive association. No new candidate prediction/score, model fit, heldmonth or test labels.',
        'matching':'Same household, exact cool/heat setpoints, 5-kind Schedule, 5F outdoor bin and 1F fixed thermal-anchor bin; at least32 idle and32 active rows in each period/context.',
        'rows':len(d),'households':int(d.household_id.nunique()),'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),csv,thermal]},
        'mode_definitions':{'0':'idle','1':'cool only','2':'heat only','3':'both'},
        'mode_counts':{str(k):int(v) for k,v in d['mode'].value_counts().sort_index().items()},
        'matched_associations':summaries,'aggregate':aggregate.reset_index().to_dict(orient='records'),
        'limitations':['Measured mode is a training label; these numbers do not establish its out-of-sample predictability or a reachable indoor MAE improvement.',
            'Thermostat operation responds to temperature, so associations are not causal effects.',
            'Rows are serially dependent; counts are support descriptions, not independent sample sizes.',
            'Strong existing trees and shared multi-target MLP already use all exogenous inputs; stacking may add no information beyond learned representations.']}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'description.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    pairs.to_csv(OUT/'matched_contexts.csv',index=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
