"""Fit-only oracle-temperature versus fixed thermal state mode descriptions.

No learned head, held-month error, probability tuning or candidate predictions.
Mode labels and true indoor values below are descriptive oracles, not features.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/indoor_to_energy_feasibility'

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def save(path,value):
 text=json.dumps(value,indent=2,allow_nan=False)+'\n'
 if path.exists():assert path.read_text()==text
 else:path.write_text(text)


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 sources=[ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',ROOT/'experiments/cache/thermal_features_train.pkl']
 plan={'source_sha256':sha(__file__),'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},
  'scope':'2017-04-01 <= timestamp < 2017-09-01, raw finite indoor/C/H/setpoints/weather only',
  'early':'April-June','late':'July-August','anchor':'cached fixed tau72 gain10 state, missing fallback setpoint midpoint then72',
  'controls':['household_id','exact cooling setpoint','exact heating setpoint','5-category schedule','floor(outdoor_F/5)','floor(anchor_F)'],
  'residual_sign_groups':{'low':'indoor-anchor <= -.5 F','high':'indoor-anchor >= +.5 F'},
  'required_rows_each_sign':32,'strong_rate_contrast_abs_threshold':.1,
  'predeclared_thermostat_indicators':{'cooling':'temperature > cool setpoint','heating':'temperature < heat setpoint'},
  'not_a_model_or_validation':True,'no_parameter_search':True,'no_september_Q1_test_labels_in_statistics':True}
 save(OUT/'plan.json',plan)
 cols=['id','timestamp','household_id','Schedule','Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature','indoor_temperature','cooling_energy','heating_energy']
 numeric=[c for c in cols if c not in ['id','timestamp','household_id','Schedule']]
 raw=pd.read_csv(sources[0],usecols=cols,dtype={**{c:'float32' for c in numeric},'household_id':'int16','id':'int64'})
 ts=pd.to_datetime(raw.timestamp,utc=True)
 scope=(ts>=pd.Timestamp('2017-04-01',tz='UTC'))&(ts<pd.Timestamp('2017-09-01',tz='UTC'))
 frame=raw.loc[scope].copy();frame['timestamp']=ts[scope]
 del raw,ts
 thermal=pd.read_pickle(sources[1])
 state=thermal.loc[frame.index,'thermal_tau72_gain10_state'].copy();del thermal
 midpoint=(frame.Indoor_CoolSetpoint+frame.Indoor_HeatSetpoint)/2
 frame['anchor']=state.where(state.notna(),midpoint).fillna(72)
 finite=np.isfinite(frame[numeric+['anchor']].to_numpy()).all(axis=1)
 frame=frame.loc[finite].copy()
 frame['residual']=frame.indoor_temperature-frame.anchor
 frame['cooling_on']=frame.cooling_energy>0;frame['heating_on']=frame.heating_energy>0
 frame['schedule_kind']=np.select([frame.Schedule.isna(),frame.Schedule.eq('Home'),frame.Schedule.eq('Sleep'),frame.Schedule.eq('Away')],['Missing','Home','Sleep','Away'],default='Custom')
 frame['weather_bin']=np.floor(frame.Outdoor_Temperature/5).astype(int)
 frame['anchor_bin']=np.floor(frame.anchor).astype(int)
 frame['sign']=np.select([frame.residual<=-.5,frame.residual>=.5],['low','high'],default='middle')
 frame['period']=np.where(frame.timestamp<pd.Timestamp('2017-07-01',tz='UTC'),'early','late')
 keys=['household_id','Indoor_CoolSetpoint','Indoor_HeatSetpoint','schedule_kind','weather_bin','anchor_bin']
 pieces={}
 for period,part in [('all',frame),('early',frame[frame.period.eq('early')]),('late',frame[frame.period.eq('late')])]:
  g=part[part.sign.ne('middle')].groupby(keys+['sign'],dropna=False).agg(n=('id','size'),cooling_rate=('cooling_on','mean'),heating_rate=('heating_on','mean')).unstack('sign')
  supported=g[('n','low')].ge(32)&g[('n','high')].ge(32);g=g.loc[supported].copy()
  z=pd.DataFrame(index=g.index)
  for k in ['n','cooling_rate','heating_rate']:
   for side in ['low','high']:z[f'{k}_{side}']=g[(k,side)]
  for target in ['cooling','heating']:z[f'{target}_high_minus_low']=z[f'{target}_rate_high']-z[f'{target}_rate_low']
  pieces[period]=z;z.to_csv(OUT/f'{period}_matched_contexts.csv')
 summaries={}
 for period,z in pieces.items():
  report={'contexts':len(z),'households':int(z.index.get_level_values(0).nunique()),'low_rows':int(z.n_low.sum()),'high_rows':int(z.n_high.sum())}
  for target in ['cooling','heating']:
   v=z[f'{target}_high_minus_low'];report[target]={'median_absolute_rate_difference':float(v.abs().median()),'weighted_signed_rate_difference':float(np.average(v,weights=z.n_low+z.n_high)),'contexts_absolute_difference_ge_01':int(v.abs().ge(.1).sum()),'positive_sign_contexts':int(v.gt(0).sum()),'negative_sign_contexts':int(v.lt(0).sum())}
  summaries[period]=report
 common=pieces['early'].index.intersection(pieces['late'].index);repeated={}
 for target in ['cooling','heating']:
  a=pieces['early'].loc[common,f'{target}_high_minus_low'];b=pieces['late'].loc[common,f'{target}_high_minus_low'];strong=a.abs().ge(.1)
  repeated[target]={'common_contexts':len(common),'common_households':int(common.get_level_values(0).nunique()),'nonzero_both_contexts':int((a.ne(0)&b.ne(0)).sum()),'same_sign_contexts':int((a*b>0).sum()),'early_abs_ge_01_contexts':int(strong.sum()),'early_strong_same_sign_later':int(((a*b>0)&strong).sum()),'early_strong_late_abs_ge_01_same_sign':int(((a*b>0)&strong&b.abs().ge(.1)).sum())}
 thresholds={}
 for target in ['cooling','heating']:
  y=frame[f'{target}_on'].to_numpy();thresholds[target]={}
  for name,col in [('oracle_true_indoor','indoor_temperature'),('fixed_thermal_anchor','anchor')]:
   pred=(frame[col]>frame.Indoor_CoolSetpoint if target=='cooling' else frame[col]<frame.Indoor_HeatSetpoint).to_numpy()
   tp=int((pred&y).sum());fp=int((pred&~y).sum());fn=int((~pred&y).sum());tn=int((~pred&~y).sum())
   thresholds[target][name]={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'disagreement_fraction':(fp+fn)/len(y),'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
 report={'plan_sha256':sha(OUT/'plan.json'),'scope':plan['scope'],'rows':len(frame),'households':int(frame.household_id.nunique()),
  'fit_ids_sha256':hashlib.sha256(frame.id.to_numpy().tobytes()).hexdigest(),'positive_modes':{'cooling':int(frame.cooling_on.sum()),'heating':int(frame.heating_on.sum())},
  'threshold_indicators_descriptive_not_predictions':thresholds,'matched_contexts':summaries,'cross_period_descriptions':repeated,
  'caveats':['True indoor is an oracle not available at query. These are not attainable gains or new model scores.','Same-interval HVAC changes indoor temperature; sign may reflect response/endogeneity rather than a causal thermostat rule.','Observed groups are serially dependent and coarse; no inferential significance or new holdout claim.','Early/late support especially for heating may be sparse. Original OOF indoor candidate and its gates are unchanged.']}
 save(OUT/'description.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
