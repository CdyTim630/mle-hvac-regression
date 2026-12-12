"""Produce/replay v9 CDF pooling from already audited saved test distributions.

No fitting, model loading, or new inference. Keep original v7 non-fan CSV bytes.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments import v9_distribution_pool as m

OUT=ROOT/'optimized/cdf_pool_candidate'
SOURCE=ROOT/'submission_v7_four_mass.csv'
OUTPUT=ROOT/'submission_v9_cdf_pool.csv'
BASE=ROOT/'optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base'
FOUR=ROOT/'optimized/four_mass_candidate/test'


def prepare():
    acceptance=json.loads((m.OUT/'confirmation/acceptance.json').read_text())
    assert acceptance['production_eligible'] is True
    files=[Path(__file__),ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/v9_confirm_distribution_pool.py',
           m.OUT/'plan.json',m.OUT/'selection.json',m.OUT/'confirmation/plan.json',m.OUT/'confirmation/acceptance.json',
           m.OUT/'confirmation/Q1/metrics.json',SOURCE,ROOT/'experiments/cache/test.pkl',
           ROOT/'optimized/four_mass_candidate/independent_full_audit.json',ROOT/'optimized/four_mass_candidate/production_plan.json']
    files += [BASE/(n+'.npy') for n in ['prediction_ids','predictions','probability','quantiles']]
    files += [FOUR/(n+'.npy') for n in ['prediction_ids','base','probability','quantiles','component','candidate_fan']]
    plan={'baseline_public':1.63132,'baseline_csv':str(SOURCE.relative_to(ROOT)),
          'candidate_csv':str(OUTPUT.relative_to(ROOT)), 'rule':'25% base CDF +75% four-state CDF; exact median; clip0..30 and round nearest.25',
          'array_only':True,'new_model_fits':0,'model_loading_or_inference':False,
          'source_sha256':{str(p.relative_to(ROOT)):m.sha(p) for p in files},
          'independent_method_checks':'w0/w1 recovery, atom cases and 10000 closed-form uniform+atom mixtures',
          'other_targets':'Original CSV field text preserved, ID order identical.',
          'limitation':'CDF base upper tail uses fixed linear extension; no test labels, Private unknown. Existing chronological/reused retrospective validation is not pristine.'}
    m.save(OUT/'production_plan.json',plan)
    print('Frozen production plan',m.sha(OUT/'production_plan.json'),flush=True)


def generate(replay=False):
    plan=json.loads((OUT/'production_plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert m.sha(ROOT/p)==h,p
    test=pd.read_pickle(ROOT/'experiments/cache/test.pkl')
    ids=test.id.to_numpy()
    assert len(ids)==883200 and len(np.unique(ids))==len(ids)
    np.testing.assert_array_equal(ids,np.load(BASE/'prediction_ids.npy'))
    np.testing.assert_array_equal(ids,np.load(FOUR/'prediction_ids.npy'))
    bp,bq=[np.load(BASE/(n+'.npy')) for n in ['probability','quantiles']]
    p,q=[np.load(FOUR/(n+'.npy')) for n in ['probability','quantiles']]
    base=np.load(BASE/'predictions.npy');component=m.four_mass_median(p,q)
    np.testing.assert_array_equal(base,m.mixture_median(bp,bq,[.1,.3,.5]))
    np.testing.assert_array_equal(base,np.load(FOUR/'base.npy'))
    np.testing.assert_array_equal(component,np.load(FOUR/'component.npy'))
    baseline=m.processed(.25*base+.75*component)
    np.testing.assert_array_equal(baseline,np.load(FOUR/'candidate_fan.npy'))
    frame=pd.read_csv(SOURCE,float_precision='round_trip')
    np.testing.assert_array_equal(ids,frame.id.to_numpy())
    np.testing.assert_array_equal(baseline,frame.fan_energy.to_numpy())
    fan=m.processed(m.pooled_median(bp,bq,p,q))
    target=OUT/'submission_replay.csv' if replay else OUTPUT
    if target.exists():raise FileExistsError(f'Refusing to overwrite {target}')
    with SOURCE.open() as source,target.open('w') as dest:
        header=source.readline()
        assert header.strip()=='id,indoor_temperature,cooling_energy,heating_energy,fan_energy'
        dest.write(header)
        rows=0
        for rows,line in enumerate(source,1):
            assert int(line.split(',',1)[0])==ids[rows-1]
            dest.write(line.rsplit(',',1)[0]+f',{fan[rows-1]:.2f}\n')
        assert rows==len(ids)
    check=pd.read_csv(target,float_precision='round_trip')
    np.testing.assert_array_equal(check.iloc[:,:4].to_numpy(),frame.iloc[:,:4].to_numpy())
    np.testing.assert_array_equal(check.fan_energy.to_numpy(),fan)
    assert np.isfinite(check.iloc[:,1:].to_numpy()).all() and (check.iloc[:,2:].to_numpy()>=0).all()
    with SOURCE.open() as a,target.open() as b:
        for left,right in zip(a,b): assert left.rsplit(',',1)[0]==right.rsplit(',',1)[0]
    report={'rows':len(ids),'csv_sha256':m.sha(target),'csv':str(target.relative_to(ROOT)),
            'production_plan_sha256':m.sha(OUT/'production_plan.json'),'array_only_no_training_or_model_inference':True,
            'ids_and_other_target_values_and_text_exact':True,'fan_quarter_grid':bool(np.equal(fan*4,np.rint(fan*4)).all()),
            'fan_range':[float(fan.min()),float(fan.max())],
            'changed_rows':int(np.count_nonzero(fan!=baseline)),'mean_absolute_prediction_change':float(np.mean(np.abs(fan-baseline))),
            'prediction_change_is_not_accuracy':True,'monthly':{}}
    for month in [10,11,12]:
        take=test.timestamp.dt.month.eq(month).to_numpy()
        report['monthly'][str(month)]={'baseline_mean':float(baseline[take].mean()),'candidate_mean':float(fan[take].mean()),'changed_rows':int(np.count_nonzero(fan[take]!=baseline[take]))}
    if replay:
        assert target.read_bytes()==OUTPUT.read_bytes()
        report['independent_process_csv_bytes_exact']=True
    else:np.save(OUT/'fan.npy',fan)
    m.save(OUT/('replay_audit.json' if replay else 'production_audit.json'),report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','generate','replay']);args=parser.parse_args()
    if args.mode=='prepare':prepare()
    else:generate(args.mode=='replay')
