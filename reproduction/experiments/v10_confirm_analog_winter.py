"""Necessary winter check for the frozen household-analog distribution."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,argparse,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_analog_fan as m
import numpy as np
import pandas as pd
import joblib
OUT=m.OUT/'confirmation'


def prepare():
    assert json.loads((m.OUT/'selection.json').read_text())['passed']
    assert json.loads((m.OUT/'replay_audit.json').read_text())['passed']
    audit=json.loads((m.OUT/'independent_development_audit.json').read_text())
    assert audit['passed']
    controls=json.loads((m.POOL/'confirmation/plan.json').read_text())['paths']['winter']
    paths=[Path(__file__),Path(m.__file__),ROOT/'experiments/v10_fan_cdf_math.py',m.OUT/'plan.json',m.OUT/'selection.json',
           m.OUT/'replay_audit.json',m.OUT/'independent_development_audit.json',m.POOL/'confirmation/plan.json',m.POOL/'confirmation/winter/candidate.npy']
    paths += [ROOT/p for p in controls.values()]
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'hypothesis':'Same128neighbor/config/25%CDF mixture generalizes fromApr-Sep fitting labels toFebruary.',
          'fit_months':[4,5,6,7,8,9],'evaluate_month':2,'original_spec_sha256':m.sha(m.OUT/'plan.json'),'controls':controls,
          'gate_fan_delta_le':0.,'failure_policy':'Necessary winter gate failure stops; no newK/metric/globalfallback/weight rescue.',
          'if_pass':'Separate fixed MarchMayJulyAugust forward and same-winter-Q1 checks stillrequired; meanforward<0,>=3improved,each<=+.01,Q1<0,eachmonth<=+.01.',
          'no_production_in_this_runner':True,'reused_retrospective_not_fresh_holdout':True,
          'source_sha256':{str(p.relative_to(ROOT)):m.sha(p) for p in sorted(set(paths))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=json.loads((OUT/'plan.json').read_text())['declared_utc']
    m.save(OUT/'plan.json',plan);print('ANALOG_WINTER_FROZEN',m.sha(OUT/'plan.json'),flush=True)


def run(replay=False):
    spec=json.loads((m.OUT/'plan.json').read_text());plan=json.loads((OUT/'plan.json').read_text())
    for mapping in [spec['source_sha256'],plan['source_sha256']]:
        for p,h in mapping.items():assert m.sha(ROOT/p)==h,p
    if replay:
        def forbidden(*a,**k):raise RuntimeError('Index fitting forbidden during winterreplay')
        m.NearestNeighbors.fit=forbidden
    raw=pd.read_pickle(m.CACHE/'train.pkl');x=m.features(raw)
    fm=raw.timestamp.dt.month.isin(plan['fit_months']).to_numpy();vm=raw.timestamp.dt.month.eq(2).to_numpy()
    valid=raw.loc[vm].reset_index(drop=True);xv=x.loc[vm].reset_index(drop=True);directory=OUT/'winter';directory.mkdir(parents=True,exist_ok=True)
    arrays={k:np.load(ROOT/p) for k,p in plan['controls'].items()}
    for key in ['ids','base_ids']:
        if key in arrays:np.testing.assert_array_equal(valid.id,arrays[key])
    model=directory/'model.joblib';started=time.monotonic()
    if not replay:
        assert not model.exists();bundle=m.build_bundle(raw,x,fm);joblib.dump(bundle,model,compress=3)
        first=m.predict(bundle,xv,valid[['household_id','Schedule']])
        m.save(directory/'manifest.json',{'model_sha256':m.sha(model),'plan_sha256':m.sha(OUT/'plan.json'),
            'fit_all_ids_sha256':bundle['fit_all_ids_sha256'],'fit_observed_ids_sha256':bundle['fit_observed_ids_sha256'],
            'fit_observed_labels_sha256':bundle['fit_observed_labels_sha256'],'design_sha256':bundle['design_sha256'],
            'validation_ids_sha256':m.ah(valid.id.to_numpy()),'local_index_count':len(bundle['indexes'])-1})
    assert m.sha(model)==json.loads((directory/'manifest.json').read_text())['model_sha256']
    bundle=joblib.load(model);prob,neighbors=m.predict(bundle,xv,valid[['household_id','Schedule']])
    if not replay:
        for a,b in zip(first,[prob,neighbors]):np.testing.assert_array_equal(a,b)
    bp,bq,p,q=[arrays[k] for k in ['base_probability','base_quantiles','probability','quantiles']]
    base=np.load(m.POOL/'confirmation/winter/candidate.npy')
    np.testing.assert_array_equal(np.rint(m.mix_median(bp,bq,p,q,prob,0)*4)/4,base)
    candidate=np.rint(m.mix_median(bp,bq,p,q,prob,m.CONFIG['mixture_weight'])*4)/4
    for n,a in [('ids',valid.id.to_numpy()),('probability',prob),('neighbor_train_positions',neighbors),('baseline',base),('candidate',candidate)]:m.array(directory/(n+'.npy'),a)
    y=valid.fan_energy.to_numpy(float);obs=np.isfinite(y);reports={}
    masks={'overall':obs,'cold_lt50':obs&valid.Outdoor_Temperature.lt(50).to_numpy(),'extreme_le30':obs&valid.Outdoor_Temperature.le(30).to_numpy(),
           'truth0':y==0,'truth5':y==5,'truth30':y==30}
    for name,use in masks.items():
        if not use.any():continue
        a,b=[float(abs(y[use]-v[use]).mean()) for v in [base,candidate]]
        reports[name]={'rows':int(use.sum()),'baseline_mae':a,'candidate_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a)}
    m.save(directory/'metrics.json',reports)
    result={'passed':reports['overall']['fan_delta']<=0,'fan_delta':reports['overall']['fan_delta'],'production_eligible':False,
            'forward_and_Q1_not_run':True,'plan_sha256':m.sha(OUT/'plan.json')}
    m.save(OUT/'selection.json',result)
    if replay:m.save(OUT/'replay_audit.json',{'passed':True,'index_fit_forbidden':True,'model_neighbors_probability_prediction_metrics_exact':True})
    else:m.save(directory/'timing.json',{'seconds':time.monotonic()-started})
    print(json.dumps({'metrics':reports,'selection':result},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','replay']);a=p.parse_args()
    prepare() if a.mode=='prepare' else run(a.mode=='replay')
