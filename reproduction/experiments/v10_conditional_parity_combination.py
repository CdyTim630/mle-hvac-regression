"""Fixed .5 conditional mechanism + .5 S10 CDF, using saved parent models only."""
from pathlib import Path
from datetime import datetime, timezone
import sys, json, argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_fan_conditional as parent
OUT=ROOT/'experiments/results/optimization_v10/conditional_parity_combination'
PAR=ROOT/'experiments/results/optimization_v10/fan_half_hour'
sha,save,array=parent.sha,parent.save,parent.array
DEVELOPMENT=['april','september']

def parity_dir(fold):return PAR/('development' if fold in DEVELOPMENT else 'confirmation')/fold

def audit_path(fold):
    return parent.OUT/('independent_april_september_audit.json' if fold in DEVELOPMENT else f'independent_{fold}_audit.json')

def paths(fold):
    model=parent.OUT/('winter' if fold=='Q1' else fold)
    paths=[model/'tables.npz',model/'tables_manifest.json',audit_path(fold)]
    paths += [parent.OUT/fold/f'{n}.npy' for n in ['ids','candidate','raw_candidate','cooling_p','cooling_q','heating_p','heating_q']]
    paths += [parity_dir(fold)/f'{n}.npy' for n in ['ids','probability','candidate']]
    paths += [parity_dir(fold)/'integrity.json']
    paths += list(parent.fan_sources()[fold].values())
    paths += [parent.OUT/fold/'metrics.json',parent.OUT/fold/'segments.json']
    return sorted(set(paths))

def prepare():
    assert not list(OUT.glob('*/metrics.json')),'Freeze before combination scoring'
    hypothesis=json.loads((OUT/'hypothesis_plan.json').read_text())
    for p,h in hypothesis['source_dependencies_sha256'].items():assert sha(ROOT/p)==h,p
    assert json.loads((parent.OUT/'selection.json').read_text())['passed']
    assert json.loads((parent.OUT/'winter/metrics.json').read_text())['fan_delta']<=0
    assert json.loads((PAR/'confirmation/acceptance.json').read_text())['production_eligible']
    assert json.loads((PAR/'confirmation/predict_only_audit.json').read_text())['passed']
    assert json.loads((PAR/'confirmation/independent_audit.json').read_text())['audit_passed']
    files=[Path(__file__),OUT/'hypothesis_plan.json',Path(parent.__file__),Path(parent.math.__file__),
           parent.OUT/'plan.json',parent.OUT/'selection.json',PAR/'plan.json',PAR/'confirmation/plan.json',
           PAR/'confirmation/acceptance.json',PAR/'confirmation/predict_only_audit.json',PAR/'confirmation/independent_audit.json',
           ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/cache/train.pkl']
    for fold in DEVELOPMENT:files+=paths(fold)
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'hypothesis_sha256':sha(OUT/'hypothesis_plan.json'),
          'candidate_count':1,'no_fit':True,'candidate':'.5 unchanged mechanism CDF +.5 S10 CDF; exact existing integration and quarter rounding.',
          'parent_implementation':'Use existing predict with only four-state probability array replaced by S10. No monkeypatch of existing output paths or model parameters.',
          'gates':hypothesis['development_gate']+' '+hypothesis['confirmation_gate'],
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'execution_plan.json').exists():plan['declared_utc']=json.loads((OUT/'execution_plan.json').read_text())['declared_utc']
    save(OUT/'execution_plan.json',plan);print('FROZEN',sha(OUT/'execution_plan.json'),flush=True)

def score(y,t,before,candidate,conditional,s09):
    obs=np.isfinite(y);masks={'overall':obs,'cold_lt50':obs&(t<50),'extreme_le30':obs&(t<=30),
                            'truth0':y==0,'truth5':y==5,'truth30':y==30}
    out={}
    for name,mask in masks.items():
        if not mask.any():continue
        maes={k:float(np.abs(y[mask]-p[mask]).mean()) for k,p in [('S10',before),('combined',candidate),('conditional',conditional),('S09',s09)]}
        out[name]={'rows':int(mask.sum()),'mae':maes,'delta_vs_S10':maes['combined']-maes['S10'],
                   'delta_vs_conditional':maes['combined']-maes['conditional'],'delta_vs_S09':maes['combined']-maes['S09']}
    return out

def run(fold,replay=False):
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    if replay:
        for name in ['ids.npy','raw_candidate.npy','candidate.npy','baseline.npy','metrics.json','segments.json','input_manifest.json']:
            assert (OUT/fold/name).exists(),f'Replay requires an existing artifact: {name}'
    def forbidden(*a,**k):raise AssertionError('Combination may not fit models or histograms')
    parent.math.fit_tables=forbidden
    plan=json.loads((OUT/'execution_plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    # Validate transitive frozen inputs too: fan_sources reads its parent's plan.
    for p,h in json.loads((parent.OUT/'plan.json').read_text())['source_sha256'].items():assert sha(ROOT/p)==h,p
    if fold not in DEVELOPMENT:
        assert json.loads((OUT/'selection.json').read_text())['passed']
        assert json.loads((parent.OUT/'winter/metrics.json').read_text())['fan_delta']<=0
        if fold!='winter':assert json.loads((OUT/'winter/metrics.json').read_text())['overall']['delta_vs_S10']<=0
    if fold=='Q1':assert json.loads((OUT/'seasonal_selection.json').read_text())['passed']
    proof=json.loads(audit_path(fold).read_text());assert proof['passed'] and fold in proof['folds']
    for p,h in json.loads((parity_dir(fold)/'integrity.json').read_text())['files_sha256'].items():assert sha(ROOT/p)==h,p
    inputs=paths(fold)
    save(OUT/fold/'input_manifest.json',{'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs}})
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    vm=raw.timestamp.dt.month.le(3) if fold=='Q1' else raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    cov=raw.loc[vm,parent.COVARIATES].reset_index(drop=True);ids=cov.id.to_numpy()
    d=parent.OUT/fold;model_dir=parent.OUT/('winter' if fold=='Q1' else fold)
    for path in [d/'ids.npy',parity_dir(fold)/'ids.npy']:np.testing.assert_array_equal(ids,np.load(path))
    meta=json.loads((model_dir/'tables_manifest.json').read_text());assert sha(model_dir/'tables.npz')==meta['tables_sha256']
    with np.load(model_dir/'tables.npz') as z:model={k:z[k] for k in z.files}
    energy={t:tuple(np.load(d/f'{t}_{s}.npy') for s in ['p','q']) for t in ['cooling','heating']}
    fan={k:np.load(p) for k,p in parent.fan_sources()[fold].items()}
    np.testing.assert_array_equal(ids,fan['ids'])
    if 'base_ids' in fan:np.testing.assert_array_equal(ids,fan['base_ids'])
    # Exact old parent replay before the sole distribution substitution.
    old_raw,_=parent.predict(cov,energy,fan,model)
    np.testing.assert_array_equal(old_raw,np.load(d/'raw_candidate.npy'))
    np.testing.assert_array_equal(np.rint(old_raw*4)/4,np.load(d/'candidate.npy'))
    fan['p']=np.load(parity_dir(fold)/'probability.npy')
    assert fan['p'].shape==(len(ids),4) and np.isfinite(fan['p']).all() and (fan['p']>=0).all()
    np.testing.assert_allclose(fan['p'].sum(1),1.,rtol=0,atol=1e-12)
    baseline_raw=parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp','bq','p','q']])
    baseline=np.rint(baseline_raw*4)/4
    np.testing.assert_array_equal(baseline,np.load(parity_dir(fold)/'candidate.npy'))
    new_raw,segments=parent.predict(cov,energy,fan,model);candidate=np.rint(new_raw*4)/4
    if fold=='Q1':
        feb=cov.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(new_raw[feb],np.load(OUT/'winter/raw_candidate.npy'))
        np.testing.assert_array_equal(candidate[feb],np.load(OUT/'winter/candidate.npy'))
        assert meta['tables_sha256']==json.loads((parent.OUT/'winter/tables_manifest.json').read_text())['tables_sha256']
    for name,value in [('ids',ids),('raw_candidate',new_raw),('candidate',candidate),('baseline',baseline)]:array(OUT/fold/f'{name}.npy',value)
    save(OUT/fold/'segments.json',segments)
    # Held labels only after all prediction/provenance work.
    y=raw.loc[vm,'fan_energy'].to_numpy(float);t=raw.loc[vm,'Outdoor_Temperature'].to_numpy(float)
    report=score(y,t,baseline,candidate,np.load(d/'candidate.npy'),fan['baseline'])
    if fold=='Q1':
        report['months']={str(i):score(y[u],t[u],baseline[u],candidate[u],np.load(d/'candidate.npy')[u],fan['baseline'][u])['overall']
                          for i in [1,2,3] for u in [cov.timestamp.dt.month.eq(i).to_numpy()]}
    save(OUT/fold/'metrics.json',report);print(fold,json.dumps(report['overall']),flush=True)
    if all((OUT/f/'metrics.json').exists() for f in DEVELOPMENT):
        delta={f:json.loads((OUT/f/'metrics.json').read_text())['overall']['delta_vs_S10'] for f in DEVELOPMENT}
        mean=.2*float(np.mean(list(delta.values())))
        save(OUT/'selection.json',{'passed':all(d<=0 for d in delta.values()) and mean<=-.001,'deltas_vs_S10':delta,'mean_weighted_delta':mean})
    if fold=='winter' and report['overall']['delta_vs_S10']>0:
        save(OUT/'seasonal_selection.json',{'passed':False,'reason':'Winter necessary gate failed; no forward/Q1'})
    if all((OUT/f/'metrics.json').exists() for f in ['winter',*parent.FORWARD]):
        delta={f:json.loads((OUT/f/'metrics.json').read_text())['overall']['delta_vs_S10'] for f in ['winter',*parent.FORWARD]}
        dd=[delta[f] for f in parent.FORWARD]
        save(OUT/'seasonal_selection.json',{'passed':bool(delta['winter']<=0 and sum(d<0 for d in dd)>=3 and np.mean(dd)<0 and max(dd)<=.01),'deltas_vs_S10':delta})
    if fold=='Q1':save(OUT/'acceptance.json',{'production_eligible':report['overall']['delta_vs_S10']<0 and max(v['delta_vs_S10'] for v in report['months'].values())<=.01,
        'same_parent_winter_models_tables':True,'February_exact':True,'execution_plan_sha256':sha(OUT/'execution_plan.json')})
    if replay:save(OUT/fold/'replay.json',{'passed':True,'histogram_training_forbidden':True,'no_native_model_library_import':True,'arrays_and_metrics_exact':True})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);p.add_argument('--fold',choices=[*parent.FOLDS,'Q1'],default='april');p.add_argument('--replay',action='store_true');a=p.parse_args()
    prepare() if a.mode=='prepare' else run(a.fold,a.replay)
