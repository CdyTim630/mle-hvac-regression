"""A separately declared combined model; previous standalone rejections remain."""
from pathlib import Path
from datetime import datetime, timezone
import sys,json,hashlib,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.v10_fan_cdf_math import mix_median
OUT=ROOT/'experiments/results/optimization_v10/auxiliary_parity_combination'
AUX=ROOT/'experiments/results/optimization_v10/fan_auxiliary_mode'
PAR=ROOT/'experiments/results/optimization_v10/fan_half_hour'
POOL=ROOT/'experiments/results/optimization_v9/distribution_pool'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert json.loads(path.read_text())==obj,str(path)
    else:path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def paths(fold):
    if fold in ['april','september']:
        base=ROOT/'experiments/results/hurdle/base';four=ROOT/'experiments/results/optimization_v7/fan_four_mass/development'/fold
        return {'ids':four/'ids.npy','base_ids':base/f'{fold}_id.npy','base_probability':base/f'{fold}_fan_energy_probability.npy',
                'base_quantiles':base/f'{fold}_fan_energy_quantiles.npy','quantiles':four/'quantiles.npy',
                'auxiliary_ids':AUX/fold/'ids.npy','auxiliary':AUX/fold/'probability.npy',
                'parity_ids':PAR/'development'/fold/'ids.npy','parity':PAR/'development'/fold/'probability.npy',
                'parity_baseline':PAR/'development'/fold/'candidate.npy','S09_baseline':POOL/'development'/fold/'cdf75.npy'}
    old=json.loads((POOL/'confirmation/plan.json').read_text())['paths'][fold]
    result={k:ROOT/old[k] for k in ['ids','base_probability','base_quantiles','quantiles']}
    if 'base_ids' in old:result['base_ids']=ROOT/old['base_ids']
    result.update({'auxiliary_ids':AUX/'confirmation'/fold/'ids.npy','auxiliary':AUX/'confirmation'/fold/'probability.npy',
                   'parity_ids':PAR/'confirmation'/fold/'ids.npy','parity':PAR/'confirmation'/fold/'probability.npy',
                   'parity_baseline':PAR/'confirmation'/fold/'candidate.npy','S09_baseline':POOL/'confirmation'/fold/'candidate.npy'})
    return result


def prepare():
    assert json.loads((AUX/'selection.json').read_text())['passed']
    assert json.loads((AUX/'replay_audit.json').read_text())['passed']
    assert json.loads((AUX/'independent_development_audit.json').read_text())['passed']
    assert json.loads((PAR/'development/selection.json').read_text())['passed']
    assert json.loads((PAR/'predict_only_audit.json').read_text())['passed']
    assert json.loads((PAR/'independent_development_audit.json').read_text())['audit_passed']
    files=[Path(__file__),ROOT/'experiments/v10_fan_cdf_math.py',OUT/'hypothesis_plan.json',ROOT/'experiments/cache/train.pkl',
           AUX/'plan.json',AUX/'selection.json',AUX/'replay_audit.json',AUX/'independent_development_audit.json',
           PAR/'plan.json',PAR/'development/selection.json',PAR/'predict_only_audit.json',PAR/'independent_development_audit.json',
           POOL/'confirmation/plan.json']
    for f in ['april','september']:files+=list(paths(f).values())
    hypothesis=json.loads((OUT/'hypothesis_plan.json').read_text())
    for p,h in hypothesis['source_dependencies_sha256'].items():assert sha(ROOT/p)==h,p
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'hypothesis_sha256':sha(OUT/'hypothesis_plan.json'),
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))},
          'no_fit_or_inference':True,'modes':'development and optionalwinter only; no production or forward training in this runner.',
          'candidate_count':1,'auxiliary_CDF_weight':.25,'parent_CDF_weights':[.25,.75],
          'dev_gates':'Bothmonthsdeltas<=0vsbothS09andparity;meanweightedvsparity<=-.001.',
          'winter_gate':'Onlyafterdevpassandparitywinterpass;combinedfanMAE<=S10. Alwaysreportdeltaagainstparityalso.'}
    if (OUT/'execution_plan.json').exists():plan['declared_utc']=json.loads((OUT/'execution_plan.json').read_text())['declared_utc']
    save(OUT/'execution_plan.json',plan);print('COMBINATION_FROZEN',sha(OUT/'execution_plan.json'),flush=True)


def evaluate(fold,raw):
    sources=paths(fold);save(OUT/fold/'input_manifest.json',{'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources.values()}})
    arrays={k:np.load(p) for k,p in sources.items()};month={'april':4,'september':9,'winter':2}[fold]
    valid=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True);ids=valid.id.to_numpy()
    for k in ['ids','base_ids','auxiliary_ids','parity_ids']:
        if k in arrays:np.testing.assert_array_equal(ids,arrays[k])
    a=arrays;bp,bq,p,q,nn=[a[k] for k in ['base_probability','base_quantiles','parity','quantiles','auxiliary']]
    n=len(ids)
    for name,arr,shape in [('base_probability',bp,(n,)),('base_quantiles',bq,(n,3)),
                          ('parity',p,(n,4)),('quantiles',q,(n,5)),('auxiliary',nn,(n,121))]:
        assert arr.shape==shape and np.isfinite(arr).all(),name
    assert ((bp>=0)&(bp<=1)).all()
    for name,arr in [('parity',p),('auxiliary',nn)]:
        assert (arr>=0).all() and np.max(np.abs(arr.astype(float).sum(axis=1)-1))<=1e-5,name
    np.testing.assert_array_equal(np.rint(mix_median(bp,bq,p,q,nn,0)*4)/4,a['parity_baseline'])
    candidate=np.rint(mix_median(bp,bq,p,q,nn,.25)*4)/4
    for n,v in [('ids',ids),('candidate',candidate)]:
        path=OUT/fold/(n+'.npy')
        if path.exists():np.testing.assert_array_equal(np.load(path),v)
        else:np.save(path,v)
    y=valid.fan_energy.to_numpy(float);observed=np.isfinite(y);reports={}
    masks={'overall':observed,'cold_lt50':observed&valid.Outdoor_Temperature.lt(50).to_numpy(),
           'extreme_le30':observed&valid.Outdoor_Temperature.le(30).to_numpy(),'truth0':y==0,'truth5':y==5,'truth30':y==30}
    for name,mask in masks.items():
        if not mask.any():continue
        score={k:float(abs(y[mask]-v[mask]).mean()) for k,v in [('S09',a['S09_baseline']),('parity',a['parity_baseline']),('combined',candidate)]}
        reports[name]={'rows':int(mask.sum()),'mae':score,'delta_vs_S09':score['combined']-score['S09'],'delta_vs_parity':score['combined']-score['parity']}
    save(OUT/fold/'metrics.json',reports);print(fold,json.dumps(reports['overall']),flush=True)
    return reports


def verify_winter_inputs(raw):
    """Pin provenance before scoring and recompute the prerequisite from labels."""
    pw=PAR/'confirmation/winter';ow=AUX/'confirmation/winter'
    files=list(paths('winter').values())+[PAR/'confirmation/plan.json',pw/'integrity.json',
          pw/'metrics.json',pw/'models/classifier.json',pw/'models/classifier.txt',
          AUX/'confirmation/plan.json',AUX/'confirmation/acceptance.json',
          AUX/'confirmation/replay_audit.json',AUX/'confirmation/independent_audit.json',ow/'manifest.json',
          ow/'metrics.json',ow/'model.pt',ow/'preprocessing.npz',ow/'training_history.json',ow/'vocabulary.json']
    save(OUT/'winter_provenance.json',{'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}})
    for p,h in json.loads((pw/'integrity.json').read_text())['files_sha256'].items():assert sha(ROOT/p)==h,p
    for p,h in json.loads((ow/'manifest.json').read_text())['artifacts'].items():assert sha(ow/p)==h,p
    valid=raw.loc[raw.timestamp.dt.month.eq(2)].reset_index(drop=True)
    sources=paths('winter');ids=valid.id.to_numpy()
    for k in ['ids','base_ids','auxiliary_ids','parity_ids']:
        if k in sources:np.testing.assert_array_equal(ids,np.load(sources[k]))
    y=valid.fan_energy.to_numpy(float);observed=np.isfinite(y)
    base=np.load(sources['S09_baseline']);parity=np.load(sources['parity_baseline'])
    assert base.shape==parity.shape==(len(ids),) and np.isfinite(base).all() and np.isfinite(parity).all()
    bm=float(abs(y[observed]-base[observed]).mean());pm=float(abs(y[observed]-parity[observed]).mean())
    saved=json.loads((pw/'metrics.json').read_text())['overall']
    assert saved['rows']==int(observed.sum())
    np.testing.assert_allclose([bm,pm,pm-bm],[saved['baseline_mae'],saved['candidate_mae'],saved['fan_delta']],rtol=0,atol=1e-12)
    return pm-bm


def run(winter=False,replay=False):
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan=json.loads((OUT/'execution_plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    if winter:
        assert json.loads((OUT/'selection.json').read_text())['passed']
        if verify_winter_inputs(raw)>0:
            save(OUT/'winter_selection.json',{'passed':False,'reason':'Standalone parity winter necessarygatefailed; combination notscored.'});return
        result=evaluate('winter',raw)['overall']
        save(OUT/'winter_selection.json',{'passed':result['delta_vs_parity']<=0,'delta_vs_S09':result['delta_vs_S09'],
            'delta_vs_parity':result['delta_vs_parity'],'production_eligible':False,'additional_forward_and_Q1_required':True})
    else:
        reports={f:evaluate(f,raw)['overall'] for f in ['april','september']}
        ds=[r['delta_vs_parity'] for r in reports.values()];mean=.2*float(np.mean(ds))
        result={'passed':all(v['delta_vs_S09']<=0 and v['delta_vs_parity']<=0 for v in reports.values()) and mean<=-.001,
                'mean_weighted_delta_vs_parity':mean,'mean_weighted_delta_vs_S09':.2*float(np.mean([r['delta_vs_S09'] for r in reports.values()])),
                'production_eligible':False,'execution_plan_sha256':sha(OUT/'execution_plan.json')}
        save(OUT/'selection.json',result);print(json.dumps(result,indent=2),flush=True)
    if replay:save(OUT/('winter_replay.json' if winter else 'replay.json'),{'passed':True,'no_fit_or_model_import_or_inference':True,'arrays_and_metrics_exact':True})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','replay','winter','winter-replay']);a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:run(a.mode.startswith('winter'),'replay' in a.mode)
