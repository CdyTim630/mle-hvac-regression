"""Unchanged cooling-probability fan CDF, saved forward experts and same Q1.

No new expert fits or probability calibration. Freeze after original winter
gate and its independent audit; all comparisons use current best S11.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v10_cooling_gated_fan as m
from experiments import v10_confirm_neural_conditional_joint as legacy
import numpy as np
import pandas as pd
OUT=m.OUT/'confirmation'
ORDER=['march','may','july','august','Q1']
sha,save,array=m.sha,m.save,m.array


def read(path): return json.loads(Path(path).read_text())


def prepare():
    assert not (OUT/'plan.json').exists() and not list(OUT.glob('*/candidate.npy'))
    assert read(m.OUT/'selection.json')['passed'] and read(m.OUT/'winter_selection.json')['passed']
    review=read(OUT/'prefit_source_review.json')
    assert review['passed'] and review['source_sha256']==sha(__file__)
    sources=dict(read(m.OUT/'plan.json')['source_sha256'])
    sources.update(read(legacy.OUT/'plan.json')['source_sha256'])
    for p,h in sources.items(): assert sha(ROOT/p)==h,p
    files=[Path(__file__),Path(m.__file__),Path(legacy.__file__),OUT/'prefit_source_review.json',
        m.OUT/'plan.json',m.OUT/'selection.json',m.OUT/'winter_selection.json',legacy.OUT/'plan.json']
    for f in m.FOLDS:
        for p in [m.OUT/f/'replay.json',m.OUT/f'independent_{f}_audit.json']:
            assert read(p)['passed'];files.append(p)
        files += [m.OUT/f/n for n in ['metrics.json','ids.npy','candidate.npy','raw_candidate.npy','neural_weight.npy','baseline.npy']]
    components={f:legacy.component_paths(f) for f in ORDER}
    for f,paths in components.items():
        prior,table,energy,par=[ROOT/paths[k] for k in ['confidence_directory','table_directory','energy_directory','S10_directory']]
        nn=legacy.OUT/'neural'/f
        for p in [legacy.OUT/f/'replay.json',legacy.OUT/f'independent_{f}_audit.json',nn/'replay.json']:
            assert read(p)['passed'];files.append(p)
        files += [prior/n for n in ['ids.npy','candidate.npy','raw_candidate.npy','query_support.npy','query_weight.npy','segments.json']]
        files += [table/'tables.npz',table/'tables_manifest.json']
        files += [energy/f'{t}_{k}.npy' for t in ['cooling','heating'] for k in ['p','q']]
        files += [par/n for n in ['ids.npy','probability.npy']]
        files += [ROOT/p for p in paths['fan'].values()]
        files += [nn/'probability.npy',nn/'ids.npy']
        if f=='Q1':
            meta=read(nn/'provenance.json')
            assert meta['confirmation_plan_sha256']==sha(legacy.OUT/'plan.json')
            assert meta['probability_sha256']==sha(nn/'probability.npy')
            assert meta['artifacts']==read(legacy.OUT/'plan.json')['winter_neural_artifacts']
            files.append(nn/'provenance.json')
        else:
            meta=read(nn/'manifest.json')
            assert meta['contract']['confirmation_plan_sha256']==sha(legacy.OUT/'plan.json')
            files.append(nn/'manifest.json')
            for name,h in meta['artifacts'].items(): assert sha(nn/name)==h;files.append(nn/name)
    sources.update({str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))})
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
        'parent_plan_sha256':sha(m.OUT/'plan.json'),'formula':read(m.OUT/'plan.json')['formula'],
        'order':ORDER,'component_paths':components,
        'fixed_experts':'Reuse audited prefix native/NN/table/support components. Q1 uses same AprSep winter NN checkpoint, models and tables; original input probabilities unchanged.',
        'forward_gates':{'improved_ge':3,'mean_weighted_delta_lt':0.,'each_fan_delta_le':.01,'target_weight':.2},
        'Q1_gate':{'overall_fan_delta_lt':0.,'each_month_fan_delta_le':.01,'February_exact':True},
        'failure_policy':'Stop when a forward fold exceeds+.01 or3improvements become impossible; require3/4 andnegativeequalmonthmean beforeQ1. No coefficient, threshold, exponent, model or weight rescue.',
        'no_native_models_or_histogram_fit':True,'production_eligible':False,
        'adaptive_history':'Existing component errors, old joint and learnedgate failures known. Frozen new .25pC gate is unchanged; these repeatedly reused months are not untouched holdouts.',
        'versions':{'numpy':np.__version__,'pandas':pd.__version__},'source_sha256':sources}
    save(OUT/'plan.json',plan);print('CONFIRM_FROZEN',sha(OUT/'plan.json'),flush=True)


def scores(y,t,baseline,candidate):
    finite=np.isfinite(y);result={}
    for name,mask in {'overall':finite,'cold_lt50':finite&(t<50),'extreme_cold_le30':finite&(t<=30)}.items():
        if mask.any():
            a,b=[float(abs(y[mask]-p[mask]).mean()) for p in [baseline,candidate]]
            result[name]={'observed_rows':int(mask.sum()),'S11_mae':a,'candidate_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a)}
    return result


def select(fold,report):
    if fold!='Q1':
        done=ORDER[:ORDER.index(fold)+1]
        delta={f:read(OUT/f/'metrics.json')['overall']['fan_delta'] for f in done}
        improved=sum(v<0 for v in delta.values());possible=improved+4-len(done)
        failed=max(delta.values())>.01 or possible<3
        if failed or len(done)==4:
            mean=.2*float(np.mean(list(delta.values())))
            passed=not failed and len(done)==4 and improved>=3 and mean<0
            save(OUT/'forward_selection.json',{'passed':passed,'completed':done,'deltas':delta,
                'improved':improved,'maximum_possible_improved':possible,'mean_weighted_delta':mean})
            if not passed: save(OUT/'acceptance.json',{'production_eligible':False,'reason':'Necessary forward gates failed; noQ1/fullfit/CSV.'})
    else:
        passed=report['overall']['fan_delta']<0 and max(v['overall']['fan_delta'] for v in report['months'].values())<=.01
        save(OUT/'acceptance.json',{'confirmation_gates_passed':passed,'production_eligible':False,
            'reason':'Final replay/audit and separate full production review required.',
            'Q1_overall':report['overall'],'Q1_months':{k:v['overall'] for k,v in report['months'].items()}})


def run(fold,replay=False):
    assert not any(k in sys.modules for k in ['torch','lightgbm','catboost'])
    plan=read(OUT/'plan.json');assert plan['parent_plan_sha256']==sha(m.OUT/'plan.json')
    assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__}
    for p,h in plan['source_sha256'].items(): assert sha(ROOT/p)==h,p
    for f in ORDER[:ORDER.index(fold)]:
        assert read(OUT/f/'replay.json')['passed'] and read(OUT/f'independent_{f}_audit.json')['passed']
    if not replay: assert not (OUT/'acceptance.json').exists()
    if fold=='Q1': assert read(OUT/'forward_selection.json')['passed']
    def forbidden(*a,**k): raise AssertionError('No histogram fit in saved-expert confirmation')
    m.math.fit_tables=forbidden
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    use=raw.timestamp.dt.month.le(3) if fold=='Q1' else raw.timestamp.dt.month.eq(m.parent.FOLDS[fold])
    cov=raw.loc[use,m.parent.COVARIATES].reset_index(drop=True);ids=cov.id.to_numpy()
    paths=plan['component_paths'][fold]
    prior,table,ed,par=[ROOT/paths[k] for k in ['confidence_directory','table_directory','energy_directory','S10_directory']]
    nn=legacy.OUT/'neural'/fold
    for p in [prior/'ids.npy',nn/'ids.npy',par/'ids.npy']: np.testing.assert_array_equal(ids,np.load(p))
    with np.load(table/'tables.npz') as z: model={k:z[k].copy() for k in z.files}
    energy={t:tuple(np.load(ed/f'{t}_{k}.npy') for k in ['p','q']) for t in ['cooling','heating']}
    fan={k:np.load(ROOT/p) for k,p in paths['fan'].items()};fan['p']=np.load(par/'probability.npy')
    for k in ['ids','base_ids']:
        if k in fan: np.testing.assert_array_equal(ids,fan[k])
    support,weight=[np.load(prior/f'{k}.npy') for k in ['query_support','query_weight']]
    np.testing.assert_array_equal(weight,.5*support/(support+672))
    pn=np.load(nn/'probability.npy');nw=.25*energy['cooling'][0]
    baseline=np.load(prior/'candidate.npy')
    pred,segments=m.predict(cov,energy,fan,model,pn,weight)
    assert segments==read(prior/'segments.json')
    candidate=np.rint(pred*4)/4
    np.testing.assert_array_equal(pred[nw==0],np.load(prior/'raw_candidate.npy')[nw==0])
    values={'ids':ids,'raw_candidate':pred,'candidate':candidate,'baseline':baseline,'neural_weight':nw}
    if fold=='Q1':
        feb=cov.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(pn[feb],np.load(m.source.nn_dir('winter')/'probability.npy'))
        for k,v in values.items(): np.testing.assert_array_equal(v[feb],np.load(m.OUT/'winter'/f'{k}.npy'))
        for target in ['cooling','heating']:
            for k,v in zip(['p','q'],energy[target]): np.testing.assert_array_equal(v[feb],np.load(m.parent.OUT/'winter'/f'{target}_{k}.npy'))
        for k,v in [('query_support',support),('query_weight',weight)]: np.testing.assert_array_equal(v[feb],np.load(m.confidence.OUT/'winter'/f'{k}.npy'))
        save(OUT/fold/'February_identity.json',{'passed':True,'all_query_arrays_probability_and_support_exact':True,'same_winter_model_and_tables':True})
    d=OUT/fold
    if replay: assert (d/'candidate.npy').exists()
    for k,v in values.items(): array(d/f'{k}.npy',v)
    save(d/'segments.json',segments)
    y=raw.loc[use,'fan_energy'].to_numpy(float);t=raw.loc[use,'Outdoor_Temperature'].to_numpy(float)
    report=scores(y,t,baseline,candidate);report['changed_query_rows']=int((candidate!=baseline).sum())
    if fold=='Q1': report['months']={str(mo):scores(y[ix],t[ix],baseline[ix],candidate[ix]) for mo in [1,2,3] for ix in [cov.timestamp.dt.month.eq(mo).to_numpy()]}
    save(d/'metrics.json',report);select(fold,report)
    if replay: save(d/'replay.json',{'passed':True,'no_native_models_or_histogram_fit':True,'all_arrays_segments_metrics_exact':True,'February_exact':fold=='Q1'})
    print(fold,json.dumps(report['overall']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','replay'])
    p.add_argument('--fold',choices=ORDER,default='march');a=p.parse_args()
    if a.mode=='prepare': prepare()
    else: run(a.fold,a.mode=='replay')
