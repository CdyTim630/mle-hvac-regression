"""Produce/replay confirmed support-weighted conditional fan CDF, NumPy only.

The only new full-train fit is the fixed histogram hierarchy. All original
energy marginal and S10 fan model arrays are immutable, label-free test inputs.
"""
from pathlib import Path
from datetime import datetime,timezone
from itertools import zip_longest
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_conditional_confidence as m
import numpy as np
import pandas as pd
parent,math=m.parent,m.math
OUT=ROOT/'optimized/conditional_confidence_candidate'
SOURCE=ROOT/'submission_v10_half_hour.csv'
OUTPUT=ROOT/'submission_v10_conditional_confidence.csv'
S10=ROOT/'optimized/half_hour_candidate'
CONFIRM=m.OUT/'confirmation'
CACHE=ROOT/'experiments/cache'
sha,ah,save,array=m.sha,m.ahash,m.save,m.array

def read(path):return json.loads(Path(path).read_text())
def rawhash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def energy_dirs():
    base=ROOT/'optimized/frozen_v4/test/models'
    return {'cooling':base/'cooling_energy/cooling_energy__hurdle_thermal',
            'heating':base/'heating_energy/heating_energy__hurdle_thermal_noannual'}

def fan_paths():
    base=ROOT/'optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base'
    four=ROOT/'optimized/four_mass_candidate/test'
    return {'ids':S10/'ids.npy','p':S10/'probability.npy','baseline':S10/'fan.npy',
            'base_ids':base/'prediction_ids.npy','bp':base/'probability.npy','bq':base/'quantiles.npy',
            'q_ids':four/'prediction_ids.npy','q':four/'quantiles.npy'}

def proofs():
    files=[m.OUT/'plan.json',m.OUT/'selection.json',m.OUT/'initial_acceptance.json',m.OUT/'contract_supplement.json',
           CONFIRM/'plan.json',CONFIRM/'forward_selection.json',CONFIRM/'acceptance.json']
    assert read(m.OUT/'initial_acceptance.json')['initial_gates_passed']
    assert read(m.OUT/'contract_supplement.json')['passed']
    assert read(CONFIRM/'forward_selection.json')['passed'] and read(CONFIRM/'acceptance.json')['production_eligible']
    for fold in ['april','september','winter','march','may','july','august','Q1']:
        folder=m.OUT if fold in ['april','september','winter','march'] else CONFIRM
        replay=folder/fold/'replay.json';audit=folder/f'independent_{fold}_audit.json'
        proof=read(audit)
        assert read(replay)['passed'] and proof['passed'],fold
        if fold in ['may','july','august','Q1']:
            assert proof['plan_sha256']==sha(CONFIRM/'plan.json')
            assert proof['audited_artifact_sha256']
            for p,h in proof['audited_artifact_sha256'].items():
                assert sha(ROOT/p)==h,p
                files.append(ROOT/p)
        files += [replay,audit,folder/fold/'metrics.json']
    assert read(S10/'independent_audit.json')['audit_passed']
    assert read(S10/'replay_audit.json')['replay_passed']
    for p,h in read(S10/'integrity.json')['files_sha256'].items():
        assert sha(ROOT/p)==h,p
        files.append(ROOT/p)
    return files+[S10/n for n in ['production_plan.json','production_audit.json','replay_audit.json','independent_audit.json','integrity.json']]

def controls(train,test):
    ids=test.id.to_numpy();energy={};specs=read(parent.OUT/'plan.json')['energy_specs']
    for target,directory in energy_dirs().items():
        manifest=read(directory/'manifest.json');assert manifest['spec']==specs[target]
        for path,digest in manifest['feature_signature'].items():assert sha(ROOT/path)==digest,path
        assert manifest['fit_ids_sha256']==rawhash(train.id.to_numpy())
        assert manifest['fit_labels_sha256']==rawhash(train[specs[target]['target']].to_numpy())
        np.testing.assert_array_equal(ids,np.load(directory/'prediction_ids.npy'))
        p=np.load(directory/'probability.npy');q=np.load(directory/'quantiles.npy')
        assert p.shape==(len(ids),) and q.shape==(len(ids),3) and np.isfinite(p).all() and np.isfinite(q).all()
        assert ((p>=0)&(p<=1)).all();energy[target]=(p,q)
    fan={k:np.load(p) for k,p in fan_paths().items()}
    for name in ['ids','base_ids','q_ids']:np.testing.assert_array_equal(ids,fan[name])
    assert fan['p'].shape==(len(ids),4) and fan['q'].shape==(len(ids),5)
    assert fan['bp'].shape==(len(ids),) and fan['bq'].shape==(len(ids),3)
    assert all(np.isfinite(v).all() for v in fan.values())
    assert ((fan['p']>=0)&(fan['p']<=1)).all() and ((fan['bp']>=0)&(fan['bp']<=1)).all()
    np.testing.assert_allclose(fan['p'].sum(1),1,rtol=0,atol=1e-12)
    rawbaseline=parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp','bq','p','q']])
    np.testing.assert_array_equal(np.rint(rawbaseline*4)/4,fan['baseline'])
    frame=pd.read_csv(SOURCE,float_precision='round_trip')
    assert list(frame.columns)==['id','indoor_temperature','cooling_energy','heating_energy','fan_energy']
    np.testing.assert_array_equal(frame.id.to_numpy(),ids);np.testing.assert_array_equal(frame.fan_energy.to_numpy(),fan['baseline'])
    assert np.isfinite(frame.iloc[:,1:].to_numpy()).all() and (frame.iloc[:,2:].to_numpy()>=0).all()
    return energy,fan,frame,rawbaseline

def data():
    train=pd.read_pickle(CACHE/'train.pkl');test=pd.read_pickle(CACHE/'test.pkl')
    assert len(train)==1315200 and len(test)==883200 and train.id.is_unique and test.id.is_unique
    assert not np.isin(train.id.to_numpy(),test.id.to_numpy()).any()
    assert set(train.timestamp.dt.month.unique())==set(range(1,10)) and set(test.timestamp.dt.month.unique())=={10,11,12}
    assert not any(t in test for t in ['indoor_temperature',*parent.TARGETS])
    fit=train[parent.COVARIATES+parent.TARGETS].copy()
    fit=fit.loc[np.isfinite(fit[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    return train,test,fit

def prepare():
    assert not OUTPUT.exists() and not (OUT/'tables.npz').exists()
    sources=proofs();train,test,fit=data();energy,fan,frame,rawbaseline=controls(train,test)
    assert sha(SOURCE)=='818ab8ac744145f3a4b547b63b0c1bffdb321fc02868eb0059b795bec9662888'
    counts,support,weight=m.support_weights(fit,test[parent.COVARIATES])
    sources += [Path(__file__),Path(m.__file__),Path(parent.__file__),Path(math.__file__),ROOT/'experiments/v9_distribution_pool.py',parent.OUT/'plan.json',SOURCE,CACHE/'train.pkl',CACHE/'test.pkl']
    sources += [OUT/'audit_saved.py',parent.OUT/'audit_saved.py',ROOT/'train_optimized.py']
    sources += [ROOT/'ntu-115-1-ml-learning-tech-reg-game'/f for f in ['train.csv','test.csv','sample_submission.csv']]
    sources += list(fan_paths().values())
    for directory in energy_dirs().values():
        sources += [directory/n for n in ['manifest.json','prediction_ids.npy','probability.npy','quantiles.npy','classifier.txt','q0.1.txt','q0.3.txt','q0.5.txt']]
        sources += [ROOT/p for p in read(directory/'manifest.json')['feature_signature']]
    for parentplan in [m.OUT/'plan.json',CONFIRM/'plan.json']:
        for p,h in read(parentplan)['source_sha256'].items():assert sha(ROOT/p)==h,p
        sources += [ROOT/p for p in read(parentplan)['source_sha256']]
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate':'Confirmed confidence-weighted conditional fan mechanism pooled with S10.',
        'candidate_csv':str(OUTPUT.relative_to(ROOT)),'baseline_csv':str(SOURCE.relative_to(ROOT)),'baseline_public_score':1.62705,
        'initial_plan_sha256':sha(m.OUT/'plan.json'),'confirmation_plan_sha256':sha(CONFIRM/'plan.json'),
        'full_train_fit':'Original fixed hierarchical histogram on jointly finite C/H/F rows of all supplied Jan-Sep train only. Counts from same rows. Fixed128 shrinkage and original mode/bin/context hierarchy.',
        'weight':'w=.5*n/(n+672); n=same full-fit household joint-label count; n0 exact rawS10 fallback.',
        'test_inference':'Original frozen C/H hurdle arrays; original anti-rank exact integration; w*mechanism+(1-w)*S10 CDF,64bisections plus atoms,nearest.25.',
        'unchanged':'All energy model budgets, S10 fan p/base/5q; sourceCSV ID and other3target fieldbytes preserved.',
        'new_native_model_training_calls':0,'new_histogram_fits':1,'replay':'Separate process with fit_tables forbidden; saved histogram/source hashes, all arrays and CSV bytes exact.',
        'legacy_energy_runtime':'Unchanged saved full-train C/H model text uses num_threads=4; recipe parameters record3, overridden by train_optimized.py runtime threads. No new native fitting in this candidate.',
        'preflight':{'rows':len(test),'joint_fit_rows':len(fit),'train_ids_sha256':ah(train.id.to_numpy()),'test_ids_sha256':ah(test.id.to_numpy()),'support_sha256':ah(support),'weights_sha256':ah(weight),'original_energy_manifest_fit_ID_label_hashes_exact':True,'S10_arrays_and_sourceCSV_exact':True},
        'versions':{'numpy':np.__version__,'pandas':pd.__version__},
        'limitations':['Repeated validation months are adaptive evidence, not untouched holdouts.','Cold-season support varies by household; test labels unavailable.','Energy marginal coupling and upper tails are fixed approximations.','Prediction differences are not measured accuracy; public/private gain unconfirmed.'],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))}}
    if (OUT/'production_plan.json').exists():plan['declared_utc']=read(OUT/'production_plan.json')['declared_utc']
    save(OUT/'production_plan.json',plan);print('PRODUCTION_PREPARED_NO_FIT',sha(OUT/'production_plan.json'),flush=True)

def write_csv(destination,ids,fan):
    exists=destination.exists()
    with SOURCE.open('rb') as source,destination.open('rb' if exists else 'wb') as output:
        header=source.readline();assert header.rstrip(b'\r\n')==b'id,indoor_temperature,cooling_energy,heating_energy,fan_energy'
        if exists:assert output.readline()==header
        else:output.write(header)
        count=0
        for count,line in enumerate(source,1):
            assert count<=len(ids) and int(line.split(b',',1)[0])==ids[count-1]
            new=line.rsplit(b',',1)[0]+f',{fan[count-1]:.2f}\n'.encode('ascii')
            if exists:assert output.readline()==new
            else:output.write(new)
        assert count==len(ids)
        if exists:assert output.read(1)==b''
    with SOURCE.open('rb') as source,destination.open('rb') as output:
        for before,after in zip_longest(source,output):
            assert before is not None and after is not None and before.rsplit(b',',1)[0]==after.rsplit(b',',1)[0]

def run(replay=False):
    assert 'lightgbm' not in sys.modules and 'torch' not in sys.modules
    plan=read(OUT/'production_plan.json');assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    if replay:
        def forbidden(*a,**kw):raise AssertionError('Histogram fitting forbidden on saved replay')
        math.fit_tables=forbidden
        assert OUTPUT.exists()
        for n in ['tables.npz','tables_manifest.json','ids.npy','fan.npy','raw_fan.npy','query_support.npy','query_weight.npy','baseline.npy']:assert (OUT/n).exists()
    else:assert not OUTPUT.exists() and not (OUT/'tables.npz').exists()
    train,test,fit=data();context=test[parent.COVARIATES].reset_index(drop=True);ids=test.id.to_numpy()
    energy,fan,frame,rawbaseline=controls(train,test);counts,support,weight=m.support_weights(fit,context)
    assert ah(support)==plan['preflight']['support_sha256'] and ah(weight)==plan['preflight']['weights_sha256']
    contract={'production_plan_sha256':sha(OUT/'production_plan.json'),'fit_ids_sha256':ah(fit.id.to_numpy()),'fit_C_H_F_sha256':ah(fit[parent.TARGETS].to_numpy()),
              'fit_households_sha256':ah(fit.household_id.to_numpy()),'fit_context_sha256':ah(parent.contexts(fit[parent.COVARIATES])),'rows':len(fit)}
    if not replay:
        tables=math.fit_tables(fit.household_id.to_numpy(),parent.contexts(fit[parent.COVARIATES]),*[fit[t].to_numpy() for t in parent.TARGETS])
        np.savez(OUT/'tables.npz',**tables)
        save(OUT/'tables_manifest.json',{'contract':contract,'tables_sha256':sha(OUT/'tables.npz'),'array_sha256':{k:ah(v) for k,v in tables.items()}})
    manifest=read(OUT/'tables_manifest.json');assert manifest['contract']==contract and sha(OUT/'tables.npz')==manifest['tables_sha256']
    with np.load(OUT/'tables.npz') as z:
        loaded={k:z[k] for k in z.files}
    for k,v in loaded.items():
        assert ah(v)==manifest['array_sha256'][k]
        if not replay:np.testing.assert_array_equal(v,tables[k])
    prediction,pieces=m.predict(context,energy,fan,loaded,weight);values=np.rint(prediction*4)/4
    np.testing.assert_array_equal(prediction[support==0],rawbaseline[support==0])
    assert np.isfinite(values).all() and ((values>=0)&(values<=30)).all() and np.equal(values*4,np.rint(values*4)).all()
    for name,v in [('ids',ids),('observed_fit_ids',fit.id.to_numpy()),('query_support',support),('query_weight',weight),('raw_fan',prediction),('fan',values),('baseline',fan['baseline'])]:array(OUT/f'{name}.npy',v)
    save(OUT/'fit_support.json',{str(k):int(v) for k,v in counts.items()});save(OUT/'segments.json',pieces)
    destination=OUT/'submission_replay.csv' if replay else OUTPUT;write_csv(destination,ids,values)
    checked=pd.read_csv(destination,float_precision='round_trip');np.testing.assert_array_equal(checked.iloc[:,:4],frame.iloc[:,:4]);np.testing.assert_array_equal(checked.fan_energy,values)
    assert np.isfinite(checked.iloc[:,1:].to_numpy()).all() and (checked.iloc[:,2:].to_numpy()>=0).all()
    if replay:assert sha(destination)==sha(OUTPUT)
    result={'passed':True,'replay':replay,'csv':str(destination.relative_to(ROOT)),'csv_sha256':sha(destination),'rows':len(ids),'production_plan_sha256':sha(OUT/'production_plan.json'),
            'native_model_training_calls':0,'histogram_fits':0 if replay else 1,'IDs_other3target_field_bytes_exact':True,'finite_nonnegative_and_quarter_grid':True,
            'prediction_change_is_not_accuracy':True,'changed_rows_vs_S10':int(np.count_nonzero(values!=fan['baseline'])),'mean_absolute_prediction_change':float(np.abs(values-fan['baseline']).mean())}
    if replay:result['CSV_bytes_equal_production']=True
    save(OUT/('replay_audit.json' if replay else 'production_audit.json'),result);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','replay']);args=parser.parse_args()
    prepare() if args.mode=='prepare' else run(args.mode=='replay')
