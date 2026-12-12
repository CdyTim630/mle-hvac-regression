"""One fixed heating positive q.5 extension 538 ->1076; original controls frozen."""
from pathlib import Path
from datetime import datetime,timezone
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','3')
import argparse,gc,hashlib,json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/heating_q50_extended'
CACHE=ROOT/'experiments/cache'
KEY='heating_energy__hurdle_thermal_noannual'
FOLDS={'april':4,'september':9}
OLD_ROUNDS=538
NEW_ROUNDS=1076

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==obj,str(path)
    else:path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def array(path,x,replay):
    if replay:np.testing.assert_array_equal(np.load(path),x)
    else:assert not path.exists();np.save(path,x)

def median(probability,quantiles):
    quantiles=np.sort(np.maximum(quantiles,0),axis=1)
    alpha=np.maximum(1-.5/np.maximum(probability,1e-12),0)
    levels=np.array([0,.1,.3,.5],dtype=float);q=np.column_stack([np.zeros(len(probability)),quantiles])
    right=np.searchsorted(levels,alpha,side='right').clip(1,len(levels)-1);left=right-1
    fraction=(alpha-levels[left])/(levels[right]-levels[left]);rows=np.arange(len(alpha))
    return q[rows,left]*(1-fraction)+q[rows,right]*fraction

def final(probability,quantiles):return np.round(np.clip(median(probability,quantiles),0,60)*4)/4

def controls(fold):
    prefix=f'experiments/results/optimization_v9/heating_normalized/{fold}'
    model='experiments/results/hurdle/thermal_noannual/models/april/heating_energy_q0.5.txt' if fold=='april' else f'{prefix}/models/control_q0.5.txt'
    return {'ids':f'{prefix}/ids.npy','probability':f'{prefix}/probability.npy','quantiles':f'{prefix}/original_quantiles.npy',
            'baseline':f'{prefix}/baseline_prediction.npy','manifest':f'{prefix}/manifest.json','old_q50_model':model}

def selfcheck():
    p=np.array([0.,.5,5/9,5/7,1.]);q=np.tile([2.,6.,10.],(5,1))
    np.testing.assert_allclose(median(p,q),[0,0,2,6,10],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(median(p,q[:,::-1]),median(p,q))
    np.testing.assert_array_equal(final(np.array([0.,.5,1.]),np.tile([-2.,80.,100.],(3,1))),[0,0,60])
    return {'zero_mass_boundary':True,'positive_quantile_interpolation':True,'unchanged_sort_nonnegative_clip60_nearestquarter':True}

def prepare():
    import importlib.metadata as metadata
    recipe=json.loads((ROOT/'experiments/recipes/frozen_v4.json').read_text());spec=recipe['components'][KEY]
    assert spec['rounds']=={'classifier':580,'0.1':91,'0.3':299,'0.5':538} and len(spec['features'])==139
    assert not any(c.startswith('future_') or c in ['year_sin','year_cos'] for c in spec['features'])
    assert recipe['targets']['heating_energy']=={'members':[{'component':KEY,'weight':1.}],'local_weight':0,'zero_threshold':0,'cap':60}
    assert recipe['neural']['weights'][2]==0
    paths={fold:controls(fold) for fold in FOLDS};sources=[Path(__file__),ROOT/'experiments/recipes/frozen_v4.json',ROOT/'experiments/hurdle.py',ROOT/'train_optimized.py',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    sources.extend(CACHE/n for n in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl'])
    for p in paths.values():sources.extend(ROOT/x for x in p.values())
    for fold,p in paths.items():
        probability=np.load(ROOT/p['probability']);q=np.load(ROOT/p['quantiles']);baseline=np.load(ROOT/p['baseline'])
        assert q.shape==(len(probability),3)
        np.testing.assert_array_equal(final(probability,q),baseline)
    plan={'declared_utc':json.loads((OUT/'plan.json').read_text())['declared_utc'] if (OUT/'plan.json').exists() else datetime.now(timezone.utc).isoformat(),
          'hypothesis':'A fixed larger positive-median head may improve heating magnitude while leaving occurrence and q.1/q.3 unchanged; not a claim that original April538 hit its1000 cap.',
          'candidate_count':1,'old_q50_rounds':OLD_ROUNDS,'new_q50_rounds':NEW_ROUNDS,'train_method':'Train from scratch1076; no continuation, validation set, early stop or held labels. Require prefix538 prediction exact before scoring.',
          'features':spec['features'],'categorical_features':spec['categorical_features'],'parameters':dict(spec['parameters'],objective='quantile',alpha=.5,num_threads=3),
          'folds':FOLDS,'controls':paths,'positive_training':'Finite heating target strictly>0 from outer-fit months strictly earlier than evaluation month; original features/order preserved.',
          'frozen_controls':'All original per-fold580 classifier probabilities and unsorted q.1=91/q.3=299/q.5=538 arrays. Old538 checkpoint predicts exactly original raw q[:,2] before replacement.',
          'prefix_guard':'New1076 checkpoint predict(num_iteration=538) exactly equals original unsorted q[:,2]; failure stops before candidate evaluation without changing controls or tolerance.',
          'final_prediction':'Replace only raw q[:,2], then original nonnegative sort, zero-mass median interpolation, clip60 and nearest0.25; heating100percent this head family, no local/NN.',
          'acceptance':{'each_development_heating_delta_le':0.,'mean_equal_month_weighted_delta_le':-.001,'heating_weight':.2},
          'failure_policy':'April necessary nonworse failure stops before September; otherwise complete both. No weight/round rescue. Confirmation separately frozen only after complete pass and audits.',
          'confirmation_if_pass':{'winter_fit_months':[4,5,6,7,8,9],'winter_evaluation_month':2,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_min_improved':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'same_winter_Q1_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_prediction_exact':True},
          'limitations':['Repeated development/confirmation months are adaptive checks, not untouched holdouts.','Positive quantile changes cannot recover p<=.5 false-zero decisions.','Original production538 selected by April under cap1000/patience70; September historical943 is not the production head.'],
          'runtime_versions':{name:metadata.version(name) for name in ['numpy','pandas','lightgbm']},'selfcheck':selfcheck(),
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))}}
    save(OUT/'plan.json',plan);print(json.dumps({'prepared':True,'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),'selfcheck':plan['selfcheck']},indent=2))

def load_data(plan):
    raw=pd.read_pickle(CACHE/'train.pkl');base=pd.read_pickle(CACHE/'train_features.pkl');extra=pd.read_pickle(CACHE/'extra_features_train.pkl');thermal=pd.read_pickle(CACHE/'thermal_features_train.pkl')
    assert raw.index.equals(base.index) and raw.index.equals(extra.index) and raw.index.equals(thermal.index)
    x=pd.concat([base,extra.loc[:,~extra.columns.str.startswith('future_')],thermal],axis=1).drop(columns=['year_sin','year_cos'])
    assert list(x.columns)==plan['features'];return raw,x

def run(replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan=json.loads((OUT/'plan.json').read_text())
    assert plan['runtime_versions']=={'numpy':np.__version__,'pandas':pd.__version__,'lightgbm':lgb.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    if replay:
        def forbidden(*args,**kwargs):raise RuntimeError('Training forbidden during replay')
        lgb.train=forbidden
    raw,x=load_data(plan);reports={}
    for fold,month in plan['folds'].items():
        fit=raw.timestamp.dt.month.lt(month);valid=raw.timestamp.dt.month.eq(month)
        positive=fit&np.isfinite(raw.heating_energy.to_numpy())&raw.heating_energy.gt(0)
        labels=raw.loc[positive,'heating_energy'].to_numpy();xf=x.loc[positive];xv=x.loc[valid];ids=raw.loc[valid,'id'].to_numpy()
        p=plan['controls'][fold];np.testing.assert_array_equal(ids,np.load(ROOT/p['ids']))
        probability=np.load(ROOT/p['probability']);q=np.load(ROOT/p['quantiles']);baseline=final(probability,q)
        np.testing.assert_array_equal(baseline,np.load(ROOT/p['baseline']))
        old=lgb.Booster(model_file=str(ROOT/p['old_q50_model']));assert old.current_iteration()==OLD_ROUNDS and old.feature_name()==plan['features']
        np.testing.assert_array_equal(old.predict(xv,num_threads=3),q[:,2]);del old
        directory=OUT/fold;directory.mkdir(parents=True,exist_ok=True);modelpath=directory/'q50_1076.txt';started=time.monotonic()
        contract={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_sha256':ah(raw.loc[fit,'id'].to_numpy()),'fit_heating_labels_sha256':ah(raw.loc[fit,'heating_energy'].to_numpy()),
            'positive_fit_ids_sha256':ah(raw.loc[positive,'id'].to_numpy()),'positive_training_labels_sha256':ah(labels),'evaluation_ids_sha256':ah(ids),
            'positive_fit_feature_sha256':ah(xf.to_numpy()),'evaluation_feature_sha256':ah(xv.to_numpy()),'positive_rows':len(labels),'feature_count':len(xf.columns),'rounds':NEW_ROUNDS,'validation_in_fit':False}
        if not replay:
            assert not modelpath.exists()
            ds=lgb.Dataset(xf,label=labels,categorical_feature=plan['categorical_features'])
            model=lgb.train(plan['parameters'],ds,num_boost_round=NEW_ROUNDS);assert model.current_iteration()==NEW_ROUNDS
            original=model.predict(xv,num_threads=3);prefix=model.predict(xv,num_iteration=OLD_ROUNDS,num_threads=3)
            np.testing.assert_array_equal(prefix,q[:,2]);model.save_model(str(modelpath));del ds,model
            save(directory/'manifest.json',{'contract':contract,'model_sha256':sha(modelpath)})
        manifest=json.loads((directory/'manifest.json').read_text());assert manifest['contract']==contract and manifest['model_sha256']==sha(modelpath)
        model=lgb.Booster(model_file=str(modelpath));assert model.current_iteration()==NEW_ROUNDS and model.feature_name()==plan['features']
        newq=model.predict(xv,num_threads=3);prefix=model.predict(xv,num_iteration=OLD_ROUNDS,num_threads=3)
        np.testing.assert_array_equal(prefix,q[:,2])
        if not replay:np.testing.assert_array_equal(original,newq)
        candidate_q=q.copy();candidate_q[:,2]=newq;candidate=final(probability,candidate_q)
        assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=60)).all()
        np.testing.assert_array_equal(candidate[probability<=.5],baseline[probability<=.5])
        for name,value in [('ids',ids),('probability',probability),('original_quantiles',q),('extended_q50',newq),('prefix538_q50',prefix),('candidate_quantiles',candidate_q),('baseline',baseline),('candidate',candidate)]:array(directory/f'{name}.npy',value,replay)
        y=raw.loc[valid,'heating_energy'].to_numpy(float);ok=np.isfinite(y);a,b=[float(np.abs(y[ok]-v[ok]).mean()) for v in [baseline,candidate]]
        report={'baseline_mae':a,'candidate_mae':b,'heating_delta':b-a,'weighted_delta':.2*(b-a),'observed_rows':int(ok.sum()),'old538_checkpoint_and_newprefix_to_raw_unsorted_q50_exact':True,'zero_probability_decisions_exact':True,'plan_sha256':sha(OUT/'plan.json')}
        save(directory/'metrics.json',report);reports[fold]=report
        if not replay:save(directory/'timing.json',{'fit_save_reload_predict_seconds':time.monotonic()-started})
        print(fold,json.dumps(report),flush=True);del model,xf,xv;gc.collect()
        if fold=='april' and b>a:break
    deltas=[v['heating_delta'] for v in reports.values()];mean=.2*float(np.mean(deltas));passed=len(deltas)==2 and max(deltas)<=0 and mean<=-.001
    result={'passed':bool(passed),'completed_folds':list(reports),'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',result)
    if replay:save(OUT/'replay_audit.json',{'passed':True,'training_calls_forbidden':True,'saved_models_prefix538_arrays_metrics_exact':True,'folds':list(reports)})
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['selfcheck','prepare','run','replay']);args=parser.parse_args()
    if args.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif args.mode=='prepare':prepare()
    else:run(args.mode=='replay')
