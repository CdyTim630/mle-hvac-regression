"""One fixed half-hour phase feature for all four original heating heads."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,gc,hashlib,json,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','3')
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v10_heating_q50_extended as old
OUT=ROOT/'experiments/results/optimization_v10/heating_half_hour'
CACHE=old.CACHE
FEATURE='half_hour_slot'
FOLDS={'april':4,'september':9}
sha,ah,save,final=old.sha,old.ah,old.save,old.final

def read(path):return json.loads(Path(path).read_text())

def array(path,value,replay):
    if replay:np.testing.assert_array_equal(np.load(path),value)
    else:assert not path.exists();np.save(path,value)

def features(plan):
    raw,x=old.load_data({'features':plan['original_features']})
    t=pd.to_datetime(raw.timestamp,utc=True)
    assert t.dt.minute.isin([0,30]).all() and t.dt.second.eq(0).all()
    x[FEATURE]=t.dt.minute.eq(30).astype('float32')
    assert list(x.columns)==plan['features']
    return raw,x

def prepare():
    import importlib.metadata as metadata
    assert not list(OUT.glob('*/metrics.json'))
    recipe=read(ROOT/'experiments/recipes/frozen_v4.json');spec=recipe['components'][old.KEY]
    assert spec['rounds']=={'classifier':580,'0.1':91,'0.3':299,'0.5':538}
    assert len(spec['features'])==139 and FEATURE not in spec['features']
    assert recipe['targets']['heating_energy']=={'members':[{'component':old.KEY,'weight':1.}],'local_weight':0,'zero_threshold':0,'cap':60}
    assert recipe['neural']['weights'][2]==0
    control={fold:old.controls(fold) for fold in FOLDS}
    sources=[Path(__file__),Path(old.__file__),ROOT/'experiments/recipes/frozen_v4.json',ROOT/'experiments/hurdle.py',ROOT/'train_optimized.py',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    sources += [CACHE/n for n in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    for p in control.values():
        sources += [ROOT/x for x in p.values()]
        np.testing.assert_array_equal(final(np.load(ROOT/p['probability']),np.load(ROOT/p['quantiles'])),np.load(ROOT/p['baseline']))
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
        'hypothesis':'UTC minute parity may explain heating occurrence or within-interval demand omitted by hour-only cyclic features. The accepted fan classifier improvement motivates a new heating experiment, not an assumption of transfer.',
        'original_features':spec['features'],'features':spec['features']+[FEATURE],
        'feature_definition':'float32(timestampUTC.minute==30); timestamps must have minute0/30 and second0. No targets, annual terms, offsets, leads or imputation changes.',
        'categorical_features':spec['categorical_features'],'parameters':dict(spec['parameters'],num_threads=3),'rounds':spec['rounds'],
        'fit_scope':'Strict outer-fit months; classifier finite heating labels and classY>0; positive q.1/.3/.5 only finite strictly positive heating labels. Original deterministic parameters and rounds, no validation set or early stopping.',
        'folds':FOLDS,'controls':control,'baseline':'Current accepted S10 heating, unchanged since frozen_v4; full original139feature heads with same580/91/299/538rounds.',
        'candidate':'Replace all4 heating heads with140features; retain original hurdle median, nonnegative quantile sort, cap60, nearest.25. Other3targets unchanged. No blend or alternate weights.',
        'gates':{'each_heating_delta_vs_S10_le':0.,'mean_equal_month_weighted_delta_le':-.001,'target_weight':.2},
        'failure_policy':'April nonworse failure stops before September. One candidate; no head subset, feature, round, weight or threshold rescue. Confirmation only after both dev gates and replay plus independent audit.',
        'confirmation_if_pass':{'winter_fit_months':[4,5,6,7,8,9],'winter_eval_month':2,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'Q1_same_winter_models':True,'Q1_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_exact':True},
        'limitations':'Repeated development months are adaptive evidence, not untouched holdouts. Half-hour information alone does not resolve unseen household winter policy.',
        'selfcheck':old.selfcheck(),'versions':{n:metadata.version(n) for n in ['numpy','pandas','lightgbm']},
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))}}
    features(plan)
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);print('FROZEN',sha(OUT/'plan.json'),flush=True)

def run(replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan=read(OUT/'plan.json');assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__,'lightgbm':lgb.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    if replay:
        def forbidden(*a,**kw):raise AssertionError('Predict-only replay cannot train')
        lgb.train=forbidden
        assert (OUT/'selection.json').exists()
    raw,x=features(plan);reports={};training_calls=0
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        f=raw.loc[fm,['id','heating_energy']].reset_index(drop=True)
        query_ids=raw.loc[vm,'id'].to_numpy();xf=x.loc[fm].reset_index(drop=True);xv=x.loc[vm].reset_index(drop=True)
        labels=f.heating_energy.to_numpy();observed=np.isfinite(labels);positive=observed&(labels>0)
        control=plan['controls'][fold];np.testing.assert_array_equal(query_ids,np.load(ROOT/control['ids']))
        baseline=np.load(ROOT/control['baseline']);d=OUT/fold;d.mkdir(parents=True,exist_ok=True)
        original_p=np.load(ROOT/control['probability']);original_q=np.load(ROOT/control['quantiles'])
        np.testing.assert_array_equal(final(original_p,original_q),baseline)
        common={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_sha256':ah(f.id.to_numpy()),'fit_heating_labels_sha256':ah(labels),'query_ids_sha256':ah(query_ids),
                'fit_feature_sha256':ah(xf.to_numpy()),'query_feature_sha256':ah(xv.to_numpy()),'fit_parity_sha256':ah(xf[FEATURE].to_numpy()),'query_parity_sha256':ah(xv[FEATURE].to_numpy()),'validation_used_in_fit':False}
        saved={};started=time.monotonic()
        for head,rounds in plan['rounds'].items():
            mask=observed if head=='classifier' else positive
            target=(labels[mask]>0).astype('int32') if head=='classifier' else labels[mask]
            params=dict(plan['parameters'],objective='binary' if head=='classifier' else 'quantile')
            if head!='classifier':params['alpha']=float(head)
            contract={**common,'head':head,'head_fit_ids_sha256':ah(f.loc[mask,'id'].to_numpy()),'head_labels_sha256':ah(target),'rows':len(target),'parameters':params,'rounds':rounds,'features':plan['features']}
            modelpath=d/f'{head}.txt';metapath=d/f'{head}.json'
            if not replay:
                assert not modelpath.exists() and not metapath.exists()
                ds=lgb.Dataset(xf.loc[mask],label=target,categorical_feature=plan['categorical_features'])
                model=lgb.train(params,ds,num_boost_round=rounds);training_calls+=1
                assert model.current_iteration()==rounds
                first=model.predict(xv,num_threads=3);model.save_model(str(modelpath));del ds,model
                save(metapath,{'contract':contract,'model_sha256':sha(modelpath),'prediction_sha256':ah(first)})
            meta=read(metapath);assert meta['contract']==contract and meta['model_sha256']==sha(modelpath)
            model=lgb.Booster(model_file=str(modelpath));assert model.feature_name()==plan['features'] and model.current_iteration()==rounds
            prediction=model.predict(xv,num_threads=3);assert ah(prediction)==meta['prediction_sha256']
            if not replay:np.testing.assert_array_equal(first,prediction)
            assert np.isfinite(prediction).all()
            saved[head]=prediction;del model;gc.collect()
        p=saved['classifier'];q=np.column_stack([saved[str(alpha)] for alpha in [.1,.3,.5]])
        assert ((p>=0)&(p<=1)).all()
        candidate=final(p,q);assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=60)).all()
        for name,value in [('ids',query_ids),('probability',p),('quantiles',q),('baseline',baseline),('candidate',candidate)]:array(d/f'{name}.npy',value,replay)
        y=raw.loc[vm,'heating_energy'].to_numpy(float);use=np.isfinite(y)
        before,after=[float(np.abs(y[use]-v[use]).mean()) for v in [baseline,candidate]]
        report={'observed_rows':int(use.sum()),'baseline_mae':before,'candidate_mae':after,'heating_delta':after-before,'weighted_delta':.2*(after-before)}
        save(d/'metrics.json',report);reports[fold]=report;print(fold,json.dumps(report),flush=True)
        if not replay:save(d/'timing.json',{'seconds':time.monotonic()-started})
        del xf,xv;gc.collect()
        if after>before:break
    ds=[v['heating_delta'] for v in reports.values()];mean=.2*float(np.mean(ds))
    decision={'passed':len(ds)==2 and max(ds)<=0 and mean<=-.001,'completed_folds':list(reports),'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',decision)
    if replay:
        assert training_calls==0
        save(OUT/'replay_audit.json',{'passed':True,'training_calls':training_calls,'all_saved_models_prediction_arrays_and_metrics_exact':True,'folds':list(reports)})
    print(json.dumps(decision,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','replay']);args=parser.parse_args()
    prepare() if args.mode=='prepare' else run(args.mode=='replay')
