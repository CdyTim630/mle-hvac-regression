"""One fixed household-local ExtraTrees four-state fan probability candidate.

This runner only evaluates development folds. No other target, production fit,
submission, held-target feature, probability calibration or parameter search.
"""
from __future__ import annotations
import argparse, ast, gc, hashlib, json, os, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(name,'1')
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'experiments/cache'
OUT=ROOT/'experiments/results/optimization_v10/fan_local_forest'
S10=ROOT/'experiments/results/optimization_v10/fan_half_hour'
FOUR=ROOT/'experiments/results/optimization_v7/fan_four_mass'
BASE=ROOT/'experiments/results/hurdle/base'
FOLDS={'april':4,'september':9}
VALUES=['Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature','Outdoor_Humidity',
        'Indoor_CoolSetpoint_ewm_6','Indoor_HeatSetpoint_ewm_6','Outdoor_Temperature_ewm_24',
        'thermal_tau72_gain10_state','thermal_tau72_gain10_cooldemand','thermal_tau72_gain10_heatdemand',
        'thermal_tau6_gain0_state','Outdoor_Temperature_change_1','hour_sin','hour_cos','weekend','half_hour_slot']
DESIGN=VALUES+[f'{c}__missing' for c in VALUES]+['schedule_Home','schedule_Sleep','schedule_Away','schedule_missing','schedule_other']
MINIMUM_LABELS=672
MIXTURE_WEIGHT=.25
PARAMETERS={'n_estimators':128,'criterion':'gini','max_depth':None,'min_samples_split':2,
            'min_samples_leaf':32,'min_weight_fraction_leaf':0.,'max_features':1.,'max_leaf_nodes':64,
            'min_impurity_decrease':0.,'bootstrap':False,'oob_score':False,'n_jobs':3,
            'random_state':20261015,'verbose':0,'warm_start':False,'class_weight':None,'ccp_alpha':0.,'max_samples':None}
TRAIN_CALLS=0

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def ah(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()

def read(path):return json.loads(Path(path).read_text())

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==text,f'Immutable output differs: {path}'
    else:path.write_text(text)

def array(path,value,replay=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if replay:assert path.exists(),f'Replay artifact missing: {path}'
    if path.exists():np.testing.assert_array_equal(np.load(path),value)
    else:np.save(path,value)

def legacy_functions():
    path=ROOT/'experiments/v9_distribution_pool.py';tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['quantile_cdf','pooled_median']]
    assert len(nodes)==2
    scope={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope

def labels(fan):
    y=np.asarray(fan,float)
    assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all()
    return np.select([y==0,y==5,y==30],[0,1,3],default=2).astype('int64')

def features(raw):
    frames=[pd.read_pickle(CACHE/n) for n in ['train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in frames)
    x=pd.concat([frames[0],frames[1].loc[:,~frames[1].columns.str.startswith('future_')],frames[2]],axis=1)
    ts=pd.to_datetime(raw.timestamp,utc=True)
    assert ts.notna().all() and ts.dt.minute.isin([0,30]).all() and ts.dt.second.eq(0).all()
    x['half_hour_slot']=ts.dt.minute.eq(30).astype('float32')
    assert len(VALUES)==16 and len(DESIGN)==37 and len(set(DESIGN))==37
    return x[VALUES]

def fit_imputer(x):
    data=x.to_numpy(float);data=np.where(np.isfinite(data),data,np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        medians=np.nanmedian(data,axis=0)
    medians=np.where(np.isfinite(medians),medians,0.)
    assert medians.shape==(16,) and np.isfinite(medians).all()
    return medians

def encode(x,schedule,medians):
    assert list(x.columns)==VALUES and len(x)==len(schedule)
    values=x.to_numpy(float);missing=~np.isfinite(values)
    values=np.where(missing,np.asarray(medians)[None,:],values)
    absent=schedule.isna().to_numpy();z=schedule.fillna('').astype(str)
    known=np.column_stack([z.eq(k).to_numpy() for k in ['Home','Sleep','Away']])
    onehot=np.column_stack([known,absent,~(known.any(axis=1)|absent)])
    design=np.ascontiguousarray(np.column_stack([values,missing,onehot]),dtype='float32')
    assert design.shape==(len(x),37) and np.isfinite(design).all()
    np.testing.assert_array_equal(onehot.sum(axis=1),np.ones(len(x),dtype='int64'))
    return design

def map_probability(probability,classes):
    classes=np.asarray(classes)
    assert classes.ndim==1 and len(classes)>0 and np.array_equal(classes,np.sort(np.unique(classes)))
    assert np.isin(classes,[0,1,2,3]).all() and np.array_equal(classes,classes.astype('int64'))
    probability=np.asarray(probability,float)
    assert probability.ndim==2 and probability.shape[1]==len(classes)
    mapped=np.zeros((len(probability),4),dtype='float64');mapped[:,classes.astype('int64')]=probability
    assert np.isfinite(mapped).all() and ((mapped>=0)&(mapped<=1)).all()
    np.testing.assert_allclose(mapped.sum(axis=1),1.,atol=1e-12,rtol=0)
    return mapped

def deterministic_probability(model,x):
    # Training uses3workers. Inference adds tree probabilities in fixed tree
    # order, avoiding threaded accumulation-order changes between reloads.
    probability=np.zeros((len(x),len(model.classes_)),dtype='float64')
    for tree in model.estimators_:
        value=tree.predict_proba(x)
        assert value.shape==probability.shape
        probability+=value
    probability/=len(model.estimators_)
    return map_probability(probability,model.classes_)

def mix_probability(s10,local,available):
    s10=np.asarray(s10,float);local=np.asarray(local,float);available=np.asarray(available,bool)
    assert s10.shape==local.shape==(len(available),4)
    mixed=s10.copy();mixed[available]=(1-MIXTURE_WEIGHT)*s10[available]+MIXTURE_WEIGHT*local[available]
    np.testing.assert_array_equal(mixed[~available],s10[~available])
    assert np.isfinite(mixed).all() and ((mixed>=0)&(mixed<=1)).all()
    np.testing.assert_allclose(mixed.sum(axis=1),1.,atol=1e-12,rtol=0)
    return mixed

def control_paths(fold):
    par=S10/'development'/fold;old=FOUR/'development'/fold
    return {'ids':par/'ids.npy','probability':par/'probability.npy','baseline':par/'candidate.npy',
            'integrity':par/'integrity.json','quantile_ids':old/'ids.npy','quantiles':old/'quantiles.npy',
            'base_ids':BASE/f'{fold}_id.npy','base_probability':BASE/f'{fold}_fan_energy_probability.npy',
            'base_quantiles':BASE/f'{fold}_fan_energy_quantiles.npy'}

def load_control(fold,ids):
    paths=control_paths(fold)
    for p,h in read(paths['integrity'])['files_sha256'].items():assert sha(ROOT/p)==h,p
    values={k:np.load(v) for k,v in paths.items() if k!='integrity'}
    for k in ['ids','quantile_ids','base_ids']:np.testing.assert_array_equal(values[k],ids)
    n=len(ids)
    assert values['probability'].shape==(n,4) and values['quantiles'].shape==(n,5)
    assert values['base_probability'].shape==(n,) and values['base_quantiles'].shape==(n,3)
    inverse=legacy_functions()['pooled_median']
    baseline=np.rint(inverse(values['base_probability'],values['base_quantiles'],values['probability'],values['quantiles'])*4)/4
    np.testing.assert_array_equal(baseline,values['baseline'])
    return values

def selfcheck():
    np.testing.assert_array_equal(labels([0,.25,5,29.75,30]),[0,2,1,2,3])
    np.testing.assert_array_equal(map_probability([[.25,.75]],[0,3]),[[.25,0,0,.75]])
    np.testing.assert_array_equal(map_probability([[1.]],[2]),[[0,0,1,0]])
    x=pd.DataFrame(np.zeros((5,16)),columns=VALUES);x.iloc[0,0]=np.nan;x.iloc[1,1]=np.inf;x.iloc[:,3]=np.nan
    imputer=fit_imputer(x.iloc[:3]);s=pd.Series(['Home','Sleep','Away',None,'new_custom'])
    z=encode(x,s,imputer);np.testing.assert_array_equal(z[:,-5:],np.eye(5,dtype='float32'))
    assert z[0,16]==1 and z[1,17]==1 and (z[:,19]==1).all() and imputer[3]==0
    order=np.array([4,0,2,1,3]);np.testing.assert_array_equal(encode(x.iloc[order],s.iloc[order],imputer),z[order])
    rng=np.random.default_rng(42);p=rng.dirichlet(np.ones(4),64);local=rng.dirichlet(np.ones(4),64);available=np.arange(64)%2==0
    mixed=mix_probability(p,local,available);np.testing.assert_array_equal(mixed[~available],p[~available])
    # Closed-form uniform-conditional CDF oracle; no real models or labels.
    bp=rng.random(64);bq=np.tile([3.,9.,15.],(64,1));q=np.tile([3.,9.,15.,21.,27.],(64,1))
    actual=legacy_functions()['pooled_median'](bp,bq,mixed,q);lo=np.zeros(64);hi=np.full(64,30.)
    for _ in range(70):
        v=(lo+hi)/2
        c=.25*(1-bp+bp*v/30)+.75*(mixed[:,0]+mixed[:,1]*(v>=5)+mixed[:,2]*v/30+mixed[:,3]*(v>=30))
        hi=np.where(c>=.5,v,hi);lo=np.where(c>=.5,lo,v)
    np.testing.assert_allclose(actual,hi,atol=1e-12,rtol=0)
    base=legacy_functions()['pooled_median'](bp,bq,p,q)
    np.testing.assert_array_equal(actual[~available],base[~available])
    class StubTree:
        def __init__(self,prob):self.prob=prob
        def predict_proba(self,x):return self.prob
    class StubModel:pass
    model=StubModel();model.classes_=np.array([0,3]);model.estimators_=[StubTree(np.array([[.1,.9],[.2,.8]])),StubTree(np.array([[.3,.7],[.4,.6]]))]
    np.testing.assert_allclose(deterministic_probability(model,np.zeros((2,37))),[[.2,0,0,.8],[.3,0,0,.7]],rtol=0,atol=1e-15)
    assert len(VALUES)==16 and not any(k in DESIGN for k in ['household_id','year_sin','year_cos','indoor_temperature','cooling_energy','heating_energy','fan_energy'])
    return {'passed':True,'no_real_model_fit':True,'missing_class_and_constant_class_mapping':True,'train_imputer_missing_inf_and_allmissing':True,'fixed_schedule_onehot':True,'row_permutation_invariance':True,'fallback_probability_and_inverse_bitwise_exact':True,'uniform_plus_atoms_CDF_oracle':True,'fixed_tree_order_probability_reduction':True,'no_household_numeric_or_target_feature':True}

def prepare():
    assert not list(OUT.glob('*/metrics.json')),'Prepare before any candidate scores'
    checks=selfcheck();raw=pd.read_pickle(CACHE/'train.pkl');x=features(raw)
    assert read(S10/'confirmation/acceptance.json')['production_eligible']
    assert read(S10/'confirmation/predict_only_audit.json')['passed'] and read(S10/'confirmation/independent_audit.json')['audit_passed']
    files=[Path(__file__),ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/v10_analog_fan.py',
           ROOT/'experiments/per_household.py',ROOT/'experiments/recipes/frozen_v4.json',
           S10/'plan.json',S10/'independent_development_audit.json',S10/'predict_only_audit.json',S10/'confirmation/acceptance.json',
           S10/'confirmation/predict_only_audit.json',S10/'confirmation/independent_audit.json']
    files += [CACHE/n for n in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    files += [ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    baseline_check={}
    for fold,month in FOLDS.items():
        ids=raw.loc[raw.timestamp.dt.month.eq(month),'id'].to_numpy();load_control(fold,ids)
        files+=list(control_paths(fold).values());baseline_check[fold]={'rows':len(ids),'S10_reconstruction_exact':True}
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
          'hypothesis':'Small supervised household-specific random partitions may capture stable fan-state policy beyond globally boosted S10; this is not the old local L1 regression or nearest-neighbor121-bin CDF.',
          'parameters':PARAMETERS,'numeric_features':VALUES,'missing_indicator_features':DESIGN[16:32],'schedule_features':DESIGN[32:],'design_order':DESIGN,
          'transform':'Float32 raw numeric values; outer-fit covariate-only finite medians, all-missing feature median0; explicit16 missing indicators; fixed5group Schedule onehot. No scaling, no fitted categorical vocabulary, no household numeric feature.',
          'label_classes':{'0':'fan=0','1':'fan=5','2':'fan in(0,30), excluding5','3':'fan=30'},
          'fit_scope':'Only finite fan labels from months strictly before each development month; C/H/indoor targets unused. Imputer sees only outer-fit covariates. Query IDs/households select which local fitted models are needed, never query labels.',
          'household_support':{'minimum_finite_fan_labels':MINIMUM_LABELS,'below_or_unknown':'Exactly unchanged S10 probability and prediction; no global local-forest fallback.','missing_classes':'Map estimator classes_ to fixed4columns; absent states exactly0; constant class retained then blended with S10.'},
          'probability_blend':{'S10_four_state':1-MIXTURE_WEIGHT,'local_four_state':MIXTURE_WEIGHT,'legacy_base_and_conditional_quantiles':'Unchanged; CDF remains25%base+75%mixedfourstate, leftmedian thennearest.25.'},
          'parallelism':'Households processed sequentially in ascendingID; fit n_jobs=3. Prediction sums trees serially in stored tree order for bitwise replay, no nested parallelism.',
          'development':FOLDS,'gates':{'each_fan_delta_vs_S10_le':0.,'mean_equal_month_weighted_delta_le':-.001,'target_weight':.2},
          'failure_policy':'One preset; April necessary gate failure stops before September. No weight, tree-count, leaf, feature or support rescue. Both development pass plus replay and independent audit required before separately frozen confirmation.',
          'confirmation_if_pass':{'winter_fit_months':[4,5,6,7,8,9],'winter_eval_month':2,'winter_delta_vs_S10_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'Q1_same_winter_models_and_imputer':True,'Q1_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_exact':True},
          'no_full_fit_or_submission_in_runner':True,'limitations':['Adaptive repeatedly used development/confirmation months, not untouched holdouts.','Local trees cannot extrapolate beyond learned response states or cold-weather support; sparse or absent classes may hurt transfer.','Only four-state probabilities change; the interior conditional magnitude distribution remains global.'],
          'versions':{'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__},
          'selfcheck':checks,'baseline_preflight':baseline_check,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);print('FROZEN',sha(OUT/'plan.json'),flush=True)

def score(valid,baseline,candidate,support):
    y=valid.fan_energy.to_numpy(float);t=valid.Outdoor_Temperature.to_numpy(float);observed=np.isfinite(y)
    masks={'overall':observed,'local_available':observed&(support>=MINIMUM_LABELS),'fallback':observed&(support<MINIMUM_LABELS),
           'cold_lt50':observed&(t<50),'extreme_le30':observed&(t<=30),'truth0':y==0,'truth5':y==5,'truth30':y==30}
    report={}
    for name,mask in masks.items():
        if not mask.any():continue
        before,after=[float(np.abs(y[mask]-p[mask]).mean()) for p in [baseline,candidate]]
        report[name]={'rows':int(mask.sum()),'baseline_S10_mae':before,'candidate_mae':after,'fan_delta_vs_S10':after-before,'weighted_delta':.2*(after-before)}
    return report

def fit_predict(fit,xfit,query,xquery,baseline_probability,directory,plan,replay):
    global TRAIN_CALLS
    assert list(query.columns)==['id','household_id','Schedule','timestamp'],'Query targets forbidden'
    medians=fit_imputer(xfit);imputer_path=directory/'imputer.npy';array(imputer_path,medians,replay)
    observed=np.isfinite(fit.fan_energy.to_numpy());observed_fit=fit.loc[observed]
    train_x=encode(xfit.loc[observed],observed_fit.Schedule,medians)
    train_y=labels(observed_fit.fan_energy);query_x=encode(xquery,query.Schedule,medians)
    counts=observed_fit.groupby('household_id',sort=True).size();support=query.household_id.map(counts).fillna(0).to_numpy('int64')
    available=support>=MINIMUM_LABELS
    contract={'plan_sha256':sha(OUT/'plan.json'),'fit_all_ids_sha256':ah(fit.id.to_numpy()),'fit_covariates_sha256':ah(xfit.to_numpy()),
              'observed_fit_ids_sha256':ah(observed_fit.id.to_numpy()),'observed_fan_labels_sha256':ah(observed_fit.fan_energy.to_numpy()),
              'observed_class_labels_sha256':ah(train_y),'train_design_sha256':ah(train_x),'query_ids_sha256':ah(query.id.to_numpy()),
              'query_design_sha256':ah(query_x),'imputer_sha256':ah(medians),'design_order':DESIGN,'parameters':PARAMETERS,
              'household_support':{str(k):int(v) for k,v in counts.items()}}
    save(directory/'transform_contract.json',contract)
    local=baseline_probability.copy();models={};group=observed_fit.groupby('household_id',sort=True).indices
    for hh in sorted(query.household_id.unique()):
        target=np.flatnonzero(query.household_id.eq(hh).to_numpy())
        if hh not in group or len(group[hh])<MINIMUM_LABELS:continue
        source=group[hh];xx=train_x[source];yy=train_y[source];xv=query_x[target]
        path=directory/'models'/f'{int(hh)}.joblib';meta_path=path.with_suffix('.json');path.parent.mkdir(parents=True,exist_ok=True)
        hc={'transform_contract_sha256':sha(directory/'transform_contract.json'),'household_id':int(hh),'rows':len(source),
            'fit_ids_sha256':ah(observed_fit.id.to_numpy()[source]),'fit_labels_sha256':ah(yy),'fit_design_sha256':ah(xx),
            'query_ids_sha256':ah(query.id.to_numpy()[target]),'query_design_sha256':ah(xv),'classes':np.unique(yy).tolist(),'parameters':PARAMETERS}
        if not replay:
            assert not path.exists() and not meta_path.exists()
            model=ExtraTreesClassifier(**PARAMETERS);model.fit(xx,yy);TRAIN_CALLS+=1
            original=deterministic_probability(model,xv);joblib.dump(model,path,compress=3);del model
            save(meta_path,{'contract':hc,'model_sha256':sha(path),'prediction_sha256':ah(original)})
        meta=read(meta_path);assert meta['contract']==hc and sha(path)==meta['model_sha256']
        model=joblib.load(path)
        assert isinstance(model,ExtraTreesClassifier) and model.get_params()==ExtraTreesClassifier(**PARAMETERS).get_params()
        assert model.n_features_in_==37 and len(model.estimators_)==128
        np.testing.assert_array_equal(model.classes_,np.unique(yy))
        for tree in model.estimators_:
            assert tree.get_n_leaves()<=64 and tree.tree_.node_count<=127
            leaf=tree.tree_.children_left==-1
            assert (tree.tree_.n_node_samples[leaf]>=32).all()
        probability=deterministic_probability(model,xv)
        assert ah(probability)==meta['prediction_sha256']
        if not replay:np.testing.assert_array_equal(original,probability)
        local[target]=probability;models[str(int(hh))]={'model_sha256':sha(path),'manifest_sha256':sha(meta_path),'rows':len(source),'classes':model.classes_.tolist()}
        del model,xx,yy,xv;gc.collect()
        if len(models)%20==0:print('HOUSEHOLDS',len(models),flush=True)
    mixed=mix_probability(baseline_probability,local,available)
    for name,value in [('observed_fit_ids',observed_fit.id.to_numpy()),('observed_fan_labels',observed_fit.fan_energy.to_numpy()),
                       ('observed_classes',train_y),('query_support',support),('local_available',available),('local_probability',local),('probability',mixed)]:array(directory/f'{name}.npy',value,replay)
    save(directory/'models_manifest.json',{'models':models,'model_count':len(models),'transform_contract_sha256':sha(directory/'transform_contract.json')})
    return mixed,support,len(models)

def run(replay=False):
    global TRAIN_CALLS
    assert 'lightgbm' not in sys.modules and 'torch' not in sys.modules
    plan=read(OUT/'plan.json');assert plan['parameters']==PARAMETERS
    assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    TRAIN_CALLS=0
    if replay:
        def forbidden(*a,**k):raise AssertionError('ExtraTrees fit prohibited in replay')
        ExtraTreesClassifier.fit=forbidden
        assert (OUT/'selection.json').exists()
    raw=pd.read_pickle(CACHE/'train.pkl');x=features(raw);results={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        fit=raw.loc[fm,['id','household_id','Schedule','timestamp','fan_energy']].reset_index(drop=True)
        query=raw.loc[vm,['id','household_id','Schedule','timestamp']].reset_index(drop=True)
        xf=x.loc[fm].reset_index(drop=True);xv=x.loc[vm].reset_index(drop=True)
        control=load_control(fold,query.id.to_numpy());directory=OUT/fold;directory.mkdir(parents=True,exist_ok=True)
        if replay:
            for n in ['transform_contract.json','models_manifest.json','metrics.json','ids.npy','candidate.npy','baseline.npy']:assert (directory/n).exists()
        started=time.monotonic();p,support,count=fit_predict(fit,xf,query,xv,control['probability'],directory,plan,replay)
        inverse=legacy_functions()['pooled_median'];rawpred=inverse(control['base_probability'],control['base_quantiles'],p,control['quantiles'])
        candidate=np.rint(rawpred*4)/4;baseline=control['baseline']
        np.testing.assert_array_equal(candidate[support<MINIMUM_LABELS],baseline[support<MINIMUM_LABELS])
        assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=30)).all()
        for name,value in [('ids',query.id.to_numpy()),('raw_candidate',rawpred),('candidate',candidate),('baseline',baseline)]:array(directory/f'{name}.npy',value,replay)
        # Evaluation targets are only exposed to the scoring function now.
        report=score(raw.loc[vm].reset_index(drop=True),baseline,candidate,support);save(directory/'metrics.json',report);results[fold]=report
        if not replay:save(directory/'timing.json',{'fit_save_reload_predict_seconds':time.monotonic()-started,'fitted_models':count})
        print(fold,json.dumps(report['overall']),flush=True)
        if report['overall']['fan_delta_vs_S10']>0:break
    deltas={f:r['overall']['fan_delta_vs_S10'] for f,r in results.items()};mean=.2*float(np.mean(list(deltas.values())))
    selection={'passed':len(deltas)==2 and max(deltas.values())<=0 and mean<=-.001,'fan_deltas_vs_S10':deltas,'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',selection)
    if replay:
        assert TRAIN_CALLS==0
        save(OUT/'predict_only_audit.json',{'passed':True,'training_calls':TRAIN_CALLS,'folds':list(deltas),'all_saved_models_transforms_probabilities_arrays_metrics_exact':True,'plan_sha256':sha(OUT/'plan.json'),'selection_sha256':sha(OUT/'selection.json')})
    print(json.dumps(selection),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['selfcheck','prepare','run','replay']);args=p.parse_args()
    if args.mode=='selfcheck':print(json.dumps(selfcheck()),flush=True)
    elif args.mode=='prepare':prepare()
    else:run(args.mode=='replay')
