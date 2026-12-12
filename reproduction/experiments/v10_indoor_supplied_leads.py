"""Local-only fixed thermal-residual head with supplied batch covariate leads.

No future targets; no old model, recipe or CSV is modified. Competition rules
about batch leads were not verified; this runner has no submission path.
"""
from pathlib import Path
from datetime import datetime,timezone
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','3')
import argparse,gc,hashlib,json,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/indoor_supplied_leads'
CACHE=ROOT/'experiments/cache'
KEY='indoor_temperature__global_thermal_residual'
VARIABLES=['Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature']
LEADS=[1,2,6]
FUTURE=[f'future_{variable}_{lead}' for variable in VARIABLES for lead in LEADS]
COVARIATES=['id','timestamp','household_id',*VARIABLES]
FOLDS={'april':('2017-04-01','2017-05-01'),'september':('2017-09-01','2017-10-01')}
ROUNDS=1800
THREADS=3

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==value,str(path)
    else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def array(path,value,replay):
    if replay:np.testing.assert_array_equal(np.load(path),value)
    else:assert not path.exists();np.save(path,value)

def anchor(x):
    midpoint=(x.Indoor_CoolSetpoint+x.Indoor_HeatSetpoint)/2
    return x.thermal_tau72_gain10_state.fillna(midpoint).fillna(72).to_numpy()

def supplied_leads(supplied,query,end):
    """Exact same-house/time lookup, bounded by the supplied batch end."""
    boundary=pd.Timestamp(end)
    if boundary.tzinfo is None:boundary=boundary.tz_localize('UTC')
    source=supplied.loc[supplied.timestamp.lt(boundary),COVARIATES].copy()
    assert not source.duplicated(['household_id','timestamp']).any()
    lookup=source.set_index(['household_id','timestamp']);values={}
    for variable in VARIABLES:
        for lead in LEADS:
            future_time=query.timestamp+pd.Timedelta(minutes=30*lead)
            key=pd.MultiIndex.from_arrays([query.household_id,future_time])
            result=lookup[variable].reindex(key).to_numpy(dtype='float32',copy=True)
            result[future_time.ge(boundary).to_numpy()]=np.nan
            values[f'future_{variable}_{lead}']=result
    return pd.DataFrame(values,index=query.index)

def selfcheck():
    rows=[]
    for hh in [1,2]:
        for step in range(20):
            if hh==1 and step==5:continue
            rows.append({'id':hh*100+step,'household_id':hh,'timestamp':pd.Timestamp('2017-04-01',tz='UTC')+pd.Timedelta(minutes=30*step),
                         'Indoor_CoolSetpoint':float(70+step+hh),'Indoor_HeatSetpoint':float(60+step+hh),'Outdoor_Temperature':float(40+step+hh),'indoor_temperature':1e6})
    raw=pd.DataFrame(rows);boundary=pd.Timestamp('2017-04-01 05:00',tz='UTC');query=raw.loc[raw.timestamp.lt(boundary)].copy()
    expected=supplied_leads(raw,query,boundary)
    np.testing.assert_equal(expected.to_numpy(),supplied_leads(raw.loc[raw.timestamp.lt(boundary)],query,boundary).to_numpy())
    changed=raw.copy();changed.indoor_temperature=-1e6
    pd.testing.assert_frame_equal(expected,supplied_leads(changed,query,boundary))
    changed.loc[changed.timestamp.ge(boundary),VARIABLES]=-1000.
    pd.testing.assert_frame_equal(expected,supplied_leads(changed,query,boundary))
    shuffled=query.sample(frac=1,random_state=123)
    pd.testing.assert_frame_equal(expected.sort_index(),supplied_leads(raw.sample(frac=1,random_state=4),shuffled,boundary).sort_index())
    one=query.loc[query.household_id.eq(1)&query.timestamp.eq(pd.Timestamp('2017-04-01 02:00',tz='UTC'))]
    gap=supplied_leads(raw,one,boundary)
    assert np.isnan(gap.future_Indoor_CoolSetpoint_1.iloc[0]) and gap.future_Indoor_CoolSetpoint_2.iloc[0]==77.
    q=query.loc[query.household_id.eq(1)&query.timestamp.eq(pd.Timestamp('2017-04-01 00:30',tz='UTC'))]
    before=supplied_leads(raw,q,boundary);changed=raw.copy()
    changed.loc[changed.timestamp.gt(q.timestamp.iloc[0]+pd.Timedelta(hours=3)),VARIABLES]=999.
    pd.testing.assert_frame_equal(before,supplied_leads(changed,q,boundary))
    changed.loc[changed.household_id.eq(2),VARIABLES]=-999.
    pd.testing.assert_frame_equal(before,supplied_leads(changed,q,boundary))
    return {'no_target_dependence':True,'exclusive_horizon_equals_physical_truncation':True,'beyond3hour_covariates_invariant':True,
            'same_household_only':True,'elapsed_time_gap_semantics':True,'arbitrary_row_order':True}

def controls(fold):
    base=f'experiments/results/global/thermal_residual/{fold}'
    return {'ids':f'{base}_ids.npy','old_component':f'{base}_indoor_temperature.npy','old_model':f'{base}_indoor_temperature.txt',
            'old_metadata':f'{base}_indoor_temperature.json','baseline':f'experiments/results/neural/{fold}_frozen_v3_development.npy',
            'baseline_ids':f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy',
            'available':f'experiments/results/per_household/fixed220/{fold}_available.npy',
            'local_ids':f'experiments/results/per_household/fixed220/{fold}_id.npy'}

def prepare():
    check=selfcheck();recipe=json.loads((ROOT/'experiments/recipes/frozen_v4.json').read_text());spec=recipe['components'][KEY]
    assert spec['rounds']==ROUNDS and len(spec['features'])==141 and spec['anchor']=='thermal'
    cfg=recipe['targets']['indoor_temperature']
    assert cfg['local_weight']==.1 and recipe['neural']['weights'][0]==.25
    assert next(m['weight'] for m in cfg['members'] if m['component']==KEY)==.75
    paths={fold:controls(fold) for fold in FOLDS};files=[Path(__file__),ROOT/'experiments/recipes/frozen_v4.json',ROOT/'experiments/global_search.py',
        ROOT/'experiments/indoor_thermal_extension.py',ROOT/'train_optimized.py',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files.extend(CACHE/name for name in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl'])
    for mapping in paths.values():files.extend(ROOT/path for path in mapping.values())
    for fold in FOLDS:
        old=json.loads((ROOT/paths[fold]['old_metadata']).read_text())
        assert old['features']==spec['features'] and old['best_iteration']==ROUNDS and old['max_rounds']==ROUNDS
        assert {k:v for k,v in old['parameters'].items() if k!='num_threads'}=={k:v for k,v in spec['parameters'].items() if k!='num_threads'}
    raw=pd.read_pickle(CACHE/'train.pkl');cached=pd.read_pickle(CACHE/'extra_features_train.pkl')[FUTURE]
    real={}
    for fold,(start,end) in FOLDS.items():
        cutoff=pd.Timestamp(start,tz='UTC');boundary=pd.Timestamp(end,tz='UTC')
        fm=raw.timestamp.lt(cutoff);vm=raw.timestamp.ge(cutoff)&raw.timestamp.lt(boundary)
        fit_cov=raw.loc[fm,COVARIATES];valid_cov=raw.loc[vm,COVARIATES]
        supplied=raw.loc[raw.timestamp.lt(boundary),COVARIATES]
        fit_leads=supplied_leads(fit_cov,fit_cov,cutoff);valid_leads=supplied_leads(supplied,valid_cov,boundary)
        summary={}
        for column in FUTURE:
            lead=int(column.rsplit('_',1)[1]);dt=pd.Timedelta(minutes=30*lead)
            expected_fit=cached.loc[fm,column].copy();outside_fit=fit_cov.timestamp.add(dt).ge(cutoff).to_numpy();expected_fit.iloc[np.flatnonzero(outside_fit)]=np.nan
            expected_valid=cached.loc[vm,column].copy();outside_valid=valid_cov.timestamp.add(dt).ge(boundary).to_numpy();expected_valid.iloc[np.flatnonzero(outside_valid)]=np.nan
            np.testing.assert_array_equal(expected_fit,fit_leads[column]);np.testing.assert_array_equal(expected_valid,valid_leads[column])
            summary[column]={'fit_cutoff_masked_rows':int(outside_fit.sum()),'query_end_masked_rows':int(outside_valid.sum()),'exact_existing_cache_with_separate_boundary_masks':True}
        real[fold]=summary
    plan={'declared_utc':json.loads((OUT/'plan.json').read_text())['declared_utc'] if (OUT/'plan.json').exists() else datetime.now(timezone.utc).isoformat(),
        'hypothesis':'Supplied short future setpoints/weather may add endpoint or recovery information to the strong causal thermal-residual indoor head.',
        'candidate_count':1,'target':'indoor_temperature','rounds':ROUNDS,'threads':THREADS,'features':spec['features']+FUTURE,
        'parameters':dict(spec['parameters'],num_threads=THREADS),'categorical_features':spec['categorical_features'],'anchor':'Unchanged causal tau72_gain10, setpoint midpoint, then72 fallback.',
        'folds':FOLDS,'controls':paths,'fixed_ensemble':{'thermal_member_weight':.75,'local_when_available':.1,'neural_weight':.25,
            'replacement':'baseline + .75*.75*(1-.1*local_available)*(new_thermal-old_thermal)'},
        'control':'Existing matched causal141-feature 1800-round thermal head and its saved predictions; independently replay before candidate fitting.',
        'baseline_scope':'S09 indoor development analogue inherited unchanged indoor predictions from frozen_v3_development; not S09 test rows. April other physical head has2477selected rounds, and historical development NN epochs differ from clean fixed-recipe confirmation.',
        'fit_covariates':'Only fitting covariate rows strictly before fitting cutoff enter leads; all leads reaching cutoff or beyond are NaN.',
        'query_covariates':'Known supplied batch covariates strictly before evaluation end; same-house exact timestamps, maximum3hours. No external targets or future targets.',
        'real_data_horizon_checks':real,'selfcheck':check,
        'local_only_rules_assumption':'Complete provided batch covariates assumed available. Official competition rules about supplied leads were not readable or verified; no claim of official permission. No submission path; review before any production/submission.',
        'acceptance':{'each_development_full_indoor_delta_le':0.,'mean_equal_month_weighted_delta_le':-.001,'indoor_weight':.4},
        'failure_policy':'April necessary gate failure stops before September; otherwise both fixedfolds. No lead/round/weight rescue. No confirmation or production without separate declaration.',
        'if_pass':'Separate winter-first and fixed extra-month/full-horizon protocol. Winter fitApr-Sep only; no Q1 target in fitting.',
        'Q1_future_protocol':'Keep each calendar-month prediction horizon for exact February comparison to winter; label this monthly-batch protocol explicitly. If evaluating a whole-quarter batch, additionally store separate quarter-horizon outputs and boundary differences; never claim all February predictions exact across different horizons.',
        'limitations':['Development months repeatedly reused, not independent holdout.','Feature_fraction=.9 changes sampling when150 replaces141features; cannot assign all differences causally to future information.','Supplied observed future weather in this batch is not an operational real-time weather forecast.'],
        'source_sha256':{str(path.relative_to(ROOT)):sha(path) for path in sorted(set(files))}}
    save(OUT/'plan.json',plan);print(json.dumps({'prepared':True,'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),'real_horizon_checks_passed':True,'selfcheck':check},indent=2))

def load_data(plan):
    raw=pd.read_pickle(CACHE/'train.pkl');base=pd.read_pickle(CACHE/'train_features.pkl');extra=pd.read_pickle(CACHE/'extra_features_train.pkl');thermal=pd.read_pickle(CACHE/'thermal_features_train.pkl')
    assert raw.index.equals(base.index) and raw.index.equals(extra.index) and raw.index.equals(thermal.index)
    causal=pd.concat([base,extra.loc[:,~extra.columns.str.startswith('future_')],thermal],axis=1)
    assert list(causal.columns)==plan['features'][:-9]
    return raw,causal

def run(replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan=json.loads((OUT/'plan.json').read_text());assert plan['rounds']==ROUNDS and plan['threads']==THREADS
    for path,digest in plan['source_sha256'].items():assert sha(ROOT/path)==digest,path
    if replay:
        def forbidden(*args,**kwargs):raise RuntimeError('Training forbidden in replay')
        lgb.train=forbidden
    raw,causal=load_data(plan);reports={}
    for fold,(start,end) in FOLDS.items():
        cutoff=pd.Timestamp(start,tz='UTC');boundary=pd.Timestamp(end,tz='UTC');fm=raw.timestamp.lt(cutoff);vm=raw.timestamp.ge(cutoff)&raw.timestamp.lt(boundary)
        observed=fm&raw.indoor_temperature.notna();valid=raw.loc[vm].reset_index(drop=True);fit_cov=raw.loc[fm,COVARIATES];query_cov=raw.loc[vm,COVARIATES]
        fit_extra=supplied_leads(fit_cov,fit_cov,cutoff);valid_extra=supplied_leads(raw.loc[raw.timestamp.lt(boundary),COVARIATES],query_cov,boundary)
        xf=pd.concat([causal.loc[fm],fit_extra],axis=1).loc[observed]
        xv=pd.concat([causal.loc[vm],valid_extra],axis=1)
        assert list(xf.columns)==list(xv.columns)==plan['features'] and len(xf)==int(observed.sum())
        p=plan['controls'][fold]
        for key in ['ids','baseline_ids','local_ids']:np.testing.assert_array_equal(np.load(ROOT/p[key]),valid.id.to_numpy())
        old=np.load(ROOT/p['old_component']);baseline=np.load(ROOT/p['baseline'])[:,0].astype(float);available=np.load(ROOT/p['available'])[:,0]
        counts=raw.loc[observed].groupby('household_id').size();expected_available=valid.household_id.map(counts).fillna(0).ge(672).to_numpy()
        np.testing.assert_array_equal(available,expected_available)
        offset=anchor(causal.loc[vm]);old_model=lgb.Booster(model_file=str(ROOT/p['old_model']))
        assert old_model.current_iteration()==ROUNDS and old_model.feature_name()==plan['features'][:-9]
        np.testing.assert_array_equal(old,old_model.predict(causal.loc[vm],num_threads=THREADS)+offset);del old_model
        labels=raw.loc[observed,'indoor_temperature'].to_numpy()-anchor(causal.loc[observed]);assert np.isfinite(labels).all()
        directory=OUT/fold;directory.mkdir(parents=True,exist_ok=True);model_path=directory/'model.txt';started=time.monotonic()
        contract={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_sha256':ah(raw.loc[fm,'id'].to_numpy()),'fit_labels_sha256':ah(raw.loc[fm,'indoor_temperature'].to_numpy()),
            'observed_fit_ids_sha256':ah(raw.loc[observed,'id'].to_numpy()),'residual_training_labels_sha256':ah(labels),'evaluation_ids_sha256':ah(valid.id.to_numpy()),
            'fit_design_sha256':ah(xf.to_numpy()),'evaluation_design_sha256':ah(xv.to_numpy()),'feature_count':len(xf.columns),'training_rows':len(labels),'fixed_rounds':ROUNDS,'no_validation_in_fit':True}
        if not replay:
            assert not model_path.exists()
            dataset=lgb.Dataset(xf,label=labels,categorical_feature=plan['categorical_features'])
            model=lgb.train(plan['parameters'],dataset,num_boost_round=ROUNDS,callbacks=[lgb.log_evaluation(500)])
            assert model.current_iteration()==ROUNDS
            first=model.predict(xv,num_threads=THREADS)+offset;model.save_model(str(model_path));del dataset,model
            save(directory/'manifest.json',{'contract':contract,'model_sha256':sha(model_path)})
        manifest=json.loads((directory/'manifest.json').read_text());assert manifest['contract']==contract and sha(model_path)==manifest['model_sha256']
        model=lgb.Booster(model_file=str(model_path));assert model.current_iteration()==ROUNDS and model.feature_name()==plan['features']
        component=model.predict(xv,num_threads=THREADS)+offset
        if not replay:np.testing.assert_array_equal(first,component)
        coefficient=.75*.75*(1-.1*available);candidate=baseline+coefficient*(component-old);assert np.isfinite(candidate).all()
        for name,value in [('ids',valid.id.to_numpy()),('component',component),('old_component',old),('baseline',baseline),('candidate',candidate),('replacement_coefficient',coefficient)]:array(directory/f'{name}.npy',value,replay)
        truth=valid.indoor_temperature.to_numpy(float);ok=np.isfinite(truth)
        a,b=[float(np.abs(truth[ok]-v[ok]).mean()) for v in [baseline,candidate]]
        c,d=[float(np.abs(truth[ok]-v[ok]).mean()) for v in [old,component]]
        report={'baseline_mae':a,'candidate_mae':b,'indoor_delta':b-a,'weighted_delta':.4*(b-a),'old_component_mae':c,'new_component_mae':d,'component_delta':d-c,
                'observed_rows':int(ok.sum()),'old_causal1800_saved_prediction_replay_exact':True,'local_available_rows':int(available.sum()),'plan_sha256':sha(OUT/'plan.json')}
        save(directory/'metrics.json',report);reports[fold]=report
        if not replay:save(directory/'timing.json',{'fit_save_reload_predict_seconds':time.monotonic()-started})
        print(fold,json.dumps(report),flush=True);del model,xf,xv,component;gc.collect()
        if fold=='april' and b>a:break
    ds=[v['indoor_delta'] for v in reports.values()];mean=.4*float(np.mean(ds));passed=len(ds)==2 and max(ds)<=0 and mean<=-.001
    result={'passed':bool(passed),'completed_folds':list(reports),'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',result)
    if replay:save(OUT/'replay_audit.json',{'passed':True,'training_calls_forbidden':True,'old_causal_head_new_saved_head_arrays_metrics_exact':True})
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['selfcheck','prepare','run','replay']);args=parser.parse_args()
    if args.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif args.mode=='prepare':prepare()
    else:run(args.mode=='replay')
