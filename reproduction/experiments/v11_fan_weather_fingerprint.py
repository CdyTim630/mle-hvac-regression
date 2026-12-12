"""One new representation for the S10 four-state classifier; S11 CDF retained.

Source-only until root signs prefit_review.json. Fingerprints use supplied Q4
outdoor-temperature covariates, deliberately transductive, never targets.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
for k in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ.setdefault(k,'1')
os.environ.setdefault('OMP_NUM_THREADS','3')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_fan_conditional_atoms as common
conf=common.conf;parent=common.parent;old=common.old
sha,ah,save,array=common.sha,common.ah,common.save,common.array
OUT=ROOT/'experiments/results/optimization_v11/fan_weather_fingerprint'
FOLDS={'april':4,'september':9};ROUNDS={'april':196,'september':432}
ADDED=['weather_T_mean','weather_T_std','weather_T_q10','weather_T_q50',
       'weather_T_q90','weather_T_fraction_lt50','weather_T_Q4_day_trend',
       'weather_T_daily_sin','weather_T_daily_cos']
COV=['id','timestamp','household_id','Outdoor_Temperature']
GRID=pd.date_range('2017-10-01','2018-01-01',freq='30min',inclusive='left',tz='UTC')
MIDPOINT=pd.Timestamp('2017-11-16',tz='UTC')

def read(p):return json.loads(Path(p).read_text())
def versions():return {k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}

def covariates():
    raw=pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/test.csv',usecols=COV)
    raw.timestamp=pd.to_datetime(raw.timestamp,utc=True)
    assert raw.id.is_unique and not raw[['household_id','timestamp']].duplicated().any()
    assert len(raw)==883200 and set(raw.timestamp.dt.year)=={2017} and set(raw.timestamp.dt.month)=={10,11,12}
    return raw

def design(times):
    seconds=(times-pd.Timestamp('2017-01-01',tz='UTC')).dt.total_seconds().to_numpy(float)
    daily=seconds/86400
    day=(times-MIDPOINT).dt.total_seconds().to_numpy(float)/(46*86400)
    return np.column_stack([np.ones(len(times)),day,np.sin(2*np.pi*daily),np.cos(2*np.pi*daily)])

def fingerprint(cov):
    # Projection to an explicit allowlist prevents all target/Schedule/setpoint
    # columns, even if passed by a caller, from entering this fit.
    cov=cov[COV].copy();vocab=[];coefficients=[];coverage={}
    for hh,g in cov.groupby('household_id',sort=True):
        assert len(g)==4416 and np.array_equal(np.sort(g.timestamp.to_numpy()),GRID.to_numpy()),'Common complete92day/48grid required'
        y=g.Outdoor_Temperature.to_numpy(float);ok=np.isfinite(y)
        assert ok.sum()>=3975,'At least90percent common-Q4 weather coverage required before any candidate score'
        x=design(g.timestamp)[ok];rank=int(np.linalg.matrix_rank(x));condition=float(np.linalg.cond(x.T@x))
        assert rank==4 and condition<=10.,'Numerically unsupported common-Q4 design'
        beta=np.linalg.lstsq(x,y[ok],rcond=None)[0]
        row=np.array([y[ok].mean(),y[ok].std(ddof=0),*np.quantile(y[ok],[.1,.5,.9],method='linear'),np.mean(y[ok]<50),*beta[1:]])
        assert row.shape==(9,) and np.isfinite(row).all()
        vocab.append(int(hh));coefficients.append(row)
        coverage[str(int(hh))]={'finite_weather_rows':int(ok.sum()),'months':int(g.timestamp.dt.month.nunique()),
            'first_timestamp':str(g.timestamp.min()),'last_timestamp':str(g.timestamp.max()),'normal_condition_number':condition,
            'OLS_design_rank':rank,'max_absolute_OLS_coefficient':float(abs(beta).max()),'OLS_intercept':float(beta[0])}
    return np.asarray(vocab,np.int64),np.asarray(coefficients,float),coverage

def augment(x,households,vocab,coefficients):
    assert list(x.columns)==read(conf.PAR/'plan.json')['features'] and len(x.columns)==142
    at=np.searchsorted(vocab,np.asarray(households,np.int64));safe=at.clip(0,len(vocab)-1)
    known=(at<len(vocab))&(vocab[safe]==np.asarray(households,np.int64))
    values=coefficients[safe].astype(np.float32);values[~known]=np.nan
    result=x.copy()
    for i,name in enumerate(ADDED):result[name]=values[:,i]
    assert len(result.columns)==151 and not np.isinf(result.to_numpy()).any()
    return result

def selfcheck():
    times=pd.Series(GRID)
    beta=np.array([55.,5.,2.,-3.]);x=design(times);y=x@beta
    synthetic=pd.DataFrame({'id':np.arange(len(times)),'timestamp':times,'household_id':7,'Outdoor_Temperature':y})
    vocab,got,coverage=fingerprint(synthetic)
    np.testing.assert_allclose(got[0,-3:],beta[1:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(got[0,:6],[y.mean(),y.std(ddof=0),*np.quantile(y,[.1,.5,.9],method='linear'),np.mean(y<50)],atol=0,rtol=0)
    poisoned=synthetic.assign(fan_energy=np.nan,cooling_energy=1e100,heating_energy=-np.inf,indoor_temperature=-1e100,Schedule='poison')
    v2,b2,c2=fingerprint(poisoned);np.testing.assert_array_equal(vocab,v2);np.testing.assert_array_equal(got,b2);assert coverage==c2
    empty=pd.DataFrame(np.zeros((3,142),np.float32),columns=read(conf.PAR/'plan.json')['features'])
    augmented=augment(empty,np.array([7,999,7]),vocab,got)
    pd.testing.assert_frame_equal(augmented.iloc[:,:142],empty,check_exact=True)
    assert augmented.iloc[1,-9:].isna().all();np.testing.assert_array_equal(augmented.iloc[0,-9:],augmented.iloc[2,-9:])
    incomplete=synthetic.iloc[:-1]
    try:fingerprint(incomplete)
    except AssertionError:pass
    else:raise AssertionError('Incomplete Q4 grid accepted')
    scope=pd.DataFrame({'timestamp':pd.to_datetime(['2017-03-31','2017-04-01'],utc=True),'fan_energy':[1.,np.nan]})
    mask=fit_mask(scope,4);scope.loc[1,'fan_energy']=30.;np.testing.assert_array_equal(fit_mask(scope,4),mask)
    return {'passed':True,'synthetic_only':True,'known_trend_daily_coefficient_recovery_atol':1e-10,
        'six_moments_exact':True,'incomplete_Q4_grid_rejected':True,
        'all_target_and_other_columns_ignored_exact':True,'unknown_household_all9missing':True,
        'original142_features_exact':True,'fixed9numeric_descriptors':True,'fit_prefix_before_labels_and_held_label_presence_invariant':True}

def verify(plan):
    assert plan['versions']==versions()
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p

def fit_mask(raw,month):
    prefix=raw.timestamp.dt.month<month
    finite=np.isfinite(raw.loc[prefix,'fan_energy'].to_numpy(float))
    mask=pd.Series(False,index=raw.index);mask.loc[prefix]=finite
    return mask

def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/classifier.txt'))
    review=read(OUT/'prefit_review.json');assert review['approved'] and review['candidate_source_sha256']==sha(__file__)
    parity=read(conf.PAR/'plan.json');parameters=dict(parity['parameters'],num_threads=3)
    assert parameters['objective']=='multiclass' and parameters['num_class']==4
    assert parity['rounds']==ROUNDS
    plan={'base_features':parity['features'],'features':parity['features']+ADDED,
        'categorical_features':parity['categorical_features'],'parameters':parameters}
    raw,x=common.load_data(plan);weather=covariates();vocab,beta,coverage=fingerprint(weather)
    assert set(vocab)==set(raw.household_id.unique()) and len(vocab)==200
    xf=augment(x,raw.household_id.to_numpy(),vocab,beta);preflight={}
    files=[Path(__file__),Path(common.__file__),Path(conf.__file__),Path(parent.__file__),Path(old.__file__),
        ROOT/'experiments/v9_distribution_pool.py',conf.PAR/'plan.json',conf.OUT/'plan.json',parent.OUT/'plan.json',
        OUT/'prefit_review.json',ROOT/'experiments/v11_weather_fingerprint_diagnostic.py',
        ROOT/'experiments/results/optimization_v11/weather_fingerprint_feasibility/plan.json',
        ROOT/'experiments/results/optimization_v11/weather_fingerprint_feasibility/description.json']
    files += [ROOT/'ntu-115-1-ml-learning-tech-reg-game'/f'{part}.csv' for part in ['train','test']]
    files += [ROOT/'experiments/cache'/name for name in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    for fold,month in FOLDS.items():
        c=common.control(raw,fold);fm=fit_mask(raw,month)
        vm=raw.timestamp.dt.month.eq(month);assert vm.equals(c['query_mask'])
        preflight[fold]={'fit_rows':int(fm.sum()),'query_rows':int(vm.sum()),'features':151,
            'fit_ids_sha256':ah(raw.loc[fm,'id'].to_numpy()),'fit_fan_sha256':ah(raw.loc[fm,'fan_energy'].to_numpy(float)),
            'fit_design_sha256':ah(xf.loc[fm].to_numpy()),'query_design_sha256':ah(xf.loc[vm].to_numpy())}
        files+=conf.paths(fold)
        files += [conf.OUT/fold/name for name in ['ids.npy','candidate.npy','raw_candidate.npy','query_support.npy','query_weight.npy','segments.json','replay.json','input_manifest.json']]
        files += [conf.OUT/f'independent_{fold}_audit.json']
        assert read(conf.OUT/fold/'replay.json')['passed'] and read(conf.OUT/f'independent_{fold}_audit.json')['passed']
    check=selfcheck();array(OUT/'weather_households.npy',vocab);array(OUT/'weather_coefficients.npy',beta);save(OUT/'weather_coverage.json',coverage)
    files += [OUT/name for name in ['weather_households.npy','weather_coefficients.npy','weather_coverage.json']]
    plan.update({'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'rounds':ROUNDS,
        'hypothesis':'Add9continuous climate/station signatures to S10 four-state classifier so household information can share across climates rather than categoricalHH alone.',
        'adaptive_history':'Chosen after S11Public1.61065 and previous fan candidate rejections. One covariates-only fixed station/fingerprint diagnostic exists; no held newcandidate scores selected features/rounds/weights.',
        'fingerprint_scope':'Transductive commoncomplete Oct-Dec2017 suppliedtest Outdoor_Temperature covariates only; rawCSVusecols explicit4. Includes future suppliedweather beyond each validation month, deliberately not claimed causal/online.',
        'fingerprint_design':ADDED,'fingerprint_min_finite_rows':3975,'common_Q4_grid_rows_per_HH':4416,
        'fingerprint_definition':'Tmean/popstd/q10/q50/q90/fractionT<50 computed finiteweatheronly; qlinear. OLS T~1+dayTrend+sin24h+cos24h uses finiteweather, dayTrend=(timestamp-Nov16UTC)/(46days); coefficients3nonintercept. Rank4 and normalcondition<=10 required. No scaling, no ridge.',
        'pre_score_covariate_design_revision':'All-year9harmonic ridge1e-6 source-only preflight showed coefficient686.68/intercept−548.90 from unequalcoverage; nevercandidateplan/fit/predict/score. Root fixedthis9descriptordesign beforeanycandidateoutcome; no target-basedcolumnchoice.',
        'same_winter_Q1':'A later confirmation must reuse exact same common-Q4weather descriptors, winter classifier and histogram; February arrays exact.',
        'fit':'Finite fan labels strictly before each held month. 151features=originalS10 142 plus9 numeric fingerprint descriptors castfloat32; no newscale/imputer. OriginalcategoricalHH/Schedule preserved.',
        'classifier':'SameS10fourstates F0/F5/interior/F30. Matched originalS10rounds April196/September432,4trees periteration; originalS10params3threads. Only9featureschange. No validation dataset/earlystopping/classweights/newprobabilityblend.',
        'decoder':'Directly replace S10 fourstatep by new4p inside the exact existing S11CDF; all basefan/5q/C/Hp/q/tables/support confidence w=.5n/(n+672)/atom-awaremedian/quartergrid unchanged. Other3targets unchanged.',
        'unknown_household':'Fingerprint lookup missing produces9NaN; originalnativecategoricalhandling and S11n0 weight. At n0 newS10p can still change prediction; do not falsely claim originalS10exactfallback.',
        'gates':{'each_fan_delta_vs_confidence_le':0.,'mean_equal_month_weighted_delta_le':-.001,'fan_weight':.2},
        'order':list(FOLDS),'failure_policy':'Aprilworsening stopsSeptember; devfailure stopsconfirmation/fullCSV. No coefficient/feature/round/blend rescue afterscores.',
        'confirmation_if_pass':{'separate_source_plan_required':True,'match_samefold_originalS10_classifier_rounds':True,'expected_winter_and_forward_rounds':432,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'Q1overall_delta_lt':0.,'each_Q1_month_delta_le':.01,'Februaryexact':True},
        'preflight':preflight,'weather_households':len(vocab),'weather_coefficients_shape':list(beta.shape),
        'max_normal_condition_number':max(v['normal_condition_number'] for v in coverage.values()),
        'max_absolute_coefficient':float(abs(beta).max()),'selfcheck':check,'versions':versions(),
        'limitations':['Climate is not HVAC equipment identity; no target-sharing evidence established.','CommonQ4weather can share climate but cannot reveal the full annual climatology or location.','Supplied-future-weather transductive representation differs from live deployment.','Reused validation months are adaptive, not pristine.','OriginalC/H marginal/coupling/upper-tail assumptions unchanged.'],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}})
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);save(OUT/'selfcheck.json',check)
    print('PREPARED_NO_FIT',sha(OUT/'plan.json'),'SOURCE',sha(__file__),'condition',plan['max_normal_condition_number'],'maxcoef',plan['max_absolute_coefficient'],flush=True)

def run(fold,replay=False):
    plan=read(OUT/'plan.json');verify(plan);assert 'torch' not in sys.modules
    rounds=ROUNDS[fold];assert plan['rounds']==ROUNDS
    def forbidden(*a,**kw):raise AssertionError('Oldhist fitting prohibited')
    old.fit_tables=forbidden
    if fold=='september':assert read(OUT/'april/metrics.json')['overall']['fan_delta_vs_confidence']<=0
    raw,x=common.load_data(plan);weather=covariates();vocab,beta,coverage=fingerprint(weather)
    np.testing.assert_array_equal(vocab,np.load(OUT/'weather_households.npy'));np.testing.assert_array_equal(beta,np.load(OUT/'weather_coefficients.npy'));assert coverage==read(OUT/'weather_coverage.json')
    x=augment(x,raw.household_id.to_numpy(),vocab,beta);c=common.control(raw,fold,rebuild=True)
    month=FOLDS[fold];fm=fit_mask(raw,month);vm=c['query_mask']
    fitx=x.loc[fm];queryx=x.loc[vm];y=raw.loc[fm,'fan_energy'].to_numpy(float)
    label=np.where(y==0,0,np.where(y==5,1,np.where(y==30,3,2))).astype(np.int32)
    contract={'plan_sha256':sha(OUT/'plan.json'),'features':plan['features'],'categorical_features':plan['categorical_features'],
        'parameters':plan['parameters'],'rounds':rounds,'fit_ids_sha256':ah(raw.loc[fm,'id'].to_numpy()),'fit_fan_sha256':ah(y),
        'fourstate_labels_sha256':ah(label),'fit_design_sha256':ah(fitx.to_numpy()),'query_design_sha256':ah(queryx.to_numpy()),
        'fit_rows':len(y),'class_counts':np.bincount(label,minlength=4).tolist(),'no_validation_dataset':True}
    for key in ['fit_ids_sha256','fit_fan_sha256','fit_design_sha256','query_design_sha256']:assert contract[key]==plan['preflight'][fold][key]
    d=OUT/fold;d.mkdir(parents=True,exist_ok=True);path=d/'classifier.txt';meta=d/'classifier.json'
    import lightgbm as lgb
    if replay:
        def forbidden_fit(*a,**kw):raise AssertionError('Replay forbids native training')
        lgb.train=forbidden_fit;assert (d/'metrics.json').exists()
    direct=None;tick=time.monotonic()
    if not replay:
        assert not path.exists() and not meta.exists(),'No implicit overwrite/resume'
        ds=lgb.Dataset(fitx,label=label,categorical_feature=plan['categorical_features']);print('FIT',fold,len(y),151,rounds,flush=True)
        direct=lgb.train(plan['parameters'],ds,num_boost_round=rounds)
        assert direct.current_iteration()==rounds and direct.num_trees()==4*rounds
        direct.save_model(str(path));save(meta,{'contract':contract,'model_sha256':sha(path),'actual_iterations':rounds,'actual_trees':4*rounds});del ds
    stored=read(meta);assert stored['contract']==contract and stored['model_sha256']==sha(path)
    loaded=lgb.Booster(model_file=str(path));assert loaded.feature_name()==plan['features'] and loaded.current_iteration()==rounds and loaded.num_trees()==4*rounds
    probability=loaded.predict(queryx,num_threads=3)
    if direct is not None:np.testing.assert_array_equal(probability,direct.predict(queryx,num_threads=3))
    assert probability.shape==(len(queryx),4) and np.isfinite(probability).all() and (probability>=0).all();np.testing.assert_allclose(probability.sum(1),1,rtol=0,atol=2e-12)
    fan=dict(c['fan']);fan['p']=probability
    prediction,segments=conf.predict(c['context'],c['energy'],fan,c['tables'],c['weight']);candidate=np.rint(prediction*4)/4
    assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=30)).all()
    for name,a in [('fit_ids',raw.loc[fm,'id'].to_numpy()),('fit_fan',y),('fourstate_labels',label),('ids',c['ids']),('probability',probability),('query_support',c['support']),('query_weight',c['weight']),('raw_candidate',prediction),('candidate',candidate),('baseline',c['baseline'])]:
        if replay:assert (d/f'{name}.npy').exists()
        array(d/f'{name}.npy',a)
    save(d/'segments.json',segments)
    # First held target access, after complete saved probabilities and predictions.
    truth=raw.loc[vm,'fan_energy'].to_numpy(float);temp=raw.loc[vm,'Outdoor_Temperature'].to_numpy(float);finite=np.isfinite(truth);metrics={}
    for name,take in {'overall':finite,'cold_lt50':finite&(temp<50),'extreme_le30':finite&(temp<=30),'unseen':finite&(c['support']==0),'truth0':truth==0,'truth5':truth==5,'truth30':truth==30}.items():
        if not take.any():continue
        a,b=[float(abs(truth[take]-p[take]).mean()) for p in [c['baseline'],candidate]]
        metrics[name]={'rows':int(take.sum()),'confidence_mae':a,'candidate_mae':b,'fan_delta_vs_confidence':b-a,'weighted_delta':.2*(b-a)}
    save(d/'metrics.json',metrics);verify(plan)
    completed=[f for f in FOLDS if (OUT/f/'metrics.json').exists()];deltas={f:read(OUT/f/'metrics.json')['overall']['fan_delta_vs_confidence'] for f in completed}
    if max(deltas.values())>0 or len(completed)==2:
        mean=.2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json',{'passed':len(completed)==2 and max(deltas.values())<=0 and mean<=-.001,'completed_folds':completed,'fan_deltas_vs_confidence':deltas,'mean_weighted_delta':mean,'production_eligible':False})
    if replay:save(d/'replay.json',{'passed':True,'native_training_calls_forbidden':True,'all_saved_model_probabilities_descriptors_arrays_CDF_metrics_exact':True})
    else:save(d/'timing.json',{'seconds':time.monotonic()-tick,'saved_reloaded_probability_exact':True})
    print(fold,json.dumps(metrics['overall']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['selfcheck','prepare','run']);p.add_argument('--fold',choices=FOLDS,default='april');p.add_argument('--replay',action='store_true');a=p.parse_args()
    if a.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif a.mode=='prepare':prepare()
    else:run(a.fold,a.replay)
