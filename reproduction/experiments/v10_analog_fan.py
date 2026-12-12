"""Fixed household-local nearest-weather fan distributions, no target lags."""
from pathlib import Path
from datetime import datetime, timezone
import os
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys, json, hashlib, argparse, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.v10_fan_cdf_math import mix_median
OUT=ROOT/'experiments/results/optimization_v10/analog_fan'
CACHE=ROOT/'experiments/cache'
FOUR=ROOT/'experiments/results/optimization_v7/fan_four_mass/development'
BASE=ROOT/'experiments/results/hurdle/base'
POOL=ROOT/'experiments/results/optimization_v9/distribution_pool'
FOLDS={'april':4,'september':9}
SCALES={'Indoor_CoolSetpoint':4.,'Indoor_HeatSetpoint':4.,'Outdoor_Temperature':10.,'Outdoor_Humidity':25.,
        'Indoor_CoolSetpoint_ewm_6':4.,'Indoor_HeatSetpoint_ewm_6':4.,'Outdoor_Temperature_ewm_24':10.,
        'thermal_tau72_gain10_state':4.,'thermal_tau72_gain10_cooldemand':4.,'thermal_tau72_gain10_heatdemand':4.,
        'thermal_tau6_gain0_state':4.,'Outdoor_Temperature_change_1':5.,'hour_sin':1.,'hour_cos':1.,'weekend':1.,'half_hour_slot':1.}
CONFIG={'neighbors':128,'local_minimum_labels':672,'global_cap_per_household':512,'seed':20261015,'mixture_weight':.25,'query_batch_size':2048,'threads':3}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for b in iter(lambda:s.read(1048576),b''):h.update(b)
    return h.hexdigest()


def ah(x):
    a=np.ascontiguousarray(x);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==value,str(path)
    else:path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def array(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():np.testing.assert_array_equal(np.load(path),value)
    else:np.save(path,value)


def features(raw):
    x=pd.read_pickle(CACHE/'train_features.pkl');e=pd.read_pickle(CACHE/'extra_features_train.pkl');t=pd.read_pickle(CACHE/'thermal_features_train.pkl')
    assert raw.index.equals(x.index) and raw.index.equals(e.index) and raw.index.equals(t.index)
    x=pd.concat([x,e.loc[:,~e.columns.str.startswith('future_')],t],axis=1)
    x['half_hour_slot']=raw.timestamp.dt.minute.eq(30).astype('float32')
    return x[list(SCALES)]


def encode(x,schedule,medians):
    a=x.to_numpy(float);missing=~np.isfinite(a)
    # Fixed physical scales; only imputation medians are estimated on fitting rows.
    a=np.where(missing,np.asarray(medians)[None,:],a)
    a=(a-np.asarray(medians)[None,:])/np.array(list(SCALES.values()))[None,:]
    z=schedule.fillna('missing').astype(str)
    onehot=np.column_stack([z.eq('Home'),z.eq('Sleep'),z.eq('Away'),z.eq('missing'),~z.isin(['Home','Sleep','Away','missing'])]).astype(float)
    out=np.ascontiguousarray(np.column_stack([a,missing.astype(float),onehot]))
    assert np.isfinite(out).all()
    return out


def build_bundle(raw,x,fitmask):
    rng=np.random.default_rng(CONFIG['seed']); observed=fitmask & raw.fan_energy.notna().to_numpy()
    positions=np.flatnonzero(observed); fit=raw.loc[observed]
    median=np.nanmedian(x.loc[fitmask].to_numpy(float),axis=0);median=np.where(np.isfinite(median),median,0.)
    design=encode(x.loc[observed],fit.Schedule,median)
    labels=np.rint(fit.fan_energy.to_numpy(float)*4).astype('int16')
    assert ((labels>=0)&(labels<=120)).all() and np.equal(labels,fit.fan_energy.to_numpy()*4).all()
    h=fit.household_id.to_numpy(); indexes={}; global_positions=[]
    for home in np.unique(h):
        rows=np.flatnonzero(h==home)
        global_positions.extend(rng.choice(rows,size=min(len(rows),CONFIG['global_cap_per_household']),replace=False).tolist())
        if len(rows)>=CONFIG['local_minimum_labels']:
            indexes[int(home)]={'rows':rows,'index':NearestNeighbors(n_neighbors=CONFIG['neighbors'],algorithm='kd_tree',leaf_size=40,n_jobs=CONFIG['threads']).fit(design[rows])}
    rows=np.sort(np.array(global_positions,dtype=int))
    indexes[0]={'rows':rows,'index':NearestNeighbors(n_neighbors=min(CONFIG['neighbors'],len(rows)),algorithm='kd_tree',leaf_size=40,n_jobs=CONFIG['threads']).fit(design[rows])}
    return {'medians':median,'labels':labels,'positions':positions,'indexes':indexes,'design_sha256':ah(design),
            'fit_observed_ids_sha256':ah(fit.id.to_numpy()),'fit_observed_labels_sha256':ah(fit.fan_energy.to_numpy()),
            'fit_all_ids_sha256':ah(raw.loc[fitmask,'id'].to_numpy()),'configuration':CONFIG,'scales':SCALES}


def predict(bundle,x,query):
    design=encode(x,query.Schedule,bundle['medians']);h=query.household_id.to_numpy()
    key=np.array([int(v) if int(v) in bundle['indexes'] else 0 for v in h]);prob=np.zeros((len(query),121),dtype='float32')
    neighbors=np.full((len(query),CONFIG['neighbors']),-1,dtype='int32')
    for group in np.unique(key):
        record=bundle['indexes'][int(group)];rows=np.flatnonzero(key==group)
        for start in range(0,len(rows),CONFIG['query_batch_size']):
            ix=rows[start:start+CONFIG['query_batch_size']]
            local=record['index'].kneighbors(design[ix],return_distance=False)
            fitpositions=record['rows'][local]; labels=bundle['labels'][fitpositions]
            neighbors[ix,:labels.shape[1]]=bundle['positions'][fitpositions]
            counts=np.zeros((len(ix),121),dtype='float32')
            np.add.at(counts,(np.repeat(np.arange(len(ix)),labels.shape[1]),labels.ravel()),1.)
            prob[ix]=counts/labels.shape[1]
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    np.testing.assert_allclose(prob.sum(1),1.,rtol=0,atol=1e-6)
    return prob,neighbors


def selfcheck():
    x=pd.DataFrame(np.zeros((3,len(SCALES))),columns=SCALES);x.iloc[0,0]=np.nan
    s=pd.Series(['Home','unseen',None]);e=encode(x,s,np.zeros(len(SCALES)))
    assert e.shape==(3,2*len(SCALES)+5) and e[0,len(SCALES)]==1 and e[1,-1]==1 and e[2,-2]==1
    np.testing.assert_array_equal(e[[2,0]],encode(x.iloc[[2,0]],s.iloc[[2,0]],np.zeros(len(SCALES))))
    return {'missing_imputation_indicator':True,'unknown_schedule_other':True,'row_order_equivariance':True}


def prepare():
    files=[Path(__file__),ROOT/'experiments/v10_fan_cdf_math.py']+[CACHE/n for n in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    for fold in FOLDS:
        files += [FOUR/fold/(n+'.npy') for n in ['ids','probability','quantiles']]+[BASE/f'{fold}_id.npy']
        files += [BASE/f'{fold}_fan_energy_{n}.npy' for n in ['probability','quantiles']]+[POOL/f'development/{fold}/cdf75.npy']
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'hypothesis':'Household-local empirical fan distributions at similar supplied thermal/weather/schedule states may complement globally boosted parametric heads.',
          'config':CONFIG,'fixed_physical_scales':SCALES,'imputation':'Fit-only numeric medians, missing indicators; no clipping. Schedule fixed5groups.',
          'local':'Only same-household fit observations when>=672 finitefanlabels; unknown/short-history falls back to global index sampled<=512observations/fitHH.',
          'no_target_history_or_validation_labels':True,'neighbor_weights':'Uniform128 nearest squared-Euclidean; no distance/recency/hyperparameter search.',
          'baseline':'Same-fold S09 distribution25%base75%four-state; 25%analogCDF +75%S09CDF then leftmedian andnearest.25.',
          'training':'Fit strictly before validation month. Only finite fan fitting labels enter empirical distributions. Local metric physical units fixed, medians fitted on all fitting covariates only.',
          'development':FOLDS,'gates':{'each_fan_delta_le':0.,'mean_weighted_delta_le':-.001},
          'failure_policy':'Stop after April ifnonworse fails; no alternateK/scales/mixture afterscores. Bothdevpass required before winter-first +4forward +samewinterQ1, separately frozen.',
          'limitations':'Previously reused months; nearest-neighbor cannot extrapolate targets beyond available labels, warm-only households still vulnerable. Hypothesis not guarantee of<1.55.',
          'selfcheck':selfcheck(),'versions':{'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
    if (OUT/'plan.json').exists():plan['declared_utc']=json.loads((OUT/'plan.json').read_text())['declared_utc']
    save(OUT/'plan.json',plan);print('FROZEN',sha(OUT/'plan.json'),flush=True)


def run(replay=False):
    plan=json.loads((OUT/'plan.json').read_text());assert plan['config']==CONFIG
    for p,d in plan['source_sha256'].items():assert sha(ROOT/p)==d,p
    if replay:
        def forbidden(*a,**k):raise RuntimeError('Index fitting forbidden in replay')
        NearestNeighbors.fit=forbidden
    raw=pd.read_pickle(CACHE/'train.pkl');x=features(raw);reports={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month).to_numpy();vm=raw.timestamp.dt.month.eq(month).to_numpy()
        valid=raw.loc[vm].reset_index(drop=True);xv=x.loc[vm].reset_index(drop=True);directory=OUT/fold;directory.mkdir(exist_ok=True)
        np.testing.assert_array_equal(valid.id,np.load(FOUR/fold/'ids.npy'));np.testing.assert_array_equal(valid.id,np.load(BASE/f'{fold}_id.npy'))
        started=time.monotonic();model=directory/'model.joblib'
        if not replay:
            assert not model.exists()
            bundle=build_bundle(raw,x,fm);joblib.dump(bundle,model,compress=3)
            original= predict(bundle,xv,valid[['household_id','Schedule']])
            save(directory/'manifest.json',{'model_sha256':sha(model),'plan_sha256':sha(OUT/'plan.json'),'validation_ids_sha256':ah(valid.id.to_numpy()),
                'fit_all_ids_sha256':bundle['fit_all_ids_sha256'],'fit_observed_ids_sha256':bundle['fit_observed_ids_sha256'],'fit_observed_labels_sha256':bundle['fit_observed_labels_sha256'],
                'design_sha256':bundle['design_sha256'],'local_index_count':len(bundle['indexes'])-1})
        meta=json.loads((directory/'manifest.json').read_text());assert sha(model)==meta['model_sha256']
        bundle=joblib.load(model);prob,neighbors=predict(bundle,xv,valid[['household_id','Schedule']])
        if not replay:
            for a,b in zip(original,[prob,neighbors]):np.testing.assert_array_equal(a,b)
        p,q=[np.load(FOUR/fold/(n+'.npy')) for n in ['probability','quantiles']]
        bp,bq=[np.load(BASE/f'{fold}_fan_energy_{n}.npy') for n in ['probability','quantiles']]
        baseline=np.load(POOL/f'development/{fold}/cdf75.npy')
        np.testing.assert_array_equal(np.rint(mix_median(bp,bq,p,q,prob,0)*4)/4,baseline)
        candidate=np.rint(mix_median(bp,bq,p,q,prob,CONFIG['mixture_weight'])*4)/4
        for n,a in [('ids',valid.id.to_numpy()),('probability',prob),('neighbor_train_positions',neighbors),('candidate',candidate),('baseline',baseline)]:array(directory/(n+'.npy'),a)
        y=valid.fan_energy.to_numpy(float);use=np.isfinite(y)
        before,after=[float(abs(y[use]-v[use]).mean()) for v in [baseline,candidate]]
        report={'baseline_mae':before,'candidate_mae':after,'fan_delta':after-before,'weighted_delta':.2*(after-before),'rows':int(use.sum()),'plan_sha256':sha(OUT/'plan.json')}
        save(directory/'metrics.json',report);reports[fold]=report;print(fold,json.dumps(report),flush=True)
        if not replay:save(directory/'timing.json',{'seconds':time.monotonic()-started})
        if fold=='april' and after>before:break
    ds=[v['fan_delta'] for v in reports.values()]
    result={'passed':len(ds)==2 and max(ds)<=0 and .2*np.mean(ds)<=-.001,'folds':list(reports),'mean_weighted_delta':.2*float(np.mean(ds)),'production_eligible':False,'plan_sha256':sha(OUT/'plan.json')}
    result['passed']=bool(result['passed']);save(OUT/'selection.json',result)
    if replay:save(OUT/'replay_audit.json',{'passed':True,'index_fit_forbidden':True,'model_neighbors_probabilities_predictions_metrics_exact':True})
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run','replay','selfcheck']);args=parser.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='selfcheck':print(json.dumps(selfcheck()))
    else:run(args.mode=='replay')
