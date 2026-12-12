"""Isolated covariate feature experiments. Never uses validation target history."""
from __future__ import annotations
import sys, json, time, argparse, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import lightgbm as lgb
from train_hvac import ROOT, TARGETS, NUMERIC, CATEGORICAL, FOLDS, read_data, make_features, score, parameters, log

OUT = ROOT / 'experiments/results/feature_search'
CACHE = ROOT / 'experiments/cache'

def mask_future_horizon(features, timestamps, end):
    """Mask supplied lead covariates outside a finite prediction horizon."""
    result=features.copy()
    times=pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    boundary=pd.Timestamp(end)
    if times.dt.tz is not None and boundary.tzinfo is None:
        boundary=boundary.tz_localize(times.dt.tz)
    for c in result.columns[result.columns.str.startswith('future_')]:
        lead=int(c.rsplit('_',1)[1])
        outside=(times+pd.Timedelta(minutes=30*lead)>=boundary).to_numpy()
        result.loc[outside,c]=np.nan
    return result

def thermal_features(train, test):
    """Causal synthetic indoor states: passive thermal drift and thermostat control.

    Different thermal constants/solar offsets are alternative features, not fitted
    on holdout targets. Each update uses current supplied outdoor/setpoint values.
    """
    raw=pd.concat([train.drop(columns=TARGETS),test],ignore_index=True)
    first=raw.timestamp.min();last=raw.timestamp.max()
    grid=pd.date_range(first,last,freq='30min')
    ids=np.sort(raw.household_id.unique())
    mats={c:raw.pivot(index='timestamp',columns='household_id',values=c).reindex(index=grid,columns=ids).ffill(limit=4).to_numpy('float32') for c in NUMERIC[:3]}
    cool,heat,out=(mats[c] for c in NUMERIC[:3])
    rows=((raw.timestamp-first).dt.total_seconds()/1800).astype(int).to_numpy()
    cols=np.searchsorted(ids,raw.household_id)
    features={}
    for tau in (6,24,72):
        for gain in (0,5,10):
            alpha=1-np.exp(-1/tau)
            state=np.full(len(ids),np.nan,dtype='float32')
            prior=np.full_like(out,np.nan);after=np.full_like(out,np.nan)
            demandc=np.full_like(out,np.nan);demandh=np.full_like(out,np.nan)
            for k in range(len(grid)):
                missing=~np.isfinite(state)
                state[missing]=(cool[k,missing]+heat[k,missing])/2
                prior[k]=state
                passive=state+alpha*(out[k]+gain-state)
                heating=(heat[k]-passive).clip(min=0)
                cooling=(passive-cool[k]).clip(min=0)
                # A simple limited thermostat correction retains recovery dynamics.
                state=passive+.7*heating-.7*cooling
                after[k]=state;demandc[k]=cooling;demandh[k]=heating
            key=f'thermal_tau{tau}_gain{gain}'
            features[key+'_prior']=prior[rows,cols]
            features[key+'_state']=after[rows,cols]
            features[key+'_cooldemand']=demandc[rows,cols]
            features[key+'_heatdemand']=demandh[rows,cols]
    x=pd.DataFrame(features).astype('float32')
    return x.iloc[:len(train)].reset_index(drop=True),x.iloc[len(train):].reset_index(drop=True)

def extra_features(train, test):
    """Physical and transition covariates on exact 30 min grid, no target inputs."""
    raw = pd.concat([train.drop(columns=TARGETS), test], ignore_index=True)
    parts = []
    for _, group in raw.groupby('household_id', sort=False):
        group = group.sort_values('timestamp')
        g = group.set_index('timestamp')[NUMERIC + ['Schedule']].asfreq('30min')
        f = {}
        for c in NUMERIC[:3]:
            v = g[c]
            for span in (6, 24, 96):
                f[f'{c}_ewm_{span}'] = v.ewm(span=span, adjust=False).mean()
            for lag in (2, 3, 12):
                f[f'{c}_lag_{lag}'] = v.shift(lag)
            f[f'{c}_change_3'] = v - v.shift(3)
            f[f'{c}_change_12'] = v - v.shift(12)
        outdoor, cool, heat = (g[c] for c in ['Outdoor_Temperature','Indoor_CoolSetpoint','Indoor_HeatSetpoint'])
        for span in (6, 24, 96):
            eout = f[f'Outdoor_Temperature_ewm_{span}']
            f[f'cooling_ewm_gap_{span}'] = eout - cool
            f[f'heating_ewm_gap_{span}'] = heat - eout
            f[f'outdoor_ewm_drift_{span}'] = outdoor - eout
            f[f'passive_setpoint_clip_{span}'] = eout.clip(lower=heat, upper=cool)
        for c in NUMERIC[:2]:
            v = g[c]
            f[f'{c}_fraction'] = v - np.floor(v)
            # Counts measured in half-hour periods since a changed setpoint.
            changed = (v-v.shift()).abs().gt(.1)
            age = pd.Series(np.arange(len(g)), index=g.index).where(changed).ffill()
            f[f'{c}_stable_age'] = pd.Series(np.arange(len(g)),index=g.index)-age
            f[f'{c}_range_12'] = v.rolling(12,min_periods=1).max()-v.rolling(12,min_periods=1).min()
        schedule = g.Schedule.fillna('missing')
        f['schedule_change'] = schedule.ne(schedule.shift()).astype('float32')
        age = pd.Series(np.arange(len(g)),index=g.index).where(schedule.ne(schedule.shift())).ffill()
        f['schedule_stable_age'] = pd.Series(np.arange(len(g)),index=g.index)-age
        for name in ('Home','Sleep','Away'):
            f[f'schedule_{name}_fraction_12'] = schedule.eq(name).rolling(12,min_periods=1).mean()
        # Separate batch-only alternative: future supplied covariates, never labels.
        for c in NUMERIC[:3]:
            for lead in (1, 2, 6):
                f[f'future_{c}_{lead}'] = g[c].shift(-lead)
        frame = pd.DataFrame(f).loc[group.timestamp].set_axis(group.index).astype('float32')
        parts.append(frame)
    extra = pd.concat(parts).sort_index()
    return extra.iloc[:len(train)].reset_index(drop=True), extra.iloc[len(train):].reset_index(drop=True)

def verify_cached_features():
    """Rebuild actual CSV inputs and verify all cached features exactly."""
    started=time.monotonic()
    train,test=read_data(ROOT/'ntu-115-1-ml-learning-tech-reg-game')
    report={'train_rows':len(train),'test_rows':len(test),'raw_cache_matches_csv':{},'features':{}}
    for name,frame in [('train',train),('test',test)]:
        cache_path=CACHE/f'{name}.pkl'
        if cache_path.exists():
            cached=pd.read_pickle(cache_path)
            pd.testing.assert_frame_equal(frame,cached,check_exact=True)
            report['raw_cache_matches_csv'][name]=True
            del cached
    for name,func,prefix in [('baseline',make_features,''),('physical_and_supplied_leads',extra_features,'extra_'),('thermal',thermal_features,'thermal_')]:
        log(f'Verify actual CSV feature cache: {name}')
        train_x,test_x=func(train,test)
        train_path=CACHE/(f'{prefix}features_train.pkl' if prefix else 'train_features.pkl')
        test_path=CACHE/(f'{prefix}features_test.pkl' if prefix else 'test_features.pkl')
        for part,fresh,path in [('train',train_x,train_path),('test',test_x,test_path)]:
            cached=pd.read_pickle(path)
            pd.testing.assert_frame_equal(fresh,cached,check_exact=True)
            assert not np.isinf(fresh.to_numpy()).any()
            del cached
        report['features'][name]={'columns':len(train_x.columns),'exact_train_match':True,'exact_test_match':True}
        if prefix=='extra_':
            horizon=test.timestamp.max()+pd.Timedelta(minutes=30)
            horizon_checks={}
            for col in test_x.columns[test_x.columns.str.startswith('future_')]:
                variable,lag=col.removeprefix('future_').rsplit('_',1)
                lead=int(lag)
                next_time=test.timestamp+pd.Timedelta(minutes=30*lead)
                key=pd.MultiIndex.from_arrays([test.household_id,next_time],names=['household_id','timestamp'])
                expected=test.set_index(['household_id','timestamp'])[variable].reindex(key).to_numpy(dtype='float32')
                np.testing.assert_equal(test_x[col].to_numpy(),expected)
                outside=next_time.ge(horizon).to_numpy()
                assert test_x.loc[outside,col].isna().all()
                horizon_checks[col]={'exact_supplied_value_match':True,'outside_horizon_rows':int(outside.sum()),'outside_horizon_all_missing':True}
            report['test_horizon_utc_exclusive']=str(horizon)
            report['test_horizon_checks']=horizon_checks
        del train_x,test_x;gc.collect()
    report['seconds']=time.monotonic()-started
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'cache_reproducibility.json').write_text(json.dumps(report,indent=2))
    log(f'All cached features match CSV recomputation exactly ({report["seconds"]:.1f}s)')

def run(args):
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    train,test = read_data(ROOT/'ntu-115-1-ml-learning-tech-reg-game')
    extra_path=CACHE/'extra_features_train.pkl'
    if not extra_path.exists():
        log('Build thermal memory and setpoint transition features')
        a,b=extra_features(train,test)
        a.to_pickle(extra_path);b.to_pickle(CACHE/'extra_features_test.pkl')
        del b;gc.collect()
    else:a=pd.read_pickle(extra_path)
    if not (CACHE/'train_features.pkl').exists():
        log('Build baseline covariate cache')
        X,base_test=make_features(train,test)
        X.to_pickle(CACHE/'train_features.pkl');base_test.to_pickle(CACHE/'test_features.pkl')
        del base_test;gc.collect()
    else:X=pd.read_pickle(CACHE/'train_features.pkl')
    if args.variant=='physical':
        X=pd.concat([X,a.loc[:,~a.columns.str.startswith('future_')]],axis=1)
    elif args.variant=='future':X=pd.concat([X,a],axis=1)
    elif args.variant=='future_only':X=pd.concat([X,a.loc[:,a.columns.str.startswith('future_')]],axis=1)
    elif args.variant=='thermal':
        if not (CACHE/'thermal_features_train.pkl').exists():
            r,s=thermal_features(train,test)
            r.to_pickle(CACHE/'thermal_features_train.pkl');s.to_pickle(CACHE/'thermal_features_test.pkl')
            del s
        else:r=pd.read_pickle(CACHE/'thermal_features_train.pkl')
        X=pd.concat([X,a.loc[:,~a.columns.str.startswith('future_')],r],axis=1)
        del r
    del a,test;gc.collect()
    log(f'Feature shape {X.shape} variant {args.variant}')
    run_dir=OUT/args.variant;run_dir.mkdir(exist_ok=True)
    report={}
    for name,start,end in FOLDS:
        if args.fold!='all' and args.fold!=name:continue
        fit=train.timestamp.lt(pd.Timestamp(start,tz='UTC')).to_numpy()
        val=(train.timestamp.ge(pd.Timestamp(start,tz='UTC')) & train.timestamp.lt(pd.Timestamp(end,tz='UTC'))).to_numpy()
        valid=train.loc[val].reset_index(drop=True)
        # Mirror the finite submission horizon: unavailable post-horizon lead
        # covariates are missing, although the source file contains later months.
        X_valid=mask_future_horizon(X.loc[val].reset_index(drop=True),valid.timestamp,end)
        pred=np.zeros((len(valid),len(TARGETS)),dtype='float32')
        rounds={};importances=[]
        for j,t in enumerate(TARGETS):
            if args.target!='all' and args.target!=t:continue
            observed=fit & train[t].notna().to_numpy()
            ov=valid[t].notna().to_numpy()
            ds=lgb.Dataset(X.loc[observed],label=train.loc[observed,t],categorical_feature=CATEGORICAL)
            dv=lgb.Dataset(X_valid.loc[ov],label=valid.loc[ov,t],reference=ds)
            p=parameters(args)
            model=lgb.train(p,ds,num_boost_round=args.rounds,valid_sets=[dv],callbacks=[lgb.early_stopping(args.patience,verbose=False),lgb.log_evaluation(300)])
            pred[:,j]=model.predict(X_valid,num_threads=args.threads)
            if j:pred[:,j]=pred[:,j].clip(min=0)
            rounds[t]=int(model.best_iteration)
            model.save_model(str(run_dir/f'{name}_{t}.txt'))
            np.save(run_dir/f'{name}_{t}.npy',pred[:,j])
            (run_dir/f'{name}_{t}.json').write_text(json.dumps({'target':t,'mae':score(valid,pred)['mae'][t],'rounds':rounds[t],'parameters':p,'feature_count':len(X.columns)},indent=2))
            importances.append(pd.DataFrame({'target':t,'feature':X.columns,'gain':model.feature_importance('gain')}))
            log(f'{args.variant} {name} {t} MAE {score(valid,pred)["mae"][t]:.6f} rounds {rounds[t]}')
            del model,ds,dv;gc.collect()
        if args.target=='all':np.save(run_dir/f'{name}_predictions.npy',pred)
        pd.concat(importances).to_csv(run_dir/f'{name}_importances.csv',index=False)
        result=score(valid,pred) if args.target=='all' else {'mae':{args.target:score(valid,pred)['mae'][args.target]}}
        report[name]={'overall':result,'completed_targets':list(rounds),'rounds':rounds,'features':list(X.columns),'parameters':p}
        (run_dir/'metrics.json').write_text(json.dumps(report,indent=2))
        log(str(report[name]['overall']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',default='physical',choices=['baseline','physical','future','future_only','thermal'])
    p.add_argument('--rounds',type=int,default=1500);p.add_argument('--learning-rate',type=float,default=.04)
    p.add_argument('--patience',type=int,default=100);p.add_argument('--threads',type=int,default=3);p.add_argument('--seed',type=int,default=20261008)
    p.add_argument('--fold',default='all');p.add_argument('--target',default='all');p.add_argument('--check-cache',action='store_true')
    args=p.parse_args()
    if args.check_cache:verify_cached_features()
    else:run(args)
