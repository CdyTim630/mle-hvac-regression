"""Monthly-prefix equipment features for a fixed four-state cooling classifier.

Only the classifier gets eight new features. Every fitting row is encoded from
strictly preceding calendar months inside the outer-fit set. Quantiles, neural
predictions, class order, iterations and final postprocess stay fixed.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib,json,sys,time
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v9_cooling_four_mass as parent
from experiments.hurdle import load_features
from train_optimized import finalize_prediction
OUT=ROOT/'experiments/results/optimization_v9/cooling_equipment'
NAMES=['equipment_cooling_positive_rate','equipment_cooling_gt30_given_positive','equipment_cooling_exact30_given_positive',
       'equipment_cooling_exact60_given_positive','equipment_cooling_gt30_witness','equipment_cooling_log_observed',
       'equipment_cooling_log_positive','equipment_cooling_log_gt30']
FOLDS={**parent.FOLDS,'winter':('2017-02-01','2017-03-01')}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def ahash(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==text,f'Refuse changed artifact overwrite: {path}'
    else:path.write_text(text)


def profiles(source,rows):
    """Rows only contribute household_id. No target/feature access from rows."""
    ids=rows.household_id
    if source.empty:
        z=pd.DataFrame(np.nan,index=rows.index,columns=NAMES,dtype='float32');z.loc[:,NAMES[5:]]=0.
        return z
    y=source.cooling_energy;observed=y.notna();positive=y.gt(0)
    counts=pd.DataFrame({'observed':observed,'positive':positive,'gt30':y.gt(30),'eq30':y.eq(30),'eq60':y.eq(60)}).groupby(source.household_id).sum()
    global_counts=counts.sum();prior_positive=float(global_counts.positive/global_counts.observed) if global_counts.observed else np.nan
    prior_conditional={k:float(global_counts[k]/global_counts.positive) if global_counts.positive else np.nan for k in ['gt30','eq30','eq60']}
    supported=counts.positive.gt(0);prior_witness=float(counts.loc[supported,'gt30'].gt(0).mean()) if supported.any() else np.nan
    c={k:ids.map(counts[k]).fillna(0).to_numpy(float) for k in counts}
    def ratio(n,d,prior):return np.divide(c[n],c[d],out=np.full(len(ids),prior),where=c[d]>0)
    values=[ratio('positive','observed',prior_positive),ratio('gt30','positive',prior_conditional['gt30']),
            ratio('eq30','positive',prior_conditional['eq30']),ratio('eq60','positive',prior_conditional['eq60']),
            np.where(c['positive']>0,(c['gt30']>0).astype(float),prior_witness),
            np.log1p(c['observed']),np.log1p(c['positive']),np.log1p(c['gt30'])]
    return pd.DataFrame(np.column_stack(values),index=rows.index,columns=NAMES,dtype='float32')


def monthly_prefix(fit):
    if fit.index.has_duplicates:raise ValueError('Duplicated fit index')
    result=pd.DataFrame(np.nan,index=fit.index,columns=NAMES,dtype='float32');months=fit.timestamp.dt.year*12+fit.timestamp.dt.month
    for m in sorted(months.unique()):
        encoded=months.eq(m);source=fit.loc[months.lt(m),['household_id','cooling_energy']]
        result.loc[encoded]=profiles(source,fit.loc[encoded,['household_id']])
    assert result.index.equals(fit.index)
    return result


def selfcheck():
    records=[]
    for month in [4,5,6]:
        for hh in [1,2]:
            for k,y in enumerate([0,30,60] if hh==1 else [0,15,0]):
                records.append({'id':len(records),'timestamp':pd.Timestamp(year=2017,month=month,day=1,hour=k,tz='UTC'),'household_id':hh,'cooling_energy':float(y)})
    fit=pd.DataFrame(records);original=monthly_prefix(fit);held=fit.timestamp.dt.month.eq(5)
    altered=fit.copy();altered.loc[held,'cooling_energy']=[59,59,59,60,60,60];changed=monthly_prefix(altered)
    pd.testing.assert_frame_equal(original.loc[fit.timestamp.dt.month.le(5)],changed.loc[fit.timestamp.dt.month.le(5)])
    assert not original.loc[fit.timestamp.dt.month.eq(6)].equals(changed.loc[fit.timestamp.dt.month.eq(6)])
    rows=pd.DataFrame({'household_id':[1,2,999],'cooling_energy':[999,-999,1e8]});a=profiles(fit,rows);rows.cooling_energy=np.nan;pd.testing.assert_frame_equal(a,profiles(fit,rows))
    # Unknown household uses preceding global rates but zero household supports.
    np.testing.assert_allclose(a.iloc[2,:4].to_numpy(),[.5,1/3,1/3,1/3],rtol=0,atol=1e-7)
    assert a.iloc[2,4]==.5 and a.iloc[2,5:].eq(0).all()
    first=fit.timestamp.dt.month.eq(4);assert original.loc[first,NAMES[:5]].isna().all().all();assert original.loc[first,NAMES[5:]].eq(0).all().all()
    order=[12,0,7,5,13,17,2,11,8,6,1,16,10,15,9,4,3,14]
    pd.testing.assert_frame_equal(monthly_prefix(fit.iloc[order]).sort_index(),original)
    # Winter backcast fit scope is Apr-Sep only; January labels cannot enter.
    unrelated=pd.DataFrame({'household_id':[1],'cooling_energy':[1e9],'timestamp':[pd.Timestamp('2017-01-01',tz='UTC')]})
    allraw=pd.concat([unrelated,fit],ignore_index=True);scope=allraw.timestamp.ge('2017-04-01')&allraw.timestamp.lt('2017-10-01')
    pd.testing.assert_frame_equal(profiles(allraw.loc[scope],rows),a)
    return {'same_or_future_month_labels_cannot_change_own_or_prior_features':True,'past_labels_affect_later_features':True,
            'validation_target_invariance':True,'unseen_household_global_prior_zero_support':True,'first_month_no_prior_missing_rates_zero_support':True,
            'arbitrary_row_order':True,'winter_excludes_january_march_labels':True,'no_model_training':True}


def prepare():
    pp=json.loads((parent.OUT/'plan.json').read_text());check=selfcheck()
    files=[Path(__file__),ROOT/'experiments/v9_cooling_four_mass.py',parent.OUT/'plan.json',ROOT/'experiments/hurdle.py',ROOT/'train_optimized.py',ROOT/'experiments/recipes/frozen_v4.json']
    paths={str(p.relative_to(ROOT)):sha(p) for p in files};paths.update(pp['cache_signature'])
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'hypothesis':'Stable household cooling support at30/60 transfers across thermal regimes; monthly-prefix descriptors let the four-state classifier share this structure without same-row target encoding.',
          'features_added':NAMES,'profile_training':'For each outer-fit calendar month, source labels only from strictly earlier calendar months within that outer-fit set.',
          'profile_validation':'Complete outer-fit labels only; queried rows provide household_id only. Winter fit Apr-Sep only, no Q1 labels.',
          'empty_history':'Rates use preceding outer-fit global priors; first available month without any preceding labels uses NaN rates/witness and zero log counts. No full-fit or full-train fallback.',
          'class_order':pp['class_order'],'features':pp['features']+NAMES,'categorical_features':pp['categorical_features'],
          'parameters':dict(pp['parameters'],objective='multiclass',num_class=4,metric='multi_logloss'),'rounds':pp['rounds']['classifier'],
          'early_stopping':False,'candidate_count':1,'hard_caps_or_per_household_rules':False,
          'shared_components':'Parent cooling_four_mass candidate_quantiles, fixed28 neural, control v4 final, class order, CDF and postprocessing. No new quantile/NN fitting.',
          'primary_baseline':'Matched fixed v4 final cooling (90% original hurdle +10% shared frozen28 NN, clip60 and0.25). Parent four-state final is an additional matched comparator.',
          'development':['april','september'],'development_gate':{'both_final_cooling_deltas_le':0.,'mean_equal_month_weighted_delta_le':-.001},
          'failure_policy':'Any failed necessary month allows fail-fast; no new features, classifier rounds, caps or blend rescue.',
          'confirmation_policy':'Only if development passes: fixed March/May/July/August, mean cooling delta<0, >=3/4 improve, each<=.01; same-model warm-season backcast before production. Freeze additional source manifests before any confirmation.',
          'input_sha256':paths,'selfcheck':check,'declared_before_parent_cooling_scores':not any((parent.OUT/f/'metrics.json').exists() for f in ['april','september'])}
    assert plan['declared_before_parent_cooling_scores'],'Require root review if parent scores were already read'
    save(OUT/'plan.json',plan);save(OUT/'selfcheck.json',dict(check,source_sha256=sha(__file__)))
    print(json.dumps({'plan_sha256':sha(OUT/'plan.json'),'source_sha256':sha(__file__),'selfcheck':check},indent=2),flush=True)


def run(fold,predict_only=False):
    plan=json.loads((OUT/'plan.json').read_text())
    for n,h in plan['input_sha256'].items():assert sha(ROOT/n)==h,n
    if fold not in plan['development']:raise ValueError('Confirmation requires separately frozen manifests')
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');x=load_features('train','thermal')
    start,end=[pd.Timestamp(s,tz='UTC') for s in FOLDS[fold]];fm=raw.timestamp.lt(start);vm=raw.timestamp.ge(start)&raw.timestamp.lt(end)
    fit=raw.loc[fm].reset_index(drop=True);valid=raw.loc[vm].reset_index(drop=True)
    train_profile=monthly_prefix(fit);valid_profile=profiles(fit,valid[['household_id']])
    xx=pd.concat([x.loc[fm].reset_index(drop=True),train_profile],axis=1);xv=pd.concat([x.loc[vm].reset_index(drop=True),valid_profile],axis=1)
    assert list(xx.columns)==plan['features'];obs=fit.cooling_energy.notna().to_numpy();labels=parent.classes(fit.loc[obs,'cooling_energy'])
    d=OUT/fold;d.mkdir(parents=True,exist_ok=True);source=parent.OUT/fold
    names=['ids.npy','candidate_quantiles.npy','candidate_probability.npy','neural_predictions.npy','baseline_final.npy','candidate_final.npy','metrics.json']
    deps={n:sha(source/n) for n in names};np.testing.assert_array_equal(np.load(source/'ids.npy'),valid.id.to_numpy())
    contract={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_sha256':ahash(fit.loc[obs,'id'].to_numpy()),'class_labels_sha256':ahash(labels),
              'training_profiles_sha256':ahash(train_profile.to_numpy()),'validation_profiles_sha256':ahash(valid_profile.to_numpy()),'parent_components_sha256':deps,
              'observed_rows':int(obs.sum()),'classes':np.bincount(labels,minlength=4).tolist(),'features':plan['features'],'parameters':plan['parameters'],'rounds':plan['rounds']}
    save(d/'contract.json',contract)
    if predict_only:
        inventory=json.loads((d/'model_inventory.json').read_text());assert sha(d/'classifier.txt')==inventory['sha256']
        booster=lgb.Booster(model_file=str(d/'classifier.txt'))
    else:
        if (d/'classifier.txt').exists():raise ValueError('Existing classifier; use predict-only')
        started=time.monotonic();ds=lgb.Dataset(xx.loc[obs],label=labels,categorical_feature=plan['categorical_features'])
        booster=lgb.train(plan['parameters'],ds,num_boost_round=plan['rounds']);first=booster.predict(xv,num_threads=3)
        booster.save_model(str(d/'classifier.txt'));booster=lgb.Booster(model_file=str(d/'classifier.txt'))
        save(d/'model_inventory.json',{'sha256':sha(d/'classifier.txt'),'num_trees':booster.num_trees(),'seconds':time.monotonic()-started})
    assert booster.num_trees()==4*plan['rounds'] and booster.feature_name()==plan['features']
    probability=booster.predict(xv,num_threads=3)
    if not predict_only:np.testing.assert_array_equal(first,probability)
    q=np.load(source/'candidate_quantiles.npy');tree=parent.four_mass_median(probability,q);nn=np.load(source/'neural_predictions.npy')
    recipe=json.loads((ROOT/'experiments/recipes/frozen_v4.json').read_text());matrix=np.zeros((len(valid),4));matrix[:,1]=tree
    candidate=finalize_prediction(matrix,recipe,nn)[:,1];base=np.load(source/'baseline_final.npy');matched=np.load(source/'candidate_final.npy')
    report={'baseline':parent.summary(valid,base,fit),'candidate':parent.summary(valid,candidate,fit),'matched_four_state':parent.summary(valid,matched,fit),
            'profiles_features':len(NAMES),'quantiles_neural_unchanged':True,'parent_components_sha256':deps}
    report['delta_mae']=report['candidate']['overall']['mae']-report['baseline']['overall']['mae'];report['weighted_delta']=.2*report['delta_mae']
    report['matched_four_state_delta']=report['candidate']['overall']['mae']-report['matched_four_state']['overall']['mae']
    arrays={'ids':valid.id.to_numpy(),'probability':probability,'tree':tree,'candidate_final':candidate}
    if predict_only:
        for n,a in arrays.items():np.testing.assert_array_equal(np.load(d/f'{n}.npy'),a)
        assert json.loads((d/'metrics.json').read_text())==report;save(d/'replay_audit.json',{'passed':True,'training_calls':0,'all_arrays_and_metrics_exact':True,'contract_sha256':sha(d/'contract.json')})
    else:
        for n,a in arrays.items():np.save(d/f'{n}.npy',a)
        save(d/'metrics.json',report)
    print(json.dumps({k:report[k] for k in ['delta_mae','weighted_delta','matched_four_state_delta']},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--fold',choices=['april','september']);parser.add_argument('--predict-only',action='store_true');a=parser.parse_args()
    if a.prepare:prepare()
    elif a.fold:
        if a.predict_only:
            def no_train(*args,**kwargs):raise RuntimeError('No training in replay')
            lgb.train=no_train
        run(a.fold,a.predict_only)
    else:parser.error('Use --prepare or --fold')
