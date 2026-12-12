"""One fixed indoor thermal-residual head augmented by two purged-block OOF p's.

Five synchronized contiguous time blocks plus48h purge; no inner row's C/H
label enters its own feature model. Inner training may be later within the
outer-fit interval, so this is blocked OOF, not strict-forward OOF.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
import time
for name in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(name,'1')
os.environ.setdefault('OMP_NUM_THREADS','3')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/optimization_v10/indoor_oof_energy'
CACHE=ROOT/'experiments/cache'
KEY='indoor_temperature__global_thermal_residual'
ENERGY={'cooling':'cooling_energy__hurdle_thermal','heating':'heating_energy__hurdle_thermal_noannual'}
ADDED=['OOF_p_cooling_positive','OOF_p_heating_positive']
FOLDS={'april':('2017-04-01','2017-05-01'),'september':('2017-09-01','2017-10-01')}
START=pd.Timestamp('2017-01-01',tz='UTC')
PURGE=pd.Timedelta(hours=48)
BLOCKS=5
ROUNDS=1800
THREADS=3


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def ah(value):
    a=np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists():assert path.read_text()==text,str(path)
    else:path.write_text(text)


def array(path,value,replay=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():np.testing.assert_array_equal(np.load(path),value)
    else:
        assert not replay,f'Missing replay artifact: {path}'
        np.save(path,value)


def boundaries(cutoff):
    cutoff=pd.Timestamp(cutoff)
    slots=int((cutoff-START)/pd.Timedelta(minutes=30))
    assert slots>=BLOCKS and START<cutoff
    # Integer half-hour endpoints, deterministic remainder allocation.
    return [START+pd.Timedelta(minutes=30*(slots*k//BLOCKS)) for k in range(BLOCKS+1)]


def masks(times,cutoff,block):
    assert 0<=block<BLOCKS
    times=pd.to_datetime(times,utc=True);edges=boundaries(cutoff)
    lo,hi=edges[block:block+2]
    outer=times.ge(START)&times.lt(cutoff)
    query=outer&times.ge(lo)&times.lt(hi)
    fit=outer&(times.lt(lo-PURGE)|times.ge(hi+PURGE))
    assert not (query&fit).any()
    return fit.to_numpy(),query.to_numpy(),{'start_inclusive':lo.isoformat(),'end_exclusive':hi.isoformat(),
        'purge_start_inclusive':(lo-PURGE).isoformat(),'purge_end_exclusive':(hi+PURGE).isoformat()}


def cohort(raw,scope,target):
    # Time/block scope first; labels are accessed only inside the permitted rows.
    part=raw.loc[scope,['id','timestamp','household_id',target]].copy()
    part=part.loc[np.isfinite(part[target].to_numpy())]
    label=part[target].gt(0).to_numpy(np.int64)
    if not len(label) or len(np.unique(label))!=2:
        raise ValueError('Fail closed: classifier fit cohort needs both classes; no in-sample/global/held-label fallback')
    return part,label


def anchor(x):
    midpoint=(x.Indoor_CoolSetpoint+x.Indoor_HeatSetpoint)/2
    return x.thermal_tau72_gain10_state.fillna(midpoint).fillna(72).to_numpy()


def controls(fold):
    base=f'experiments/results/global/thermal_residual/{fold}'
    return {'ids':f'{base}_ids.npy','old_component':f'{base}_indoor_temperature.npy','old_model':f'{base}_indoor_temperature.txt',
        'old_metadata':f'{base}_indoor_temperature.json','baseline':f'experiments/results/neural/{fold}_frozen_v3_development.npy',
        'baseline_ids':f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy',
        'available':f'experiments/results/per_household/fixed220/{fold}_available.npy',
        'local_ids':f'experiments/results/per_household/fixed220/{fold}_id.npy',
        'cooling_p':f'experiments/results/optimization_v9/cooling_four_mass/{fold}/baseline_probability.npy',
        'cooling_ids':f'experiments/results/optimization_v9/cooling_four_mass/{fold}/ids.npy',
        'heating_p':f'experiments/results/optimization_v9/heating_normalized/{fold}/probability.npy',
        'heating_ids':f'experiments/results/optimization_v9/heating_normalized/{fold}/ids.npy'}


def selfcheck():
    cut=pd.Timestamp('2017-01-31',tz='UTC')
    t=pd.date_range(START-pd.Timedelta(days=1),cut+pd.Timedelta(days=1),freq='30min')
    raw=pd.DataFrame({'timestamp':np.repeat(t,2),'household_id':np.tile([1,2],len(t))})
    raw['id']=np.arange(len(raw));raw['cooling_energy']=np.arange(len(raw))%3
    raw.loc[raw.index%17==0,'cooling_energy']=np.nan
    covered=np.zeros(len(raw),int);reports=[]
    for b in range(BLOCKS):
        fit,query,scope=masks(raw.timestamp,cut,b);covered+=query
        assert not set(raw.loc[fit,'id'])&set(raw.loc[query,'id'])
        lo,hi=boundaries(cut)[b:b+2]
        assert not ((raw.timestamp>=lo-PURGE)&(raw.timestamp<hi+PURGE)&fit).any()
        for stamp,g in raw.assign(fit=fit,query=query).groupby('timestamp'):
            assert g.fit.nunique()==g['query'].nunique()==1
        p,y=cohort(raw,fit,'cooling_energy')
        poisoned=raw.copy();poisoned.loc[~fit,'cooling_energy']=-999999.
        pp,yy=cohort(poisoned,fit,'cooling_energy')
        pd.testing.assert_frame_equal(p,pp);np.testing.assert_array_equal(y,yy)
        shuffled=raw.sample(frac=1,random_state=47)
        sf,sq,_=masks(shuffled.timestamp,cut,b)
        assert set(shuffled.loc[sf,'id'])==set(raw.loc[fit,'id'])
        assert set(shuffled.loc[sq,'id'])==set(raw.loc[query,'id'])
        reports.append(scope)
    np.testing.assert_array_equal(covered,((raw.timestamp>=START)&(raw.timestamp<cut)).to_numpy(int))
    for value in [0.,np.nan]:
        invalid=raw.copy();invalid['cooling_energy']=value
        try:cohort(invalid,np.ones(len(invalid),bool),'cooling_energy')
        except ValueError:pass
        else:raise AssertionError('Missing/one-class cohorts must fail closed')
    return {'passed':True,'exactly_once_outer_fit_OOF_coverage':True,'synchronized_households':True,
        'all_fit_query_IDs_disjoint':True,'48h_purge_and_outer_cutoff_exact':True,'held_and_purged_target_poisoning_invariant':True,
        'row_order_invariant':True,'empty_or_one_class_abort':True,'synthetic_boundaries':reports}


def prepare():
    assert not list(OUT.glob('*/models/**/*.txt')) and not list(OUT.glob('*/metrics.json'))
    recipe=json.loads((ROOT/'experiments/recipes/frozen_v4.json').read_text());indoor=recipe['components'][KEY]
    energy={k:recipe['components'][v] for k,v in ENERGY.items()}
    assert len(indoor['features'])==141 and indoor['rounds']==ROUNDS and indoor['anchor']=='thermal'
    assert [energy[k]['rounds']['classifier'] for k in ENERGY]==[998,580]
    assert [len(energy[k]['features']) for k in ENERGY]==[141,139]
    assert recipe['targets']['indoor_temperature']['local_weight']==.1 and recipe['neural']['weights'][0]==.25
    assert next(v['weight'] for v in recipe['targets']['indoor_temperature']['members'] if v['component']==KEY)==.75
    full_csv=ROOT/'submission_v10_conditional_confidence.csv';original_csv=ROOT/'submission_optimized.csv'
    parent_csv=ROOT/'submission_v10_half_hour.csv'
    a=pd.read_csv(full_csv,usecols=['id','indoor_temperature'],dtype=str)
    b=pd.read_csv(original_csv,usecols=['id','indoor_temperature'],dtype=str)
    actual_parent=pd.read_csv(parent_csv,usecols=['id','indoor_temperature'],dtype=str)
    pd.testing.assert_frame_equal(a,actual_parent)
    np.testing.assert_array_equal(a.id.to_numpy(),b.id.to_numpy())
    np.testing.assert_array_equal(a.indoor_temperature.map(lambda v:format(float(v),'.8f')).to_numpy(),
                                  b.indoor_temperature.map(lambda v:format(float(v),'.8f')).to_numpy())
    numeric_difference=float(np.max(np.abs(a.indoor_temperature.astype(float).to_numpy()-b.indoor_temperature.astype(float).to_numpy())))
    s11_audit=ROOT/'optimized/conditional_confidence_candidate/independent_audit.json'
    s11=json.loads(s11_audit.read_text());assert s11['passed'] and s11['ID_and_other3target_raw_CSV_field_bytes_preserved']
    assert sha(full_csv)==s11['csv_sha256']
    raw=pd.read_pickle(CACHE/'train.pkl');scopes={};paths={f:controls(f) for f in FOLDS}
    files=[Path(__file__),ROOT/'experiments/recipes/frozen_v4.json',ROOT/'train_optimized.py',ROOT/'experiments/global_search.py',
        ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',s11_audit,full_csv,original_csv,parent_csv,
        ROOT/'experiments/results/optimization_v10/platform/conditional_confidence_public_record.json',
        ROOT/'experiments/results/optimization_v9/cooling_four_mass/baseline_model_replay_audit.json']
    files += [CACHE/n for n in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    for fold,(start,end) in FOLDS.items():
        cutoff=pd.Timestamp(start,tz='UTC');seen=np.zeros(len(raw),int);blocks=[]
        old=json.loads((ROOT/paths[fold]['old_metadata']).read_text())
        assert old['features']==indoor['features'] and old['best_iteration']==ROUNDS
        assert {k:v for k,v in old['parameters'].items() if k!='num_threads'}=={k:v for k,v in indoor['parameters'].items() if k!='num_threads'}
        for block in range(BLOCKS):
            fit,query,period=masks(raw.timestamp,cutoff,block);seen+=query
            assert len(np.intersect1d(raw.loc[fit,'id'],raw.loc[query,'id']))==0
            entry={'block':block,'period':period,'query_rows':int(query.sum()),'query_ids_hash':ah(raw.loc[query,'id'].to_numpy()),'targets':{}}
            for key,spec in energy.items():
                part,y=cohort(raw,fit,spec['target'])
                entry['targets'][key]={'fit_rows':len(y),'negative':int((y==0).sum()),'positive':int((y==1).sum()),
                    'fit_ids_hash':ah(part.id.to_numpy()),'binary_labels_hash':ah(y)}
            blocks.append(entry)
        np.testing.assert_array_equal(seen,((raw.timestamp>=START)&(raw.timestamp<cutoff)).to_numpy(int))
        scopes[fold]=blocks;files += [ROOT/p for p in paths[fold].values()]
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'target':'indoor_temperature',
        'hypothesis':'Out-of-fold equipment activation probabilities may provide additional supervised representations of actual thermostat activity beyond fixed exogenous thermal simulations.',
        'features':indoor['features']+ADDED,'indoor_spec':indoor,'energy_specs':energy,'rounds':ROUNDS,'threads':THREADS,
        'indoor_parameters':dict(indoor['parameters'],num_threads=THREADS),'controls':paths,'folds':FOLDS,'inner_blocks':scopes,
        'OOF':'5 synchronized contiguous equal-duration half-hour-grid blocks over2017-01-01 through outer cutoff; exclude query block and48hours either side from each classifier fit. Every outer-fit row gets exactlyone p pair.',
        'nonforward_limit':'Inner models can use later blocks within outer-fit. This is purged blocked OOF, not strict-forward/online OOF. No outer-validation labels or targets in the features.',
        'outer_energy':'First fit2 new full outer-fit binary controls with original parameters/998or580counts; save fullcohort/design contracts. Require query probabilities bitwise equal old saved controls BEFORE10inner and indoor fits. No unverified same-name model reuse.',
        'class_failure_policy':'Zero finite rows or one-class inner/full cohort aborts branch before indoor fitting; no in-sample, global or held-label fallback. Unknown household/category uses unchanged native categorical splits; no query labels/profile; every p must be finite in[0,1].',
        'tree_counts':'Binary requested fixed round caps998/580; no early stopping. Record actualtreecount in[1,cap], full controls require exactcap+oldprobability exact. Indoor exactly1800.',
        'changed':'Only append2OOFprobabilities to141-feature thermal head. No qhead, true energy or target lag added; no posterior threshold/calibration or probability-derived extra feature.',
        'ensemble':'baseline+.75*.75*(1-.1*local_available)*(new_thermal-old_thermal); otherheads/targets/weights unchanged.',
        'current_best_equivalence':{'S11_indoor_and_ID_CSV_fields_exact_actual_S10_parent':True,
            'S11_indoor_exact_original_optimized_at_original8decimal_precision':True,'S11_vs_original_optimized_raw_fields_exact':False,
            'S11_vs_original_optimized_max_float_difference':numeric_difference,'rows':len(a),'S11_csv_sha256':sha(full_csv),
            'historical_serialization_limit':'Original optimized used8decimal values; later CSVs reserialized floating point to17digits. No rawbyte equality claim across that historical boundary.'},
        'baseline_limit':'S11 shares original indoor recipe andCSVvalues. Saved dev control is frozen_v3_development analogue: April otherphysicalhead2477 and historicalNN stopping differ from freshfixed production recipe. Matched thermalhead is1800 bothfolds; later confirmation requires properfrozenrecipe.',
        'acceptance':{'each_development_full_indoor_delta_le':0.,'mean_equal_month_weighted_delta_le':-.001,'indoor_weight':.4},
        'failure_policy':'April delta>0 stopsSeptember; otherwise completeboth. No parameter/weight/OOFscheme rescue. Confirmation separatelyfrozen only afterpassed gates+replay/audit.',
        'confirmation_if_pass':{'separate_source_plan_required':True,'winter_fit_months':[4,5,6,7,8,9],'winter_evaluation_month':2,'winter_indoor_delta_le':0.,
            'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_weighted_delta_lt':0.,'each_forward_indoor_delta_le':.01,
            'same_winter_Q1_indoor_delta_lt':0.,'each_Q1_month_indoor_delta_le':.01,'February_prediction_exact':True,
            'no_Q1_labels_in_winter_inner_or_outer_fit':True,'no_current_production_testprediction_or_submission_path':True},
        'cost':'Per outerfold10inner+2fullbinaryfits+1indoor1800fit; all sequential3CPUthreads; noTorchimport; roughlyApril5-12min/September15-35min, not measured.',
        'runtime_versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']},'selfcheck':selfcheck(),
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=json.loads((OUT/'plan.json').read_text())['declared_utc']
    save(OUT/'plan.json',plan);print(json.dumps({'prepared':True,'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),'selfcheck':plan['selfcheck']},indent=2))


def data(plan):
    raw=pd.read_pickle(CACHE/'train.pkl');items=[pd.read_pickle(CACHE/n) for n in ['train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in items)
    x=pd.concat([items[0],items[1].loc[:,~items[1].columns.str.startswith('future_')],items[2]],axis=1)
    assert list(x.columns)==plan['features'][:-2]
    return raw,x


def classifier(lgb,raw,x,fit,query,spec,directory,period,plan,replay,full=False):
    part,y=cohort(raw,fit,spec['target']);xf=x.loc[part.index,spec['features']];xq=x.loc[query,spec['features']]
    assert len(np.intersect1d(part.id.to_numpy(),raw.loc[query,'id'].to_numpy()))==0
    cap=spec['rounds']['classifier'];params=dict(spec['parameters'],objective='binary',num_threads=THREADS)
    contract={'plan_sha256':sha(OUT/'plan.json'),'period':period,'target':spec['target'],'full_outer':full,
        'fit_ids_hash':ah(part.id.to_numpy()),'binary_labels_hash':ah(y),'raw_labels_hash':ah(part[spec['target']].to_numpy()),
        'positive_ids_hash':ah(part.id.to_numpy()[y==1]),'negative_ids_hash':ah(part.id.to_numpy()[y==0]),
        'query_ids_hash':ah(raw.loc[query,'id'].to_numpy()),'fit_design_hash':ah(xf.to_numpy()),'query_design_hash':ah(xq.to_numpy()),
        'features':spec['features'],'categorical_features':spec['categorical_features'],'parameters':params,'requested_round_cap':cap,
        'fit_rows':len(y),'negative':int((y==0).sum()),'positive':int((y==1).sum()),'query_rows':len(xq),
        'fit_timestamp_min':part.timestamp.min().isoformat(),'fit_timestamp_max':part.timestamp.max().isoformat(),'no_validation_or_early_stopping':True}
    directory.mkdir(parents=True,exist_ok=True);path=directory/'model.txt';meta=directory/'manifest.json'
    save(directory/'contract.json',contract)
    for name,v in [('fit_ids',part.id.to_numpy()),('binary_labels',y),('query_ids',raw.loc[query,'id'].to_numpy())]:array(directory/f'{name}.npy',v,replay)
    direct=None
    if not meta.exists():
        assert not replay and not path.exists()
        print('FIT',str(directory.relative_to(OUT)),len(y),cap,flush=True);tick=time.monotonic()
        ds=lgb.Dataset(xf,label=y,categorical_feature=spec['categorical_features'])
        booster=lgb.train(params,ds,num_boost_round=cap)
        assert 1<=booster.num_trees()<=cap and (not full or booster.num_trees()==cap)
        direct=booster.predict(xq,num_threads=THREADS);booster.save_model(str(path))
        save(meta,{'contract':contract,'model_sha256':sha(path),'actual_trees':booster.num_trees()})
        save(directory/'timing.json',{'fit_predict_save_seconds':time.monotonic()-tick})
        del ds,booster;gc.collect()
    proof=json.loads(meta.read_text());assert proof['contract']==contract and proof['model_sha256']==sha(path)
    booster=lgb.Booster(model_file=str(path));assert booster.feature_name()==spec['features'] and booster.num_trees()==proof['actual_trees']
    assert 1<=booster.num_trees()<=cap and (not full or booster.num_trees()==cap)
    pred=booster.predict(xq,num_threads=THREADS)
    if direct is not None:np.testing.assert_array_equal(pred,direct)
    assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    array(directory/'probability.npy',pred,replay);del booster,xf,xq;gc.collect()
    return pred


def run(fold,replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan=json.loads((OUT/'plan.json').read_text());assert plan['runtime_versions']=={k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    if fold=='september':assert json.loads((OUT/'april/metrics.json').read_text())['indoor_delta']<=0
    if replay:
        def forbidden(*a,**k):raise AssertionError('Fitting forbidden during replay')
        lgb.train=forbidden
    raw,x=data(plan);start,end=FOLDS[fold];cutoff=pd.Timestamp(start,tz='UTC');boundary=pd.Timestamp(end,tz='UTC')
    fm=raw.timestamp.ge(START)&raw.timestamp.lt(cutoff);vm=raw.timestamp.ge(cutoff)&raw.timestamp.lt(boundary)
    valid=raw.loc[vm];directory=OUT/fold;p=plan['controls'][fold]
    for key in ['ids','baseline_ids','local_ids','cooling_ids','heating_ids']:np.testing.assert_array_equal(np.load(ROOT/p[key]),valid.id.to_numpy())
    old=np.load(ROOT/p['old_component']);baseline=np.load(ROOT/p['baseline'])[:,0].astype(float);available=np.load(ROOT/p['available'])[:,0]
    observed=pd.Series(False,index=raw.index)
    observed.loc[fm]=np.isfinite(raw.loc[fm,'indoor_temperature'].to_numpy())
    counts=raw.loc[observed].groupby('household_id').size()
    np.testing.assert_array_equal(available,valid.household_id.map(counts).fillna(0).ge(672).to_numpy())
    oldmodel=lgb.Booster(model_file=str(ROOT/p['old_model']));assert oldmodel.num_trees()==ROUNDS and oldmodel.feature_name()==plan['features'][:-2]
    np.testing.assert_array_equal(old,oldmodel.predict(x.loc[vm],num_threads=THREADS)+anchor(x.loc[vm]));del oldmodel
    oof=np.full((len(raw),2),np.nan);held=np.empty((int(vm.sum()),2));assigned=np.zeros(len(raw),int)
    # Verify full-cohort compatibility before spending on the ten OOF fits.
    for j,(name,spec) in enumerate(plan['energy_specs'].items()):
        period={'start_inclusive':START.isoformat(),'end_exclusive':cutoff.isoformat(),'query_end_exclusive':boundary.isoformat()}
        held[:,j]=classifier(lgb,raw,x,fm,vm,spec,directory/'models'/'outer'/name,period,plan,replay,full=True)
        np.testing.assert_array_equal(held[:,j],np.load(ROOT/p[f'{name}_p']))
    for block in range(BLOCKS):
        fit,query,period=masks(raw.timestamp,cutoff,block);assigned+=query
        frozen=plan['inner_blocks'][fold][block];assert frozen['period']==period and frozen['query_ids_hash']==ah(raw.loc[query,'id'].to_numpy())
        for j,(name,spec) in enumerate(plan['energy_specs'].items()):
            part,y=cohort(raw,fit,spec['target']);declared=frozen['targets'][name]
            assert declared=={'fit_rows':len(y),'negative':int((y==0).sum()),'positive':int((y==1).sum()),'fit_ids_hash':ah(part.id.to_numpy()),'binary_labels_hash':ah(y)}
            oof[query,j]=classifier(lgb,raw,x,fit,query,spec,directory/'models'/f'block{block}'/name,period,plan,replay)
    np.testing.assert_array_equal(assigned,fm.to_numpy(int));assert np.isfinite(oof[fm]).all()
    array(directory/'oof_ids.npy',raw.loc[fm,'id'].to_numpy(),replay);array(directory/'oof_probability.npy',oof[fm],replay)
    array(directory/'query_probability.npy',held,replay)
    xf=pd.concat([x.loc[observed],pd.DataFrame(oof[observed],index=x.index[observed],columns=ADDED)],axis=1)
    xv=pd.concat([x.loc[vm],pd.DataFrame(held,index=x.index[vm],columns=ADDED)],axis=1)
    assert list(xf.columns)==list(xv.columns)==plan['features']
    labels=raw.loc[observed,'indoor_temperature'].to_numpy()-anchor(x.loc[observed]);assert np.isfinite(labels).all()
    contract={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_hash':ah(raw.loc[observed,'id'].to_numpy()),'residual_labels_hash':ah(labels),
        'query_ids_hash':ah(valid.id.to_numpy()),'fit_design_hash':ah(xf.to_numpy()),'query_design_hash':ah(xv.to_numpy()),
        'OOF_probabilities_hash':ah(oof[fm]),'query_probability_hash':ah(held),'feature_names':plan['features'],
        'parameters':plan['indoor_parameters'],'rounds':ROUNDS,'no_held_labels_in_fit_or_early_stopping':True,'old_outer_probability_exact':True}
    path=directory/'models/indoor/model.txt';meta=path.with_name('manifest.json');path.parent.mkdir(parents=True,exist_ok=True)
    direct=None
    if not meta.exists():
        assert not replay and not path.exists();print('FIT indoor',fold,len(labels),ROUNDS,flush=True)
        ds=lgb.Dataset(xf,label=labels,categorical_feature=plan['indoor_spec']['categorical_features'])
        booster=lgb.train(plan['indoor_parameters'],ds,num_boost_round=ROUNDS);assert booster.num_trees()==ROUNDS
        direct=booster.predict(xv,num_threads=THREADS);booster.save_model(str(path))
        save(meta,{'contract':contract,'model_sha256':sha(path),'actual_trees':booster.num_trees()});del ds,booster
    proof=json.loads(meta.read_text());assert proof['contract']==contract and proof['model_sha256']==sha(path)
    booster=lgb.Booster(model_file=str(path));assert booster.num_trees()==ROUNDS and booster.feature_name()==plan['features']
    residual=booster.predict(xv,num_threads=THREADS)
    if direct is not None:np.testing.assert_array_equal(residual,direct)
    component=residual+anchor(x.loc[vm]);coefficient=.75*.75*(1-.1*available);candidate=baseline+coefficient*(component-old)
    assert np.isfinite(candidate).all()
    for name,value in [('ids',valid.id.to_numpy()),('component',component),('old_component',old),('baseline',baseline),('candidate',candidate),('replacement_coefficient',coefficient)]:array(directory/f'{name}.npy',value,replay)
    # First access to validation target follows saved predictions and contracts.
    y=valid.indoor_temperature.to_numpy(float);ok=np.isfinite(y)
    a,b=[float(abs(y[ok]-v[ok]).mean()) for v in [baseline,candidate]]
    report={'baseline_mae':a,'candidate_mae':b,'indoor_delta':b-a,'weighted_delta':.4*(b-a),'observed_rows':int(ok.sum()),
        'old_causal1800_and_outer_classifier_probabilities_exact':True,'plan_sha256':sha(OUT/'plan.json')}
    save(directory/'metrics.json',report)
    complete=[f for f in FOLDS if (OUT/f/'metrics.json').exists()]
    delta={f:json.loads((OUT/f/'metrics.json').read_text())['indoor_delta'] for f in complete}
    if max(delta.values())>0 or len(complete)==2:
        mean=.4*float(np.mean(list(delta.values())))
        save(OUT/'selection.json',{'passed':len(complete)==2 and max(delta.values())<=0 and mean<=-.001,
            'completed_folds':complete,'indoor_deltas':delta,'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True})
    if replay:save(directory/'replay.json',{'passed':True,'all_fit_calls_forbidden':True,'all_saved_models_probabilities_predictions_contracts_metrics_exact':True})
    print(fold,json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['selfcheck','prepare','run','replay']);p.add_argument('--fold',choices=FOLDS,default='april');a=p.parse_args()
    if a.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif a.mode=='prepare':prepare()
    else:run(a.fold,a.mode=='replay')
