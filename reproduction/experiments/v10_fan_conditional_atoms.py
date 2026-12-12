"""Single active conditional6-class model integrated over frozen HVAC marginals.

142 original exogenous features plus true active mode/bin in outer-fit only.
Queries enumerate only modes/bins implied by predicted C/H CDF segments.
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
for k in ['OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(k,'1')
os.environ.setdefault('OMP_NUM_THREADS','3')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_conditional_atoms_math as math
from experiments import v10_conditional_atoms_selfcheck as checks
conf=math.confidence;parent=conf.parent;old=math.old
sha,ah,save,array=parent.sha,parent.ahash,parent.save,parent.array
OUT=ROOT/'experiments/results/optimization_v10/fan_conditional_atoms'
FOLDS={'april':4,'september':9}
ADDED=['conditional_mode','conditional_bin']
ROUNDS=432


def read(p):return json.loads(Path(p).read_text())


def save_array(path,value,replay):
    if replay:assert path.exists(),f'Missing replay array: {path}'
    array(path,value)


def versions():return {k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}


def verify(plan):
    assert versions()==plan['versions']
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p


def load_data(plan):
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    blocks=[pd.read_pickle(ROOT/'experiments/cache'/p) for p in ['train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in blocks)
    x=pd.concat([blocks[0],blocks[1].loc[:,~blocks[1].columns.str.startswith('future_')],blocks[2]],axis=1)
    ts=raw.timestamp;assert ts.dt.minute.isin([0,30]).all() and ts.dt.second.eq(0).all()
    x['half_hour_slot']=ts.dt.minute.eq(30).to_numpy(np.float32)
    assert list(x.columns)==plan['base_features'] and len(x.columns)==142
    return raw,x


def control(raw,fold,rebuild=False):
    query=raw.timestamp.dt.month.eq(FOLDS[fold]);context=raw.loc[query,parent.COVARIATES].reset_index(drop=True)
    fit=conf.fit_rows(raw,fold);fit_index=pd.Index(raw.id).get_indexer(fit.id);assert (fit_index>=0).all()
    source=parent.OUT/fold;baseline=conf.OUT/fold;ids=context.id.to_numpy()
    np.testing.assert_array_equal(fit.id.to_numpy(),np.load(source/'observed_fit_ids.npy'))
    np.testing.assert_array_equal(fit[parent.TARGETS].to_numpy(),np.load(source/'observed_fit_C_H_F.npy'))
    for p in [source/'ids.npy',baseline/'ids.npy',conf.parity_dir(fold)/'ids.npy']:np.testing.assert_array_equal(ids,np.load(p))
    counts,support,weight=conf.support_weights(fit,context)
    for name,a in [('query_support',support),('query_weight',weight)]:np.testing.assert_array_equal(a,np.load(baseline/f'{name}.npy'))
    meta=read(source/'tables_manifest.json')
    assert meta['contract']=={'plan_sha256':sha(parent.OUT/'plan.json'),'observed_fit_ids_hash':ah(fit.id.to_numpy()),
        'observed_fit_C_H_F_hash':ah(fit[parent.TARGETS].to_numpy()),'fit_context_hash':ah(parent.contexts(fit[parent.COVARIATES])),
        'fit_households_hash':ah(fit.household_id.to_numpy()),'fit_rows':len(fit)}
    assert sha(source/'tables.npz')==meta['tables_sha256']
    with np.load(source/'tables.npz') as z:tables={k:z[k] for k in z.files}
    energy={t:tuple(np.load(source/f'{t}_{k}.npy') for k in ['p','q']) for t in ['cooling','heating']}
    for p,q in energy.values():
        assert p.shape==(len(ids),) and q.shape==(len(ids),3) and np.isfinite(p).all() and np.isfinite(q).all() and ((p>=0)&(p<=1)).all()
    fan={k:np.load(p) for k,p in parent.fan_sources()[fold].items()};fan['p']=np.load(conf.parity_dir(fold)/'probability.npy')
    for name in ['ids','base_ids']:
        if name in fan:np.testing.assert_array_equal(ids,fan[name])
    previous=np.load(baseline/'candidate.npy');rawprevious=np.load(baseline/'raw_candidate.npy');s10=np.load(conf.parity_dir(fold)/'candidate.npy')
    np.testing.assert_array_equal(previous,np.rint(rawprevious*4)/4);np.testing.assert_array_equal(previous[support==0],s10[support==0])
    if rebuild:
        p,detail=conf.predict(context,energy,fan,tables,weight)
        np.testing.assert_array_equal(p,rawprevious);assert detail==read(baseline/'segments.json')
    return {'fit':fit,'fit_index':fit_index,'query_mask':query,'context':context,'ids':ids,'support':support,'weight':weight,
        'tables':tables,'energy':energy,'fan':fan,'baseline':previous,'raw_baseline':rawprevious,'S10':s10}


def states(piece):
    active=piece['table']%25<15
    key=piece['row'][active]*15+piece['table'][active]%25
    unique,inverse=np.unique(key,return_inverse=True)
    row=unique//15;state=unique%15
    return active,row,state//5+1,state%5,inverse


def augmented(x,mode,bin_):
    assert len(x)==len(mode)==len(bin_) and ((mode>=1)&(mode<=3)).all() and ((bin_>=0)&(bin_<=4)).all()
    result=x.copy();result[ADDED[0]]=np.asarray(mode,np.int32);result[ADDED[1]]=np.asarray(bin_,np.int32)
    return result


def pieces(c):
    hi=old.household_index(c['tables']['households'],c['context'].household_id.to_numpy());ctx=parent.contexts(c['context'])
    for first in range(0,len(c['ids']),parent.BATCH):
        sl=slice(first,first+parent.BATCH)
        piece=old.segments(
            c['energy']['cooling'][0][sl],c['energy']['cooling'][1][sl],c['energy']['heating'][0][sl],c['energy']['heating'][1][sl],hi[sl],ctx[sl])
        yield first,sl,piece


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/classifier.txt'))
    parity=read(conf.PAR/'plan.json');assert len(parity['features'])==142
    parameters=dict(parity['parameters'],num_class=6,num_threads=3)
    plan={'base_features':parity['features'],'features':parity['features']+ADDED,'categorical_features':parity['categorical_features']+ADDED,
        'parameters':parameters,'rounds':ROUNDS,'folds':FOLDS}
    raw,x=load_data(plan);preflight={}
    files=[Path(__file__),Path(math.__file__),Path(checks.__file__),checks.ORACLE,Path(conf.__file__),Path(parent.__file__),Path(old.__file__),
        conf.PAR/'plan.json',conf.OUT/'plan.json',parent.OUT/'plan.json',conf.OUT/'confirmation/acceptance.json',
        ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/recipes/frozen_v4.json',
        ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',
        ROOT/'experiments/v10_fan_conditional_covariate_feasibility.py',
        ROOT/'experiments/results/optimization_v10/fan_conditional_covariate_feasibility/description.json',
        ROOT/'optimized/conditional_confidence_candidate/production_plan.json',ROOT/'optimized/conditional_confidence_candidate/independent_audit.json']
    files += [ROOT/'experiments/cache'/p for p in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    assert read(ROOT/'optimized/conditional_confidence_candidate/independent_audit.json')['audit_passed']
    for fold in FOLDS:
        c=control(raw,fold);mode,bin_,y,category=math.labels(*[c['fit'][t].to_numpy(float) for t in parent.TARGETS]);active=mode>0
        query_pairs=sum(len(states(piece)[1]) for _,_,piece in pieces(c))
        preflight[fold]={'joint_fit_rows':len(c['fit']),'active_classifier_rows':int(active.sum()),'class_counts':np.bincount(y[active],minlength=6).tolist(),
            'query_rows':len(c['ids']),'unique_query_row_mode_bin_pairs':query_pairs,'mean_model_queries_per_row':query_pairs/len(c['ids']),
            'same_outerfit_table_support_and_C_H_control_IDs_exact':True}
        files += conf.paths(fold)
        files += [conf.OUT/fold/n for n in ['ids.npy','candidate.npy','raw_candidate.npy','query_support.npy','query_weight.npy','segments.json','replay.json','input_manifest.json']]
        files += [conf.OUT/f'independent_{fold}_audit.json']
        assert read(conf.OUT/fold/'replay.json')['passed'] and read(conf.OUT/f'independent_{fold}_audit.json')['passed']
    report=checks.run()
    # Numeric missing values and fixed extra-state columns are not imputed from labels.
    synthetic=pd.DataFrame({'household_id':[999,np.nan],'value':[np.nan,1.]})
    joined=augmented(synthetic,np.array([1,3]),np.array([0,4]));pd.testing.assert_frame_equal(joined.iloc[:,:2],synthetic)
    plan.update({'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
        'hypothesis':'Predict active fan atoms and residual-type probabilities conditional on exogenous features plus true outer-fit mode/bin, then marginalize over frozen predicted C/H distributions.',
        'adaptive_history':'After acceptedS11 Public1.61065; descriptiveApr-Sep within-HH/mode/bin contrasts show some transferable cooling residual associations, not winter evidence or achievable score. Schedule histogram and heat-only weakzero prior are prior rejected distinct hypotheses.',
        'class_order':['F0','F5','F30','R0','R0.75','other'],'class_priority':'F0/F5/F30 first; for remaining labels R=F-min(C+H,30), R0/R.75 then other.',
        'fit':'Only outer-fit jointlyfinite C/H/F with C>0 or H>0. No idle training. Input142originalS10exogenous features plus actual categorical mode1..3/bin0..4. Actualcontinuous C/H,actualF,actualindoor never enter design; no held labels.',
        'conditional_prediction':'For each4096-row batch enumerate unique(queryrow,mode,bin) from frozen counter-rank C/H segments. Native6class probability uses suppliedx+enumeratedmode/bin only; constant across that segment, no MonteCarlo energy samples.',
        'two_joint_changes':'One model family replacing coarse probability estimates with a pooled432round6classx+mode/bin classifier, AND a fixed25percent activePMF distribution blend. This is a single complete candidate, not a causal attribution to one feature or mixing choice.',
        'positive_residual_distribution':'Other keeps originalper-table244PMF with indices0,1,2,123,126 removed and remainder normalized. If remainder is0 use same-outer-fit pooledactive-other residualPMF; if no other fit observation exists use fixedR0. No query labels or target profiles.',
        'decoder':'Active kernel=.75old244PMF+.25[pF0delta0+pF5delta5+pF30delta30+pR0clip(S)+pR.75clip(S+.75)+pOtherOldOtherResidual]. Idle kernel bitwiseold. Compact6terms plus old normalized-other cumulative-moment kernel, no per-segment244PMF.',
        'unchanged':'OriginalC/H p and lower3q, anti-rank coupling and allmode/bin crossings; originalhierarchicaltable, support w=.5n/(n+672),S10CDF,64bisection+allflatresidualatoms,quarterrounding. Indoor/cooling/heatingtargets unchanged.',
        'rounds_source':'Fixed432 from existingS10classifierSeptember deployment budget, everyfold; original142feature parameters with objective multiclass,num_class6,3CPUthreads. No validationdataset,earlystopping,weights or parametergrid. Require actual432iterations/2592trees.',
        'save_load':'Each batch prediction from saved-reloaded model must exactly equal original in-memory trained model. Replay forbids training and recomputes all saved query states/probabilities, complete CDF medians and metrics.',
        'primary_baseline':'Samefold acceptedconfidenceS11 fan. S10diagnostic only.',
        'gates':{'each_fan_delta_vs_confidence_le':0.,'mean_equal_month_weighted_delta_le':-.001,'fan_weight':.2},
        'order':list(FOLDS),'failure_policy':'Aprilnecessarynonworsefails stopsSeptember. Otherwise completeboth; failingdevstopsconfirmation, no blend/count/feature/class rescue.',
        'confirmation_if_pass':{'separate_source_plan_required':True,'winter_fit_months':[4,5,6,7,8,9],'winter_evaluation_month':2,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'same_winter_Q1_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_prediction_exact':True},
        'fit_preflight':preflight,'selfcheck':report,'missing_unknown_selfcheck':'Basefeatures with NaN and unknownHH preserved; newmode/bin always finiteenumerated; nativecategorical handling unchanged. n0weight returns exactS10.',
        'cost':'One432x6treeclassifier/fold,3CPUthreads. Prediction runs on unique row-mode-bin pairs shown inpreflight, twice first run for original/reloaded equality; modelqueries reused withinCDF64steps. Roughlyminutes to tensofminutes/fold, unmeasured. Tables244wide only once peroriginaltable; segmentstate only6probabilities.',
        'limitations':['UnchangedC/H marginal errors and counter-rank coupling remain.','Most descriptive transfer support is cooling; warm data do not establish winter improvement.','True mode/bin are privileged fit conditions; valid queries must marginalize predicted distributions, never teacherforce or substitute actual held targets.','Original142covariates include annualterms; this completefixedarchitecture may still extrapolate poorly.'],
        'no_fullfit_or_submission':True,'versions':versions(),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}})
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);save(OUT/'selfcheck.json',report)
    print('PREPARED_NO_FIT',sha(OUT/'plan.json'),'SOURCE',sha(__file__),preflight,flush=True)


def model(fold,c,x,plan,d,replay):
    import lightgbm as lgb
    if replay:
        def forbidden(*a,**k):raise AssertionError('Replay forbids fitting')
        lgb.train=forbidden
    mode,bin_,y,category=math.labels(*[c['fit'][t].to_numpy(float) for t in parent.TARGETS]);active=mode>0
    xf=augmented(x.iloc[c['fit_index'][active]],mode[active],bin_[active]);labels=y[active]
    assert list(xf.columns)==plan['features'] and len(labels)>0
    if replay:
        fallback=np.load(d/'global_other_pmf.npy');count=int(np.sum(active&(y==5)))
    else:fallback,count=math.global_other(*[c['fit'][t].to_numpy(float) for t in parent.TARGETS])
    contract={'plan_sha256':sha(OUT/'plan.json'),'joint_fit_ids_hash':ah(c['fit'].id.to_numpy()),'joint_fit_C_H_F_hash':ah(c['fit'][parent.TARGETS].to_numpy()),
        'active_fit_ids_hash':ah(c['fit'].id.to_numpy()[active]),'six_class_labels_hash':ah(labels),'active_mode_hash':ah(mode[active]),'active_bin_hash':ah(bin_[active]),
        'fit_features_hash':ah(xf.to_numpy()),'global_other_PMF_hash':ah(fallback),'global_other_observations':count,
        'features':plan['features'],'categorical_features':plan['categorical_features'],'parameters':plan['parameters'],'rounds':ROUNDS,'fit_rows':len(labels),
        'class_counts':np.bincount(labels,minlength=6).tolist(),'no_validation_dataset':True}
    d.mkdir(parents=True,exist_ok=True);path=d/'classifier.txt';meta=d/'classifier.json';direct=None
    if not replay:
        assert not path.exists() and not meta.exists(),'Nooverwrite/implicitresume'
        ds=lgb.Dataset(xf,label=labels,categorical_feature=plan['categorical_features']);print('FIT',fold,len(labels),ROUNDS,'6classes',flush=True)
        direct=lgb.train(plan['parameters'],ds,num_boost_round=ROUNDS);assert direct.current_iteration()==ROUNDS and direct.num_trees()==6*ROUNDS
        direct.save_model(str(path));save(meta,{'contract':contract,'model_sha256':sha(path),'actual_iterations':ROUNDS,'actual_trees':6*ROUNDS});del ds
    stored=read(meta);assert stored['contract']==contract and stored['model_sha256']==sha(path)
    loaded=lgb.Booster(model_file=str(path));assert loaded.feature_name()==plan['features'] and loaded.current_iteration()==ROUNDS and loaded.num_trees()==6*ROUNDS
    for name,a in [('active_fit_ids',c['fit'].id.to_numpy()[active]),('six_class_labels',labels),('active_mode',mode[active]),('active_bin',bin_[active]),('global_other_pmf',fallback)]:save_array(d/f'{name}.npy',a,replay)
    del xf;gc.collect()
    return loaded,direct,math.components(c['tables'],fallback)


def predict(model,direct,c,x,parts,d,replay):
    xv=x.loc[c['query_mask']].reset_index(drop=True);prediction=np.empty(len(xv));detail=[];folder=d/'query_probabilities';folder.mkdir(exist_ok=True)
    for first,sl,piece in pieces(c):
        active,row,mode,bin_,inverse=states(piece);design=augmented(xv.iloc[first+row],mode,bin_)
        probability=np.zeros((len(piece['row']),6))
        if len(row):
            output=model.predict(design,num_threads=3)
            assert output.shape==(len(row),6) and np.isfinite(output).all() and (output>=0).all()
            np.testing.assert_allclose(output.sum(axis=1),1.,rtol=0,atol=2e-12)
            if direct is not None:np.testing.assert_array_equal(output,direct.predict(design,num_threads=3))
            probability[active]=output[inverse]
        else:output=np.zeros((0,6))
        values={'query_row':first+row,'mode':mode,'bin':bin_,'probability':output};path=folder/f'{first:09d}.npz'
        if replay:
            with np.load(path) as z:
                assert set(z.files)==set(values)
                for k,a in values.items():np.testing.assert_array_equal(z[k],a)
        else:assert not path.exists();np.savez(path,**values)
        prediction[sl]=math.weighted_median(parts,piece,probability,*[c['fan'][k][sl] for k in ['bp','bq','p','q']],c['weight'][sl])
        detail.append({'start':first,'rows':len(prediction[sl]),'segments':len(piece['row']),'unique_active_states':len(row),
            'query_feature_hash':ah(design.to_numpy()),'query_probability_file_sha256':sha(path),'piece_hashes':{k:ah(v) for k,v in piece.items()}})
    np.testing.assert_array_equal(prediction[c['support']==0],c['raw_baseline'][c['support']==0])
    return prediction,detail


def run(fold,replay=False):
    assert 'torch' not in sys.modules
    plan=read(OUT/'plan.json');verify(plan)
    def forbidden(*a,**k):raise AssertionError('Original table fitting is forbidden; replay also forbids fitting global-other distribution')
    old.fit_tables=forbidden
    if replay:math.global_other=forbidden
    if fold=='september':assert read(OUT/'april/metrics.json')['overall']['fan_delta_vs_confidence']<=0
    raw,x=load_data(plan);c=control(raw,fold,rebuild=True);d=OUT/fold;tick=time.monotonic()
    if replay:assert (d/'metrics.json').exists()
    loaded,direct,parts=model(fold,c,x,plan,d,replay)
    prediction,detail=predict(loaded,direct,c,x,parts,d,replay);candidate=np.rint(prediction*4)/4
    for name,a in [('ids',c['ids']),('query_support',c['support']),('query_weight',c['weight']),('raw_candidate',prediction),('candidate',candidate),('baseline',c['baseline']),('S10',c['S10'])]:save_array(d/f'{name}.npy',a,replay)
    save(d/'segments.json',detail)
    # First held-label access, after complete query distributions and predictions.
    y=raw.loc[c['query_mask'],'fan_energy'].to_numpy(float);t=raw.loc[c['query_mask'],'Outdoor_Temperature'].to_numpy(float);observed=np.isfinite(y);metrics={}
    for name,take in {'overall':observed,'cold_lt50':observed&(t<50),'extreme_le30':observed&(t<=30),'unseen':observed&(c['support']==0),'truth0':y==0,'truth5':y==5,'truth30':y==30}.items():
        if not take.any():continue
        a,b,z=[float(abs(y[take]-p[take]).mean()) for p in [c['baseline'],c['S10'],candidate]]
        metrics[name]={'rows':int(take.sum()),'confidence_mae':a,'S10_mae':b,'candidate_mae':z,'fan_delta_vs_confidence':z-a,'weighted_delta_vs_confidence':.2*(z-a),'fan_delta_vs_S10_diagnostic':z-b}
    save(d/'metrics.json',metrics);verify(plan)
    completed=[f for f in FOLDS if (OUT/f/'metrics.json').exists()];delta={f:read(OUT/f/'metrics.json')['overall']['fan_delta_vs_confidence'] for f in completed}
    if max(delta.values())>0 or len(completed)==2:
        mean=.2*float(np.mean(list(delta.values())))
        save(OUT/'selection.json',{'passed':len(completed)==2 and max(delta.values())<=0 and mean<=-.001,'completed_folds':completed,'fan_deltas_vs_confidence':delta,'mean_weighted_delta':mean,'production_eligible':False})
    if replay:save(d/'replay.json',{'passed':True,'training_calls_forbidden':True,'saved_models_all_query_states_probabilities_CDF_predictions_metrics_exact':True})
    else:save(d/'timing.json',{'total_run_seconds':time.monotonic()-tick,'all_query_probability_save_reload_exact':True})
    print(fold,json.dumps(metrics['overall']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);p.add_argument('--fold',choices=FOLDS,default='april');p.add_argument('--replay',action='store_true');a=p.parse_args()
    prepare() if a.mode=='prepare' else run(a.fold,a.replay)
