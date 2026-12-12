"""Fixed864-round fan-classifier confirmation, winter first, vs S10."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,gc,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_fan_classifier_extended as dev
m=dev.m
import numpy as np
OUT=dev.OUT/'confirmation'
FOLDS={'winter':2,'march':3,'may':5,'july':7,'august':8}

def control(fold,ids,plan):
    v={k:np.load(ROOT/p) for k,p in plan['paths'][fold].items()}
    for k in ['ids','base_ids','parity_ids']:
        if k in v:np.testing.assert_array_equal(v[k],ids)
    np.testing.assert_array_equal(combine(v,v['probability']),v['baseline'])
    return v

def combine(v,p):return m.pool.processed(m.pool.pooled_median(v['base_probability'],v['base_quantiles'],p,v['quantiles']))

def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/classifier.txt'))
    for name,key in [('selection.json','passed'),('replay_audit.json','passed'),('independent_audit.json','passed')]:assert m.read(dev.OUT/name)[key]
    spec=m.read(dev.OUT/'plan.json')
    for p,h in spec['source_sha256'].items():assert m.sha(ROOT/p)==h,p
    original=m.read(m.pool.OUT/'confirmation/plan.json')
    paths={};files=[Path(__file__),Path(dev.__file__),Path(m.__file__),dev.OUT/'plan.json',dev.OUT/'selection.json',dev.OUT/'replay_audit.json',dev.OUT/'independent_audit.json',m.pool.OUT/'confirmation/plan.json',m.OUT/'confirmation/acceptance.json',m.OUT/'confirmation/independent_audit.json']
    files += [ROOT/p for p in spec['source_sha256']]
    for f in [*FOLDS,'Q1']:
        paths[f]=dict(original['paths'][f])
        paths[f].update(probability=str((m.OUT/'confirmation'/f/'probability.npy').relative_to(ROOT)),
                        parity_ids=str((m.OUT/'confirmation'/f/'ids.npy').relative_to(ROOT)),
                        baseline=str((m.OUT/'confirmation'/f/'candidate.npy').relative_to(ROOT)))
        files += [ROOT/p for p in paths[f].values()]
        if f!='Q1':files += [m.OUT/'confirmation'/f/'models'/n for n in ['classifier.txt','classifier.json']]
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'rounds':864,'prefix_rounds':432,
        'development_plan_sha256':m.sha(dev.OUT/'plan.json'),'features':spec['features'],'categorical_features':spec['categorical_features'],'parameters':spec['parameters'],
        'folds':FOLDS,'paths':paths,'winter_fit_months':[4,5,6,7,8,9],
        'fit':'Finite fan outer-fit rows; all months before forward query, Apr-Sep for winter. Fixed864 rounds, no evaluation set or early stop. Original432prefix probabilities must exactly match accepted S10 before scoring.',
        'unchanged':'142features, classifier parameters, five positive q heads and base,25/75CDF median andquarter rounding; only boosting budget doubles.',
        'baseline':'Current accepted S10 on identical query IDs; Q1 is same winter checkpoint without refit.',
        'gates':{'winter_fan_delta_le':0.,'forward_months':[3,5,7,8],'forward_mean_lt':0.,'forward_min_improved':3,'each_forward_delta_le':.01,'Q1_quarter_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_exact':True},
        'failure_policy':'Winter first; stop immediately if winter>0 or any forward>+.01. No budget,weight,feature rescue. Four forward gates required before Q1. No production/CSV in this runner.',
        'limitations':'Repeated robustness folds are adaptive evidence; winter/Q1 are retrospective and cover only a subset of households.',
        'versions':spec['versions'],'source_sha256':{str(p.relative_to(ROOT)):m.sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=m.read(OUT/'plan.json')['declared_utc']
    m.save(OUT/'plan.json',plan);print('FROZEN',m.sha(OUT/'plan.json'),flush=True)

def fit_predict(fit,x,xv,ids,fold,plan,replay):
    observed=np.isfinite(fit.fan_energy.to_numpy(float));labels=m.classes(fit.loc[observed,'fan_energy'].to_numpy(float))
    d=OUT/fold;d.mkdir(parents=True,exist_ok=True)
    contract={'confirmation_plan_sha256':m.sha(OUT/'plan.json'),'fit_ids_sha256':m.ahash(fit.id.to_numpy()),'fit_labels_sha256':m.ahash(fit.fan_energy.to_numpy()),
        'observed_fit_ids_sha256':m.ahash(fit.loc[observed,'id'].to_numpy()),'class_labels_sha256':m.ahash(labels),'class_counts':np.bincount(labels,minlength=4).tolist(),
        'query_ids_sha256':m.ahash(ids),'observed_features_sha256':m.ahash(x.loc[observed].to_numpy()),'query_features_sha256':m.ahash(xv.to_numpy()),
        'rounds':864,'parameters':plan['parameters'],'features':plan['features'],'validation_in_fit':False}
    modelpath=d/'classifier.txt';meta=d/'classifier.json';oldp=np.load(m.OUT/'confirmation'/fold/'probability.npy')
    if not replay:
        assert not modelpath.exists() and not meta.exists()
        ds=m.lgb.Dataset(x.loc[observed],label=labels,categorical_feature=plan['categorical_features'])
        model=m.lgb.train(plan['parameters'],ds,num_boost_round=864)
        np.testing.assert_array_equal(model.predict(xv,num_iteration=432,num_threads=3),oldp)
        first=model.predict(xv,num_threads=3);model.save_model(str(modelpath));del model,ds
        m.save(meta,{'contract':contract,'model_sha256':m.sha(modelpath),'prediction_sha256':m.ahash(first)})
    evidence=m.read(meta);assert evidence['contract']==contract and m.sha(modelpath)==evidence['model_sha256']
    model=m.lgb.Booster(model_file=str(modelpath));assert model.num_trees()==3456 and model.feature_name()==plan['features']
    p=model.predict(xv,num_threads=3);prefix=model.predict(xv,num_iteration=432,num_threads=3)
    np.testing.assert_array_equal(prefix,oldp);assert m.ahash(p)==evidence['prediction_sha256']
    if not replay:np.testing.assert_array_equal(first,p)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-12)
    m.array(d/'prefix_probability.npy',prefix);del model;gc.collect()
    return p

def save_fold(fold,ids,p,baseline,candidate,report):
    for name,v in [('ids',ids),('probability',p),('baseline',baseline),('candidate',candidate)]:m.array(OUT/fold/f'{name}.npy',v)
    m.save(OUT/fold/'metrics.json',report)

def finish(result,replay):
    m.save(OUT/'acceptance.json',result)
    if replay:m.save(OUT/'replay_audit.json',{'passed':True,'training_forbidden':True,'all_saved_models_prefix432_predictions_and_metrics_exact':True,'acceptance_sha256':m.sha(OUT/'acceptance.json')})
    print(json.dumps(result,indent=2),flush=True)

def run(replay=False):
    plan=m.read(OUT/'plan.json');assert plan['versions']=={'lightgbm':m.lgb.__version__,'numpy':np.__version__,'pandas':m.pd.__version__}
    for p,h in plan['source_sha256'].items():assert m.sha(ROOT/p)==h,p
    if replay:
        def forbidden(*a,**k):raise AssertionError('No fit during saved-model replay')
        m.lgb.train=forbidden
        assert (OUT/'acceptance.json').exists()
    raw,x=m.load_features();reports={}
    for fold,month in FOLDS.items():
        fm=raw.timestamp.dt.month.isin(plan['winter_fit_months']) if fold=='winter' else raw.timestamp.dt.month.lt(month)
        vm=raw.timestamp.dt.month.eq(month);fit=raw.loc[fm,['id','fan_energy']].reset_index(drop=True);v=raw.loc[vm].reset_index(drop=True);ids=v.id.to_numpy()
        c=control(fold,ids,plan)
        print('FOLD',fold,'fit',len(fit),flush=True)
        p=fit_predict(fit,x.loc[fm].reset_index(drop=True),x.loc[vm].reset_index(drop=True),ids,fold,plan,replay)
        candidate=combine(c,p);report=m.score(v,c['baseline'],candidate);reports[fold]=report
        save_fold(fold,ids,p,c['baseline'],candidate,report);print(fold,json.dumps(report['overall']),flush=True)
        if report['overall']['fan_delta']>(0. if fold=='winter' else .01):
            finish({'production_eligible':False,'reason':f'{fold} necessary gate failed','completed_folds':list(reports),'Q1_scored':False,'plan_sha256':m.sha(OUT/'plan.json')},replay);return
    ds=[reports[f]['overall']['fan_delta'] for f in ['march','may','july','august']]
    gates={'winter_nonworse':reports['winter']['overall']['fan_delta']<=0,'forward_mean_negative':float(np.mean(ds))<0,'at_least3of4':sum(v<0 for v in ds)>=3,'each_forward_le01':max(ds)<=.01}
    result={'production_eligible':False,'gates':gates,'mean_forward_weighted_delta':.2*float(np.mean(ds)),'completed_folds':list(reports),'Q1_scored':False,'plan_sha256':m.sha(OUT/'plan.json')}
    if all(gates.values()):
        vm=raw.timestamp.dt.month.le(3);v=raw.loc[vm].reset_index(drop=True);ids=v.id.to_numpy();xv=x.loc[vm].reset_index(drop=True)
        path=OUT/'winter/classifier.txt';assert m.sha(path)==m.read(OUT/'winter/classifier.json')['model_sha256']
        model=m.lgb.Booster(model_file=str(path));p=model.predict(xv,num_threads=3);prefix=model.predict(xv,num_iteration=432,num_threads=3)
        np.testing.assert_array_equal(prefix,np.load(m.OUT/'confirmation/Q1/probability.npy'))
        c=control('Q1',ids,plan);candidate=combine(c,p);feb=v.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(p[feb],np.load(OUT/'winter/probability.npy'));np.testing.assert_array_equal(candidate[feb],np.load(OUT/'winter/candidate.npy'))
        report={'quarter':m.score(v,c['baseline'],candidate),'months':{},'same_winter_model':True,'February_exact':True,'retrospective_not_independent':True}
        for month in [1,2,3]:
            use=v.timestamp.dt.month.eq(month).to_numpy();report['months'][str(month)]=m.score(v.loc[use].reset_index(drop=True),c['baseline'][use],candidate[use])
        passed=report['quarter']['overall']['fan_delta']<0 and max(r['overall']['fan_delta'] for r in report['months'].values())<=.01
        report['passed']=passed;m.array(OUT/'Q1/prefix_probability.npy',prefix);save_fold('Q1',ids,p,c['baseline'],candidate,report)
        result.update(production_eligible=passed,Q1_scored=True,Q1_passed=passed)
    finish(result,replay)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','run','replay']);a=parser.parse_args()
    prepare() if a.mode=='prepare' else run(a.mode=='replay')
