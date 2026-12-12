"""Fixed doubling of the accepted S10 classifier, with exact prefix checks."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,sys,gc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_fan_half_hour as m
import numpy as np
import lightgbm as lgb
OUT=ROOT/'experiments/results/optimization_v10/fan_classifier_extended'
sha,save,array,read=m.sha,m.save,m.array,m.read
FOLDS={'april':4,'september':9}

def parent_dir(fold):return m.OUT/'development'/fold

def prepare():
    assert not list(OUT.glob('*/metrics.json'))
    spec=read(m.OUT/'plan.json');assert spec['rounds']=={'april':196,'september':432}
    assert read(m.OUT/'confirmation/acceptance.json')['production_eligible']
    assert read(m.OUT/'confirmation/predict_only_audit.json')['passed']
    assert read(m.OUT/'confirmation/independent_audit.json')['audit_passed']
    files=[Path(__file__),Path(m.__file__),m.OUT/'plan.json',m.OUT/'confirmation/acceptance.json',
           m.OUT/'confirmation/predict_only_audit.json',m.OUT/'confirmation/independent_audit.json']
    files += [ROOT/p for p in spec['source_sha256']]
    checks={}
    for f in FOLDS:
        d=parent_dir(f)
        paths=m.input_paths(f);files+=list(paths.values())
        files += [d/n for n in ['ids.npy','probability.npy','candidate.npy','integrity.json','models/classifier.txt','models/classifier.json']]
        for p,h in read(d/'integrity.json')['files_sha256'].items():assert sha(ROOT/p)==h,p
        controls={k:np.load(p) for k,p in paths.items()};p=np.load(d/'probability.npy')
        np.testing.assert_array_equal(controls['ids'],np.load(d/'ids.npy'))
        np.testing.assert_array_equal(m.pool.processed(m.pool.pooled_median(controls['base_probability'],controls['base_quantiles'],p,controls['quantiles'])),np.load(d/'candidate.npy'))
        checks[f]={'S10_CDF_baseline_exact':True,'old_classifier_rounds':spec['rounds'][f]}
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
          'hypothesis':'The four-state S10 classifier may benefit from a fixed larger boosting budget; original rounds were inherited, not evidence of convergence for this four-state/parity representation.',
          'features':spec['features'],'categorical_features':spec['categorical_features'],'parameters':spec['parameters'],
          'old_rounds':spec['rounds'],'new_rounds':{f:2*n for f,n in spec['rounds'].items()},
          'fit':'From scratch with identical features/parameters/finitefan cohort; no validation dataset or early stopping. Require new model prefix at original round count to exactly equal saved S10 probabilities before candidate scoring.',
          'unchanged':'All five conditional quantiles, legacy base, 25/75 CDF mixture, median algorithm, 0.25 rounding, other3targets.',
          'development':FOLDS,'gates':{'both_fan_deltas_vs_S10_le':0.,'mean_equal_month_weighted_delta_le':-.001},
          'failure_policy':'Both development folds fixed; no round/weight rescue. No production or confirmation in this script.',
          'confirmation_if_pass':'Freeze separately:864 rounds winterAprSep->Feb first delta<=0; March/May/July/Aug all864,>=3improve mean<0 each<=.01 vsS10; samewinter Q1 quarter<0 eachmonth<=.01 andFebexact.',
          'limitations':'Adaptive repeatedly used folds. No claim original432 reached an iteration limit; doubling may overfit.',
          'versions':spec['versions'],'baseline_checks':checks,
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);print('FROZEN',sha(OUT/'plan.json'),flush=True)

def run(replay=False):
    plan=read(OUT/'plan.json');assert plan['versions']=={'lightgbm':lgb.__version__,'numpy':np.__version__,'pandas':m.pd.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    if replay:
        def forbidden(*a,**k):raise AssertionError('Replay may not fit')
        lgb.train=forbidden
    raw,x=m.load_features();assert list(x.columns)==plan['features'];reports={}
    for f,month in FOLDS.items():
        fm=raw.timestamp.dt.month.lt(month);vm=raw.timestamp.dt.month.eq(month)
        fit=raw.loc[fm,['id','fan_energy']].reset_index(drop=True);v=raw.loc[vm].reset_index(drop=True)
        xf=x.loc[fm].reset_index(drop=True);xv=x.loc[vm].reset_index(drop=True);ids=v.id.to_numpy()
        obs=np.isfinite(fit.fan_energy.to_numpy(float));labels=m.classes(fit.loc[obs,'fan_energy'].to_numpy(float))
        d=OUT/f;d.mkdir(parents=True,exist_ok=True);old_dir=parent_dir(f)
        oldp=np.load(old_dir/'probability.npy');np.testing.assert_array_equal(ids,np.load(old_dir/'ids.npy'))
        model_path=d/'classifier.txt';meta_path=d/'classifier.json';rounds=plan['new_rounds'][f];prefix_rounds=plan['old_rounds'][f]
        contract={'plan_sha256':sha(OUT/'plan.json'),'features':plan['features'],'parameters':plan['parameters'],'rounds':rounds,
                  'fit_ids_sha256':m.ahash(fit.id.to_numpy()),'fit_labels_sha256':m.ahash(fit.fan_energy.to_numpy()),
                  'observed_fit_ids_sha256':m.ahash(fit.loc[obs,'id'].to_numpy()),'class_labels_sha256':m.ahash(labels),
                  'evaluation_ids_sha256':m.ahash(ids),'observed_rows':int(obs.sum()),'class_counts':np.bincount(labels,minlength=4).tolist(),
                  'fit_parity_sha256':m.ahash(xf[m.NEW].to_numpy()),'evaluation_parity_sha256':m.ahash(xv[m.NEW].to_numpy()),'validation_in_fit':False}
        if replay:
            meta=read(meta_path);assert meta['contract']==contract and sha(model_path)==meta['model_sha256']
            for name in ['ids.npy','probability.npy','prefix_probability.npy','baseline.npy','candidate.npy','metrics.json']:assert (d/name).exists()
        else:
            assert not model_path.exists() and not meta_path.exists()
            ds=lgb.Dataset(xf.loc[obs],label=labels,categorical_feature=plan['categorical_features'])
            model=lgb.train(plan['parameters'],ds,num_boost_round=rounds)
            prefix=model.predict(xv,num_iteration=prefix_rounds,num_threads=3)
            np.testing.assert_array_equal(prefix,oldp)
            first=model.predict(xv,num_threads=3);model.save_model(str(model_path));del ds,model
        model=lgb.Booster(model_file=str(model_path));assert model.num_trees()==rounds*4 and model.feature_name()==plan['features']
        p=model.predict(xv,num_threads=3);prefix=model.predict(xv,num_iteration=prefix_rounds,num_threads=3)
        np.testing.assert_array_equal(prefix,oldp)
        assert p.shape==(len(ids),4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-12)
        if not replay:
            np.testing.assert_array_equal(first,p)
            save(meta_path,{'contract':contract,'model_sha256':sha(model_path),'saved_reload_exact':True,'prefix_to_original_probability_exact':True})
        c=m.load_control(f,ids);baseline=np.load(old_dir/'candidate.npy')
        np.testing.assert_array_equal(m.pool.processed(m.pool.pooled_median(c['base_probability'],c['base_quantiles'],oldp,c['quantiles'])),baseline)
        candidate=m.pool.processed(m.pool.pooled_median(c['base_probability'],c['base_quantiles'],p,c['quantiles']))
        for n,a in [('ids',ids),('probability',p),('prefix_probability',prefix),('baseline',baseline),('candidate',candidate)]:array(d/(n+'.npy'),a)
        report=m.score(v,baseline,candidate);save(d/'metrics.json',report);reports[f]=report
        print(f,json.dumps(report['overall']),flush=True);del model,xf,xv;gc.collect()
    ds=[reports[f]['overall']['fan_delta'] for f in FOLDS];mean=.2*float(np.mean(ds))
    decision={'passed':max(ds)<=0 and mean<=-.001,'deltas_vs_S10':dict(zip(FOLDS,ds)),'mean_weighted_delta':mean,'production_eligible':False,'plan_sha256':sha(OUT/'plan.json')}
    save(OUT/'selection.json',decision)
    if replay:save(OUT/'replay_audit.json',{'passed':True,'training_forbidden':True,'saved_models_prefix_arrays_metrics_exact':True})
    print(json.dumps(decision,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run','replay']);a=parser.parse_args()
    prepare() if a.mode=='prepare' else run(a.mode=='replay')
