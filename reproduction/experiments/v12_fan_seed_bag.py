"""One fixed three-seed S10 fan classifier probability bag inside S11 CDF.

Two new classifiers use the unchanged 142-feature S10 architecture. Only its
root seed changes; original classifier and both new probabilities average 1/3.
No native fit is allowed before root's source-only prefit review and freeze.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import sys
for key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_fan_conditional_atoms as common
conf, parent, old = common.conf, common.parent, common.old
sha, ah, save, array = common.sha, common.ah, common.save, common.array
OUT = ROOT/'experiments/results/optimization_v12/fan_seed_bag'
SEEDS = [20261020, 20261021]
FOLDS = {'april':4, 'september':9}


def read(p):
    return json.loads(Path(p).read_text())


def versions():
    return {k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}


def classes(y):
    y = np.asarray(y, float)
    assert np.isfinite(y).all() and ((y>=0)&(y<=30)).all()
    answer = np.full(len(y), 2, np.int32)
    answer[y==0] = 0;answer[y==5] = 1;answer[y==30] = 3
    return answer


def average(ids, original_ids, original, others):
    np.testing.assert_array_equal(ids, original_ids)
    assert len(others)==2
    probabilities = [np.asarray(original,float), *[np.asarray(p,float) for p in others]]
    for p in probabilities:
        assert p.shape==(len(ids),4) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        np.testing.assert_allclose(p.sum(1),1.,atol=2e-12,rtol=0)
    result = (probabilities[0]+probabilities[1]+probabilities[2])/3.
    np.testing.assert_allclose(result.sum(1),1.,atol=2e-12,rtol=0)
    return result


def selfcheck():
    ids = np.array([20,8,31,17]);p = np.eye(4)
    a,b = np.roll(p,1,axis=1),np.roll(p,2,axis=1)
    got = average(ids,ids,p,[a,b])
    np.testing.assert_array_equal(got,(p+a+b)/3.)
    np.testing.assert_array_equal(average(ids,ids,p,[p,p]),p)
    order = np.array([3,0,2,1])
    np.testing.assert_array_equal(average(ids[order],ids[order],p[order],[a[order],b[order]]),got[order])
    try:
        average(ids,ids[::-1],p,[a,b])
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatched query IDs accepted')
    np.testing.assert_array_equal(classes([0,5,.25,29.75,30]),[0,1,2,2,3])
    return {'passed':True,'synthetic_only':True,'fixed_three_probability_average_exact':True,
            'identical_members_preserved':True,'row_permutation_exact':True,'ID_mismatch_rejected':True,
            'class_order_zero_five_interior_thirty':True}


def verify(plan):
    assert plan['versions']==versions()
    for p,h in plan['source_sha256'].items():
        assert sha(ROOT/p)==h,p


def dataset(raw,x,fold):
    month = FOLDS[fold]
    fm = raw.timestamp.dt.month.lt(month)
    vm = raw.timestamp.dt.month.eq(month)
    fit = raw.loc[fm,['id','fan_energy']].reset_index(drop=True)
    yall = fit.fan_energy.to_numpy(float);observed = np.isfinite(yall)
    xf = x.loc[fm].reset_index(drop=True).loc[observed]
    xv = x.loc[vm].reset_index(drop=True)
    ids = raw.loc[vm,'id'].to_numpy();labels = classes(yall[observed])
    original = read(conf.parity_dir(fold)/'models/classifier.json')['contract']
    contracts = {'fit_ids_sha256':ah(fit.id.to_numpy()),'fit_fan_labels_sha256':ah(yall),
                 'observed_mask_sha256':ah(observed),'head_fit_ids_sha256':ah(fit.id.to_numpy()[observed]),
                 'head_class_labels_sha256':ah(labels),'evaluation_ids_sha256':ah(ids),
                 'fit_parity_sha256':ah(x.loc[fm,'half_hour_slot'].to_numpy()),
                 'evaluation_parity_sha256':ah(xv.half_hour_slot.to_numpy()),
                 'observed_rows':len(labels),'class_counts':np.bincount(labels,minlength=4).tolist()}
    for k,v in contracts.items():
        assert original[k]==v,(fold,k)
    return xf,xv,labels,ids,contracts


def prepare():
    assert not list(OUT.glob('*/models/*/classifier.txt')) and not list(OUT.glob('*/metrics.json'))
    review = read(OUT/'prefit_review.json')
    assert review['approved'] and review['candidate_source_sha256']==sha(__file__)
    parity = read(conf.PAR/'plan.json')
    assert parity['rounds']=={'april':196,'september':432} and len(parity['features'])==142
    params = parity['parameters']
    assert params['seed']==20261008 and params['num_threads']==3 and params['num_class']==4
    raw,x = common.load_data({'base_features':parity['features']})
    files = [Path(__file__),Path(common.__file__),Path(conf.__file__),Path(parent.__file__),Path(old.__file__),
             ROOT/'experiments/v9_distribution_pool.py',OUT/'prefit_review.json',conf.PAR/'plan.json',
             conf.OUT/'plan.json',parent.OUT/'plan.json',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [ROOT/'experiments/cache'/p for p in ['train.pkl','train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    preflight = {}
    for fold in FOLDS:
        c = common.control(raw,fold)
        xf,xv,y,ids,contract = dataset(raw,x,fold)
        np.testing.assert_array_equal(ids,c['ids'])
        model = conf.parity_dir(fold)/'models/classifier.json'
        stored = read(model)
        assert stored['contract']['parameters']==params and stored['contract']['features']==parity['features']
        assert stored['contract']['rounds']==parity['rounds'][fold]
        assert sha(model.with_suffix('.txt'))==stored['model_sha256']
        preflight[fold] = {**contract,'fit_design_sha256':ah(xf.to_numpy()),'query_design_sha256':ah(xv.to_numpy()),'query_rows':len(ids)}
        files += conf.paths(fold)+[model,model.with_suffix('.txt')]
        files += [conf.OUT/fold/p for p in ['ids.npy','candidate.npy','raw_candidate.npy','query_support.npy','query_weight.npy','segments.json','replay.json','input_manifest.json']]
        files += [conf.OUT/f'independent_{fold}_audit.json']
    plan = {'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,
            'hypothesis':'Average stochastic variance of the same unchanged S10 four-state architecture across three root seeds inside acceptedS11.',
            'adaptive_history':'After crossmode prior April rejection and previous different-architecture capacity probability average; this is distinct same-design seed bagging, no successful candidate outcome chosen its seeds/weights.',
            'seeds':SEEDS,'original_seed':20261008,'features':parity['features'],'categorical_features':parity['categorical_features'],
            'parameters':params,'rounds':parity['rounds'],'fit_scope':'Strictly prior months, finitefan only; unchanged labels0/F5/interior/F30. NojointC/H/F filtering of classifier rows.',
            'seed_parameters':'For eachnewmember only parameter seed changes. All existingexplicit parameters preserved, no new explicitfeature/bagging/data seeds introduced.',
            'fixed_formula':'p=(originalS10p+pSeed20261020+pSeed20261021)/3; original5q/baseC/H/tables/supportweight unchanged. ApplysameS11CDFmedian64atoms andquarterrounding.',
            'zero_support':'n0 retains exact existing fallback algorithm applied to bagged S10p; n0 outputs may differ from originalS11 because the four-state probability is the intended changed component.',
            'model_calls':2,'sequential_training':True,'num_threads':3,'early_stopping':False,'no_validation_dataset':True,
            'save_load':'Every newlyfit prediction must equal saved-reloadednative exactly; persistmodel/allrowprobabilities. Replay forbids lgb.train and histogramfits, verifiesfullcontracts/model hashes/probabilities/CDFmetrics.',
            'other_targets':'Indoor/cooling/heating outputs untouched; only fan final prediction changes.',
            'order':list(FOLDS),'gates':{'each_fan_delta_vs_confidence_le':0.,'mean_equal_month_weighted_delta_le':-.001,'fan_weight':.2},
            'failure_policy':'Aprilworse stopsSeptember. Bothnonworse andmeanweighted<=-.001 required; no seed/member/weightselection rescue.',
            'confirmation_if_pass':{'separate_source_plan_required':True,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'Q1overall_delta_lt':0.,'each_Q1_month_delta_le':.01,'Februaryexact':True},
            'preflight':preflight,'selfcheck':selfcheck(),'versions':versions(),'production_eligible':False,
            'limitations':['Averagedclassification probability may not improve MAE median.','Unchanged nativebias, fanquantiles,C/H errors and coldHHsupport remain.','Twoextra classifier costs per fold anddeployment.','Repeated validation months provide adaptiveevidence, not pristineholdouts.'],
            'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():
        plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);save(OUT/'selfcheck.json',plan['selfcheck'])
    print('PREPARED_NO_FIT',sha(OUT/'plan.json'),'SOURCE',sha(__file__),flush=True)


def member(fold,seed,xf,xv,y,ids,contract,plan,replay):
    import lightgbm as lgb
    d = OUT/fold/'models'/str(seed);d.mkdir(parents=True,exist_ok=True)
    path = d/'classifier.txt';meta_path = d/'classifier.json'
    params = dict(plan['parameters'],seed=seed)
    rounds = plan['rounds'][fold]
    expected = {**contract,'plan_sha256':sha(OUT/'plan.json'),'features':plan['features'],
                'categorical_features':plan['categorical_features'],'parameters':params,'rounds':rounds,
                'fit_design_sha256':ah(xf.to_numpy()),'query_design_sha256':ah(xv.to_numpy()),'no_validation_dataset':True}
    if not replay:
        assert not path.exists() and not meta_path.exists(),'Nooverwrite/implicitresume'
        ds = lgb.Dataset(xf,label=y,categorical_feature=plan['categorical_features'])
        print('FIT',fold,seed,len(y),rounds,flush=True)
        model = lgb.train(params,ds,num_boost_round=rounds)
        assert model.current_iteration()==rounds and model.num_trees()==4*rounds
        direct = model.predict(xv,num_threads=3)
        model.save_model(str(path));del model,ds
    else:
        meta = read(meta_path)
        assert meta['contract']==expected and meta['model_sha256']==sha(path)
    loaded = lgb.Booster(model_file=str(path))
    assert loaded.feature_name()==plan['features'] and loaded.current_iteration()==rounds and loaded.num_trees()==4*rounds
    p = loaded.predict(xv,num_threads=3)
    if not replay:
        np.testing.assert_array_equal(p,direct)
        save(meta_path,{'contract':expected,'model_sha256':sha(path),'actual_iterations':rounds,'actual_trees':4*rounds,
                        'probability_sha256':ah(p),'save_reload_exact':True})
    else:
        assert ah(p)==meta['probability_sha256']
        assert (d/'probability.npy').exists()
    array(d/'probability.npy',p)
    return p


def run(fold,replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan = read(OUT/'plan.json');verify(plan)
    def forbidden(*a,**k):
        raise AssertionError('Histogramfitting forbidden; replay additionally forbids nativefitting')
    old.fit_tables = forbidden
    if replay:
        lgb.train = forbidden
    if fold=='september':
        assert read(OUT/'april/metrics.json')['overall']['fan_delta_vs_confidence']<=0
    raw,x = common.load_data({'base_features':plan['features']})
    c = common.control(raw,fold,rebuild=True)
    xf,xv,y,ids,contract = dataset(raw,x,fold)
    preflight = {**contract,'fit_design_sha256':ah(xf.to_numpy()),'query_design_sha256':ah(xv.to_numpy()),'query_rows':len(ids)}
    assert preflight==plan['preflight'][fold]
    others = [member(fold,seed,xf,xv,y,ids,contract,plan,replay) for seed in SEEDS]
    p = average(ids,c['ids'],c['fan']['p'],others)
    fan = dict(c['fan'],p=p)
    prediction,detail = conf.predict(c['context'],c['energy'],fan,c['tables'],c['weight'])
    candidate = np.rint(prediction*4)/4
    assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=30)).all()
    d = OUT/fold
    for name,a in [('ids',ids),('probability',p),('query_support',c['support']),('query_weight',c['weight']),('raw_candidate',prediction),('candidate',candidate),('baseline',c['baseline'])]:
        if replay:
            assert (d/f'{name}.npy').exists()
        array(d/f'{name}.npy',a)
    save(d/'segments.json',detail)
    # Held labels accessed only after all native/CDF predictions are complete.
    truth = raw.loc[c['query_mask'],'fan_energy'].to_numpy(float)
    temperature = raw.loc[c['query_mask'],'Outdoor_Temperature'].to_numpy(float)
    ok = np.isfinite(truth);metrics = {}
    for name,take in {'overall':ok,'cold_lt50':ok&(temperature<50),'extreme_le30':ok&(temperature<=30),'unseen':ok&(c['support']==0),'truth0':truth==0,'truth5':truth==5,'truth30':truth==30}.items():
        if not take.any():
            continue
        a,b = [float(abs(truth[take]-p[take]).mean()) for p in [c['baseline'],candidate]]
        metrics[name] = {'rows':int(take.sum()),'confidence_mae':a,'candidate_mae':b,'fan_delta_vs_confidence':b-a,'weighted_delta':.2*(b-a)}
    save(d/'metrics.json',metrics);verify(plan)
    completed = [f for f in FOLDS if (OUT/f/'metrics.json').exists()]
    deltas = {f:read(OUT/f/'metrics.json')['overall']['fan_delta_vs_confidence'] for f in completed}
    if max(deltas.values())>0 or len(completed)==2:
        mean = .2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json',{'passed':len(completed)==2 and max(deltas.values())<=0 and mean<=-.001,'completed_folds':completed,'fan_deltas_vs_confidence':deltas,'mean_weighted_delta':mean,'production_eligible':False})
    if replay:
        save(d/'replay.json',{'passed':True,'native_training_calls':0,'histogram_fits':0,'savednative_probabilities_CDF_arrays_metrics_exact':True})
    print(fold,json.dumps(metrics['overall']),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser();p.add_argument('mode',choices=['selfcheck','prepare','run']);p.add_argument('--fold',choices=FOLDS,default='april');p.add_argument('--replay',action='store_true');a=p.parse_args()
    if a.mode=='selfcheck':
        print(json.dumps(selfcheck(),indent=2))
    elif a.mode=='prepare':
        prepare()
    else:
        run(a.fold,a.replay)
