"""One fixed, shallow expected-loss selector trained on earlier OOF experts.

Selects the saved S11 median or a fixed 25% HH-prior neural CDF mixture.
No expert fitting, mixture-weight search, confirmation or submission here.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/results/optimization_v10'
OUT = BASE / 'fan_oof_loss_gate'
JOINT = BASE / 'neural_conditional_joint'
CONF = BASE / 'conditional_confidence'
MONTHS = {'march': 3, 'april': 4, 'may': 5, 'july': 7, 'august': 8, 'september': 9}
TRAIN_MONTHS = {'april': ['march'], 'september': ['march', 'may', 'july', 'august']}
COV = ['Outdoor_Temperature', 'Outdoor_Humidity', 'Indoor_CoolSetpoint', 'Indoor_HeatSetpoint']
FEATURES = ['outdoor_temperature', 'outdoor_humidity', 'outdoor_minus_cool', 'heat_minus_outdoor', 'cooling_probability', 'heating_probability', 'S11_prediction', 'joint_prediction', 'joint_minus_S11', 'absolute_disagreement', 'neural_p0', 'neural_p5', 'neural_p30', 'log1p_joint_fit_support']
PARAMS = {'objective': 'regression_l2', 'learning_rate': .03, 'num_leaves': 7, 'max_depth': 3, 'min_data_in_leaf': 512, 'lambda_l2': 20., 'feature_fraction': 1., 'bagging_fraction': 1., 'bagging_freq': 0, 'max_bin': 127, 'verbosity': -1, 'num_threads': 3, 'seed': 20261015, 'deterministic': True, 'force_col_wise': True}
CAP = 120
MARGIN = .025


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def ah(value): return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists(): assert path.read_text() == text, path
    else: path.write_text(text)


def array(path, value, replay=False):
    if replay: np.testing.assert_array_equal(np.load(path), value)
    else: assert not path.exists(); np.save(path, value)


def paths(fold):
    dev = fold in TRAIN_MONTHS
    d = JOINT / fold if dev else JOINT / 'confirmation' / fold
    neural = BASE / 'neural_fan_hh_bias' / fold if dev else JOINT / 'confirmation/neural' / fold
    energy = BASE / 'fan_conditional' / fold if dev or fold == 'march' else CONF / 'confirmation' / fold
    audit = JOINT / 'independent_development_audit.json' if dev else JOINT / 'confirmation' / f'independent_{fold}_audit.json'
    return {'ids': d/'ids.npy', 'S11': d/'confidence.npy', 'joint': d/'candidate.npy', 'support': d/'query_support.npy', 'joint_replay': d/'replay.json', 'joint_audit': audit, 'neural_ids': neural/'ids.npy', 'neural_pmf': neural/'probability.npy', 'neural_manifest': neural/'manifest.json', 'cooling_p': energy/'cooling_p.npy', 'heating_p': energy/'heating_p.npy'}


def features(covariates, old, joint, pn, pc, ph, support):
    assert list(covariates) == COV, 'No identifiers, calendar or target labels in gate feature interface'
    n = len(covariates)
    old, joint, pc, ph, support = [np.asarray(v, float) for v in [old, joint, pc, ph, support]]
    assert all(v.shape == (n,) and np.isfinite(v).all() for v in [old, joint, pc, ph, support])
    assert ((pc >= 0) & (pc <= 1) & (ph >= 0) & (ph <= 1) & (support >= 0)).all()
    assert ((old >= 0) & (old <= 30) & (joint >= 0) & (joint <= 30)).all()
    assert (old*4 == np.rint(old*4)).all() and (joint*4 == np.rint(joint*4)).all()
    pn = np.asarray(pn, float).copy()
    assert pn.shape == (n, 121) and np.isfinite(pn).all() and (pn >= 0).all() and (pn.sum(axis=1) > 0).all()
    pn /= pn.sum(axis=1, keepdims=True)
    t, rh, cool, heat = [covariates[c].to_numpy(float) for c in COV]
    x = np.column_stack([t, rh, t-cool, heat-t, pc, ph, old, joint, joint-old, abs(joint-old), pn[:,0], pn[:,20], pn[:,120], np.log1p(support)])
    assert x.shape == (n, len(FEATURES)) and not np.isinf(x).any()
    return pd.DataFrame(x, columns=FEATURES)


def decision(predicted_cost_difference, old, joint):
    cost = np.asarray(predicted_cost_difference, float)
    assert np.isfinite(cost).all() and cost.shape == old.shape == joint.shape
    use = cost < -MARGIN
    return np.where(use, joint, old), use


def weights(month_index):
    month_index = np.asarray(month_index)
    months, count = np.unique(month_index, return_counts=True)
    assert len(months) and (count > 0).all()
    w = np.empty(len(month_index), float)
    for m, n in zip(months, count): w[month_index == m] = len(w)/(len(months)*int(n))
    np.testing.assert_allclose(w.sum(), len(w), rtol=1e-14)
    return w


def selfcheck():
    cov = pd.DataFrame([[70,60,75,65],[np.nan,70,77,66],[85,np.nan,80,60]],columns=COV)
    old = np.array([0.,5.,30.]); joint=np.array([.25,4.75,29.5])
    pn=np.full((3,121),1/121); pc=np.array([0.,.5,1.]); ph=1-pc; support=np.array([0,32,1024])
    x=features(cov,old,joint,pn,pc,ph,support)
    order=np.array([2,0,1]); xx=features(cov.iloc[order],old[order],joint[order],pn[order],pc[order],ph[order],support[order])
    np.testing.assert_array_equal(xx.to_numpy(),x.iloc[order].to_numpy())
    v, use=decision(np.array([-.0250001,-.025,0]),old,joint)
    np.testing.assert_array_equal(v,[.25,5.,30.]); np.testing.assert_array_equal(use,[True,False,False])
    for yy in [np.array([0,5,30]),np.array([30,0,5])]:
        delta=abs(yy-joint)-abs(yy-old); assert (abs(delta)<=abs(joint-old)).all()
    w=weights(np.array([3,3,5,5,5])); np.testing.assert_allclose([w[:2].sum(),w[2:].sum()],[2.5,2.5])
    bad=cov.copy(); bad['fan_energy']=[0,5,30]
    try: features(bad,old,joint,pn,pc,ph,support)
    except AssertionError: pass
    else: raise AssertionError('Target feature must be rejected')
    return {'passed':True,'query_target_column_rejected':True,'row_order_exact':True,'missing_covariates_preserved':True,'strict_margin_and_tie_S11':True,'quarter_experts_selected_without_new_rounding':True,'triangle_loss_bound':True,'equal_month_weight_total_equals_rows':True}


def load_month(raw, fold):
    # The full raw frame never enters the feature function.
    sub=raw.loc[raw.timestamp.dt.month.eq(MONTHS[fold])].copy(); p=paths(fold)
    ids=sub.id.to_numpy('int64')
    for k in ['ids','neural_ids']: np.testing.assert_array_equal(ids,np.load(p[k]))
    old,joint,support,pn,pc,ph=[np.load(p[k]) for k in ['S11','joint','support','neural_pmf','cooling_p','heating_p']]
    return sub, features(sub[COV],old,joint,pn,pc,ph,support), old, joint


def prepare():
    assert not (OUT/'plan.json').exists()
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    provenance_review=BASE/'expected_loss_gate_feasibility/source_provenance_review.json'
    assert read(provenance_review)['passed']
    for p,h in read(provenance_review)['artifact_sha256'].items(): assert sha(ROOT/p)==h,p
    files=[Path(__file__),ROOT/'experiments/cache/train.pkl',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',JOINT/'plan.json',JOINT/'confirmation/plan.json',JOINT/'current_best_decision.json',provenance_review,provenance_review.parent/'inventory.json',OUT/'prefit_source_review.json']
    assert read(OUT/'prefit_source_review.json')['passed']
    provenance={}
    for fold in MONTHS:
        p=paths(fold); assert read(p['joint_replay'])['passed'] and read(p['joint_audit'])['passed']
        files += list(p.values())
        sub,x,old,new=load_month(raw,fold)
        provenance[fold]={'rows':len(sub),'query_ids_sha256':ah(sub.id.to_numpy('int64')),'design_sha256':ah(x.to_numpy()),'expert_training_scope':f'January through month {MONTHS[fold]-1}; no current month labels in model/histogram/prior/scaler fitting','paths':{k:str(v.relative_to(ROOT)) for k,v in p.items()}}
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'hypothesis':'Predict expected absolute-loss difference between two fixed OOF experts; select joint only with expected benefit >.025, otherwise S11. L2 on loss differences targets conditional mean, not median.','adaptive_history':'Both experts and their repeated-month errors are known; this is a new learned conditional selector, not rescue or acceptance of the rejected fixed joint blend. All old statuses remain. Not an untouched holdout.','fit_folds':TRAIN_MONTHS,'query_months':{f:MONTHS[f] for f in TRAIN_MONTHS},'features':FEATURES,'excluded_features':['household_id','timestamp','month','year_sin','year_cos','query targets'],'parameters':PARAMS,'round_cap':CAP,'margin':MARGIN,'target':'abs(y - rounded_joint) - abs(y - rounded_S11), finite-fan OOF rows only','sample_weight':'Ntotal/(number_of_months*N_finite_rows_in_month); equal total per month and sum=Ntotal','expert_contract':'Every training feature/probability/support from that OOF month prefix-fitted experts, never outer-fit predictions on training rows. Probability normalization float64 as original joint decoder.','components':provenance,'no_expert_fit':True,'development_gates':{'each_fan_delta_le':0.,'equal_month_weighted_delta_le':-.001,'target_weight':.2},'confirmation_required':{'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_weighted_lt':0.,'each_forward_delta_le':.01,'Q1_overall_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_exact':True},'confirmation_constraints':'Separate implementation/freeze after development. March has no earlier declared OOF month, so exactS11 fallback: May/July/August must all improve to satisfy3/4. Winter outerfitAprSep requires NEW inner warm-only prefix expert stacks Apr->May,AprJun->July,AprJul->August; existingJan-prefix models forbidden. Same winter gate/experts reusedQ1.','failure_policy':'April worsening stopsSeptember. No margin/features/rounds/blend rescue after new results. Development success alone does not authorize production.','runtime':'CPU3; fixed requested120 cap, native1..cap permitted, no eval_set,earlystop,search. Persist model and initial prediction before scoring.','selfcheck':selfcheck(),'versions':{k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']},'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))},'production_eligible':False}
    save(OUT/'plan.json',plan); print('FROZEN',sha(OUT/'plan.json'),sha(__file__),flush=True)


def run(fold,replay=False):
    import lightgbm as lgb
    plan=read(OUT/'plan.json')
    assert plan['versions']=={k:importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}
    for p,h in plan['source_sha256'].items(): assert sha(ROOT/p)==h,p
    assert plan['parameters']==PARAMS and plan['features']==FEATURES and plan['margin']==MARGIN and plan['round_cap']==CAP
    if fold=='september':
        assert read(OUT/'april/metrics.json')['fan_delta']<=0 and read(OUT/'april/replay.json')['passed']
        assert read(OUT/'independent_april_audit.json')['passed']
    if replay:
        def forbidden(*a,**k): raise AssertionError('Gate fitting forbidden during replay')
        lgb.train=forbidden
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl'); blocks=[]; labels=[]; ids=[]; months=[]; scopes=[]
    for earlier in TRAIN_MONTHS[fold]:
        sub,x,old,joint=load_month(raw,earlier)
        assert MONTHS[earlier]<MONTHS[fold]
        y=sub.fan_energy.to_numpy(float); finite=np.isfinite(y)
        loss=abs(y[finite]-joint[finite])-abs(y[finite]-old[finite]); assert (abs(loss)<=abs(joint[finite]-old[finite])+1e-12).all()
        blocks.append(x.loc[finite]); labels.append(loss); ids.append(sub.id.to_numpy('int64')[finite]); months.append(np.full(finite.sum(),MONTHS[earlier],dtype=np.int32))
        scopes.append({'month':earlier,'rows':int(finite.sum()),'expert_max_fit_month':MONTHS[earlier]-1})
    xf=pd.concat(blocks,ignore_index=True); yy=np.concatenate(labels); fi=np.concatenate(ids); mi=np.concatenate(months); ww=weights(mi)
    sub,xv,old,joint=load_month(raw,fold); vi=sub.id.to_numpy('int64'); assert not np.isin(fi,vi).any()
    contract={'plan_sha256':sha(OUT/'plan.json'),'fit_scopes':scopes,'fit_ids_sha256':ah(fi),'fit_loss_difference_sha256':ah(yy),'fit_month_sha256':ah(mi),'fit_weights_sha256':ah(ww),'fit_design_sha256':ah(xf.to_numpy()),'query_ids_sha256':ah(vi),'query_design_sha256':ah(xv.to_numpy()),'parameters':PARAMS,'features':FEATURES,'requested_round_cap':CAP,'rows':len(yy)}
    d=OUT/fold; d.mkdir(parents=True,exist_ok=True); model_path=d/'gate.txt'; meta_path=d/'gate.json'; start=time.monotonic()
    if not replay:
        assert not model_path.exists() and not meta_path.exists()
        ds=lgb.Dataset(xf,label=yy,weight=ww)
        model=lgb.train(PARAMS,ds,num_boost_round=CAP); assert 1<=model.num_trees()<=CAP
        first=model.predict(xv,num_threads=3); model.save_model(str(model_path))
        save(meta_path,{'contract':contract,'actual_trees':model.num_trees(),'model_sha256':sha(model_path),'prediction_sha256':ah(first)})
        del model,ds
    meta=read(meta_path); assert meta['contract']==contract and meta['model_sha256']==sha(model_path)
    model=lgb.Booster(model_file=str(model_path)); assert model.feature_name()==FEATURES and 1<=model.num_trees()==meta['actual_trees']<=CAP
    estimated=model.predict(xv,num_threads=3); assert ah(estimated)==meta['prediction_sha256']
    if not replay: np.testing.assert_array_equal(first,estimated)
    candidate,use=decision(estimated,old,joint)
    for name,arr in [('ids',vi),('estimated_loss_difference',estimated),('use_joint',use),('baseline',old),('joint',joint),('candidate',candidate)]: array(d/f'{name}.npy',arr,replay)
    # Query labels first enter computation only here, after fixed prediction.
    y=sub.fan_energy.to_numpy(float); finite=np.isfinite(y)
    a,b=[float(abs(y[finite]-v[finite]).mean()) for v in [old,candidate]]
    report={'observed_rows':int(finite.sum()),'S11_fan_mae':a,'candidate_fan_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a),'all_query_rows_select_joint':int(use.sum()),'all_query_rows_changed':int((candidate!=old).sum())}
    save(d/'metrics.json',report)
    if replay: save(d/'replay.json',{'passed':True,'gate_fit_forbidden':True,'all_arrays_contracts_metrics_exact':True})
    else: save(d/'timing.json',{'seconds':time.monotonic()-start})
    if b>a:
        deltas={f:read(OUT/f/'metrics.json')['fan_delta'] for f in TRAIN_MONTHS if (OUT/f/'metrics.json').exists()}
        save(OUT/'selection.json',{'passed':False,'reason':f'{fold} worsened; no later folds or production.','deltas':deltas,'mean_weighted_delta':.2*float(np.mean(list(deltas.values()))),'production_eligible':False,'confirmation_not_run':True})
    elif fold=='september':
        deltas={f:read(OUT/f/'metrics.json')['fan_delta'] for f in TRAIN_MONTHS}; mean=.2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json',{'passed':max(deltas.values())<=0 and mean<=-.001,'deltas':deltas,'mean_weighted_delta':mean,'production_eligible':False,'confirmation_not_run':True})
    print(fold,json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['selfcheck','prepare','run','replay']); p.add_argument('--fold',choices=list(TRAIN_MONTHS),default='april'); args=p.parse_args()
    if args.mode=='selfcheck': print(json.dumps(selfcheck()))
    elif args.mode=='prepare': prepare()
    else: run(args.fold,args.mode=='replay')
