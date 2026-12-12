"""Cheap forward confirmation for the fixed expected-loss fan selector.

Three necessary forward gains are checked before costly warm-only winter
inner experts. No winter/test/full-fit path in this source.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v10_fan_oof_loss_gate as m
import numpy as np
import pandas as pd

OUT=m.OUT/'confirmation'
ORDER=['march','may','july','august']
TRAIN={'march':[],'may':['march'],'july':['march','may'],'august':['march','may','july']}
sha,ah,read,save,array=m.sha,m.ah,m.read,m.save,m.array


def prepare():
    assert not (OUT/'plan.json').exists() and not list(OUT.glob('*/metrics.json'))
    assert read(m.OUT/'selection.json')['passed']
    assert read(OUT/'prefit_source_review.json')['passed']
    files=[Path(__file__),Path(m.__file__),m.OUT/'plan.json',m.OUT/'selection.json',OUT/'prefit_source_review.json']
    for f in m.TRAIN_MONTHS:
        assert read(m.OUT/f/'replay.json')['passed'] and read(m.OUT/f'independent_{f}_audit.json')['passed']
        files += [m.OUT/f/n for n in ['replay.json','metrics.json','gate.txt','gate.json']]
        files += [m.OUT/f'independent_{f}_audit.json']
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'parent_plan_sha256':sha(m.OUT/'plan.json'),'candidate_count':1,'unchanged_gate':{'parameters':m.PARAMS,'features':m.FEATURES,'round_cap':m.CAP,'margin':m.MARGIN,'weights':'Equalmonth N/(M*Nmonth)','experts':'Same roundedS11 or fixed.25NN_CDF+.75S11_CDF'},'order':ORDER,'fit_folds':TRAIN,'March_fallback':'No earlier declared OOF month exists: exact S11, no gate fitted and cost_placeholder=0 (not a learned cost).','forward_gates':{'improved_ge':3,'mean_weighted_delta_lt':0.,'each_delta_le':.01,'target_weight':.2},'early_stop':'After each completed fold stop if delta>.01 or improved_so_far+unrun_folds<3. March is0, so all May/July/August must strictly improve; no criterion is loosened.','later_required':{'winter_fan_delta_le':0.,'Q1_fan_delta_lt':0.,'each_Q1_month_delta_le':.01,'February_exact':True},'winter_design_fixed_before_forward_scores':{'gate_OOF_months':{'may':[4],'july':[4,5,6],'august':[4,5,6,7]},'query_experts':'Reuse exact existing Apr-Sep winter S11 and joint experts; never useJanMarlabels to fit inner experts/gate.','inner_base_rounds':{'classifier':307,'0.1':434,'0.3':471,'0.5':1000},'inner_cooling_rounds':{'classifier':998,'0.1':776,'0.3':999,'0.5':999},'inner_heating_rounds':{'classifier':580,'0.1':91,'0.3':299,'0.5':538},'inner_fan_classifier_rounds':432,'inner_fan_interior_rounds':{'0.1':448,'0.3':1063,'0.5':4140,'0.7':2000,'0.9':1599},'all_other_expert_recipe':'Exact same winter parameters/features and support/histogram priors; 141feature28epoch HHpriorNN, separateTorch process. No weight/architecture/rounds calibration based on forward outcome.','inner_native_heads_per_fold':18,'native_boost_iterations_per_fold':17174,'native_trees_cap_per_fold':18470,'phase2':'Separate warm-components implementation/provenance freeze after forward pass and before warm inner fitting. Not implemented by this runner.'},'limitations':'Repeated adaptive months; old development energy contracts retain lineage/audit limitations. This is not a new untouched holdout. Forward pass alone never authorizes production.','source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))},'production_eligible':False}
    save(OUT/'plan.json',plan);print('CONFIRMATION_FROZEN',sha(OUT/'plan.json'),sha(__file__),flush=True)


def verify():
    plan=read(OUT/'plan.json');parent=read(m.OUT/'plan.json')
    assert sha(m.OUT/'plan.json')==plan['parent_plan_sha256']
    assert parent['versions']=={k:m.importlib.metadata.version(k) for k in ['numpy','pandas','lightgbm']}
    for mapping in [parent['source_sha256'],plan['source_sha256']]:
        for p,h in mapping.items():assert sha(ROOT/p)==h,p
    assert plan['unchanged_gate']=={'parameters':m.PARAMS,'features':m.FEATURES,'round_cap':m.CAP,'margin':m.MARGIN,'weights':'Equalmonth N/(M*Nmonth)','experts':'Same roundedS11 or fixed.25NN_CDF+.75S11_CDF'}
    assert plan['order']==ORDER and plan['fit_folds']==TRAIN
    return plan


def selection(fold):
    completed=ORDER[:ORDER.index(fold)+1]
    delta={f:read(OUT/f/'metrics.json')['fan_delta'] for f in completed}
    mean=.2*float(np.mean(list(delta.values())))
    improved=sum(v<0 for v in delta.values());possible=improved+len(ORDER)-len(completed)
    failed=max(delta.values())>.01 or possible<3
    done=len(completed)==len(ORDER)
    if failed or done:
        passed=not failed and done and improved>=3 and mean<0
        save(OUT/'forward_selection.json',{'passed':passed,'completed':completed,'deltas':delta,'mean_weighted_delta':mean,'improved':improved,'maximum_possible_improved':possible,'early_stopped':not done,'winter_not_run':True,'production_eligible':False})
        if not passed:save(OUT/'acceptance.json',{'production_eligible':False,'reason':'Necessary forward gates failed; no warm inner fits, winter, Q1 or CSV.'})


def run(fold,replay=False):
    import lightgbm as lgb
    verify()
    for f in ORDER[:ORDER.index(fold)]:
        assert read(OUT/f/'metrics.json')['fan_delta']<=.01
        assert read(OUT/f/'replay.json')['passed'] and read(OUT/f'independent_{f}_audit.json')['passed']
    if not replay:assert not (OUT/'acceptance.json').exists()
    if replay:
        def forbidden(*a,**k):raise AssertionError('All gate fits forbidden in replay')
        lgb.train=forbidden
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');sub,xv,old,joint=m.load_month(raw,fold);vi=sub.id.to_numpy('int64')
    d=OUT/fold;d.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if not TRAIN[fold]:
        estimated=np.zeros(len(vi));candidate=old.copy();use=np.zeros(len(vi),bool)
        contract={'confirmation_plan_sha256':sha(OUT/'plan.json'),'reason':'No declared earlier OOF month; exactS11 fallback, no learned cost','gate_fit_calls':0,'query_ids_sha256':ah(vi),'query_design_sha256':ah(xv.to_numpy())}
        save(d/'fallback.json',contract)
    else:
        blocks=[];labels=[];ids=[];months=[];scopes=[]
        for earlier in TRAIN[fold]:
            frame,xx,a,b=m.load_month(raw,earlier);truth=frame.fan_energy.to_numpy(float);finite=np.isfinite(truth)
            assert m.MONTHS[earlier]<m.MONTHS[fold]
            cost=abs(truth[finite]-b[finite])-abs(truth[finite]-a[finite]);assert (abs(cost)<=abs(b[finite]-a[finite])+1e-12).all()
            blocks.append(xx.loc[finite]);labels.append(cost);ids.append(frame.id.to_numpy('int64')[finite]);months.append(np.full(finite.sum(),m.MONTHS[earlier],np.int32))
            scopes.append({'month':earlier,'rows':int(finite.sum()),'expert_max_fit_month':m.MONTHS[earlier]-1})
        xf=pd.concat(blocks,ignore_index=True);yy=np.concatenate(labels);fi=np.concatenate(ids);mi=np.concatenate(months);ww=m.weights(mi)
        assert not np.isin(fi,vi).any() and len(np.unique(fi))==len(fi)
        contract={'confirmation_plan_sha256':sha(OUT/'plan.json'),'parent_plan_sha256':sha(m.OUT/'plan.json'),'fit_scopes':scopes,'fit_ids_sha256':ah(fi),'fit_loss_difference_sha256':ah(yy),'fit_month_sha256':ah(mi),'fit_weights_sha256':ah(ww),'fit_design_sha256':ah(xf.to_numpy()),'query_ids_sha256':ah(vi),'query_design_sha256':ah(xv.to_numpy()),'parameters':m.PARAMS,'features':m.FEATURES,'requested_round_cap':m.CAP,'rows':len(yy)}
        model_path=d/'gate.txt';meta_path=d/'gate.json'
        if not replay:
            assert not model_path.exists() and not meta_path.exists()
            ds=lgb.Dataset(xf,label=yy,weight=ww);model=lgb.train(m.PARAMS,ds,num_boost_round=m.CAP)
            assert 1<=model.num_trees()<=m.CAP
            first=model.predict(xv,num_threads=3);model.save_model(str(model_path))
            save(meta_path,{'contract':contract,'actual_trees':model.num_trees(),'model_sha256':sha(model_path),'prediction_sha256':ah(first)})
            del model,ds
        meta=read(meta_path);assert meta['contract']==contract and sha(model_path)==meta['model_sha256']
        model=lgb.Booster(model_file=str(model_path));assert model.feature_name()==m.FEATURES and 1<=model.num_trees()==meta['actual_trees']<=m.CAP
        estimated=model.predict(xv,num_threads=3);assert ah(estimated)==meta['prediction_sha256']
        if not replay:np.testing.assert_array_equal(first,estimated)
        candidate,use=m.decision(estimated,old,joint)
    for name,value in [('ids',vi),('estimated_loss_difference',estimated),('use_joint',use),('baseline',old),('joint',joint),('candidate',candidate)]:array(d/f'{name}.npy',value,replay)
    y=sub.fan_energy.to_numpy(float);finite=np.isfinite(y)
    a,b=[float(abs(y[finite]-v[finite]).mean()) for v in [old,candidate]]
    report={'observed_rows':int(finite.sum()),'S11_fan_mae':a,'candidate_fan_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a),'all_query_rows_select_joint':int(use.sum()),'all_query_rows_changed':int((candidate!=old).sum())}
    save(d/'metrics.json',report)
    if replay:save(d/'replay.json',{'passed':True,'gate_fit_forbidden':True,'all_arrays_contracts_metrics_exact':True,'no_OOF_fallback':not TRAIN[fold]})
    else:save(d/'timing.json',{'seconds':time.monotonic()-start})
    selection(fold);print(fold,json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','replay']);p.add_argument('--fold',choices=ORDER,default='march');a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:run(a.fold,a.mode=='replay')
