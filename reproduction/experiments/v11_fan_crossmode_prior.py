"""One fixed same-household/runtime-bin cross-mode histogram prior.

All native models, CDF integration, support confidence and other targets remain
S11. Source requires root prefit review before the first real histogram fit.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments import v10_fan_conditional_atoms as common
conf=common.conf;parent=common.parent;math=common.old
sha,ah,save,array=common.sha,common.ah,common.save,common.array
OUT=ROOT/'experiments/results/optimization_v11/fan_crossmode_prior'
FOLDS=['april','september']

def read(p):return json.loads(Path(p).read_text())

def fit_tables(households,contexts,cooling,heating,fan):
    """Only outer-fit arrays allowed. Original labels/244-category space kept.

    Original64HHmode+64globalModeBin prior becomes64HHmode+32globalModeBin
    +32cross; cross is other mode's sameHH/bin empirical counts shrunk toward
    this query mode's global-bin with128. Both/idle and unknownHH exact old.
    """
    original=math.fit_tables(households,contexts,cooling,heating,fan)
    vocab=original['households'];size=len(vocab)+1
    mode,bins,cat=math.label_categories(cooling,heating,fan)
    hi=np.searchsorted(vocab,np.asarray(households,np.int64))+1
    active=mode>0;pooled=np.bincount(cat[active],minlength=244).astype(float)
    if pooled.sum():pooled/=pooled.sum()
    else:pooled[123]=1.
    counts={}
    for m in [1,2]:
        take=mode==m;index=hi[take]*5+bins[take]
        counts[m]=np.bincount(index*244+cat[take],minlength=size*5*244).reshape(size,5,244).astype(float)
    updated=original['pmf'].reshape(size,25,244).copy();supports=[]
    for m in [1,2]:
        own=counts[m];other=counts[3-m];mode_counts=own.sum(axis=(0,1))
        gm=(mode_counts+128*pooled)/(mode_counts.sum()+128)
        global_counts=own.sum(axis=0)
        gb=(global_counts+128*gm)/(global_counts.sum(axis=1)[:,None]+128)
        household_counts=own.sum(axis=1)
        gh=(household_counts+128*gm)/(household_counts.sum(axis=1)[:,None]+128)
        other_n=other.sum(axis=2);cross=(other+128*gb[None,:,:])/(other_n[:,:,None]+128)
        # Preserve the original expression exactly when no other-mode support;
        # rearranging equal terms can otherwise create floating-point changes.
        original_local=updated[:,(m-1)*5:m*5].copy()
        local=(own+64*gh[:,None,:]+32*gb[None,:,:]+32*cross)/(own.sum(axis=2)[:,:,None]+128)
        empty=other_n==0;local[empty]=original_local[empty];local[0]=gb
        updated[:,(m-1)*5:m*5]=local;supports.append(other_n)
    result={'households':vocab,'pmf':updated.reshape(size*25,244)}
    np.testing.assert_allclose(result['pmf'].sum(1),1,atol=2e-15,rtol=0)
    assert np.isfinite(result['pmf']).all() and (result['pmf']>=0).all()
    np.testing.assert_array_equal(updated[0],original['pmf'].reshape(size,25,244)[0])
    np.testing.assert_array_equal(updated[:,10:],original['pmf'].reshape(size,25,244)[:,10:])
    return result,np.stack(supports)

def selfcheck():
    hh=np.array([1]*6+[2]*4);ctx=np.arange(10)%10
    c=np.array([1.,1.,0.,0.,0.,0.,1.,1.,0.,0.]);h=np.array([0.,0.,1.,1.,0.,0.,0.,0.,0.,0.])
    f=np.array([1.75,1.75,1.,1.,0.,5.,30.,30.,0.,5.])
    original=math.fit_tables(hh,ctx,c,h,f);got,support=fit_tables(hh,ctx,c,h,f)
    a=original['pmf'].reshape(3,25,244);b=got['pmf'].reshape(3,25,244)
    np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[:,10:],b[:,10:])
    # HH2 has no heating observations: its cooling rows' other-mode prior is0.
    np.testing.assert_array_equal(a[2,:5],b[2,:5]);assert not np.array_equal(a[1,:10],b[1,:10])
    only_c=math.fit_tables(hh,ctx,np.ones(10),np.zeros(10),f)
    new,s=fit_tables(hh,ctx,np.ones(10),np.zeros(10),f)
    np.testing.assert_array_equal(only_c['pmf'].reshape(3,25,244)[:,:5],new['pmf'].reshape(3,25,244)[:,:5])
    # Permutation preserves histogram counts and all table probabilities exactly.
    order=np.array([9,3,7,0,2,1,6,8,4,5]);again,_=fit_tables(hh[order],ctx[order],c[order],h[order],f[order])
    np.testing.assert_array_equal(got['pmf'],again['pmf'])
    shh=np.ones(8,np.int64);sctx=np.zeros(8,np.int64);sc=np.r_[np.ones(4),np.zeros(4)];sh=np.r_[np.zeros(4),np.ones(4)];sf=np.tile([0.,5.,1.75,30.],2)
    so=math.fit_tables(shh,sctx,sc,sh,sf);sn,_=fit_tables(shh,sctx,sc,sh,sf)
    # Equal mode/bin empirical distributions equal their global-mode/bin prior,
    # so the new hierarchy can differ only by operation-order roundoff.
    np.testing.assert_allclose(so['pmf'],sn['pmf'],atol=2e-15,rtol=0)
    inherited=conf.selfcheck();assert inherited['passed']
    return {'passed':True,'synthetic_only':True,'unknown_both_idle_exact_original':True,
        'no_othermode_context_support_exact_original':True,'nonzero_crossmode_support_can_change_local':True,
        'table_permutation_invariance_exact':True,'equal_mode_distributions_only_roundoff':True,'all_rows_normalized_finite_nonnegative':True,
        'inherited_held_label_scope_and_scalar_vector_CDF_selfchecks':True}

def verify(plan):
    assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__}
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p

def control(raw,fold,rebuild=False):return common.control(raw,fold,rebuild)

def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/tables.npz'))
    review=read(OUT/'prefit_review.json');assert review['approved'] and review['candidate_source_sha256']==sha(__file__)
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');preflight={}
    files=[Path(__file__),Path(common.__file__),Path(conf.__file__),Path(parent.__file__),Path(math.__file__),
        ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/cache/train.pkl',ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',
        OUT/'prefit_review.json',ROOT/'experiments/v10_fan_crossmode_feasibility.py',
        ROOT/'experiments/results/optimization_v10/fan_crossmode_feasibility/description.json',
        ROOT/'experiments/results/optimization_v10/fan_crossmode_feasibility/README.md',
        ROOT/'experiments/results/optimization_v10/mirrored_occurrence_feasibility/description.json',
        parent.OUT/'plan.json',conf.OUT/'plan.json',conf.PAR/'plan.json']
    for fold in FOLDS:
        c=control(raw,fold);mode,bins,cat=math.label_categories(*[c['fit'][t].to_numpy(float) for t in parent.TARGETS])
        preflight[fold]={'joint_fit_rows':len(c['fit']),'fit_ids_sha256':ah(c['fit'].id.to_numpy()),
            'fit_C_H_F_sha256':ah(c['fit'][parent.TARGETS].to_numpy()),'query_rows':len(c['ids']),
            'mode_counts':np.bincount(mode,minlength=4).tolist()}
        files+=conf.paths(fold)
        files += [conf.OUT/fold/name for name in ['ids.npy','candidate.npy','raw_candidate.npy','query_support.npy','query_weight.npy','segments.json','replay.json','input_manifest.json']]
        files += [conf.OUT/f'independent_{fold}_audit.json']
        assert read(conf.OUT/fold/'replay.json')['passed'] and read(conf.OUT/f'independent_{fold}_audit.json')['passed']
    check=selfcheck()
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'new_native_model_training_calls':0,
        'candidate':'SameHH same-runtime-bin cross cooling/heating parent PMF prior; only mode1/2 tables change.',
        'fixed_formula':'cross_m,h,b=(counts_othermode,h,b+128*global_m,b)/(n_othermode,h,b+128); local=(counts_m,h,b+64*HH_m+32*global_m,b+32*cross_m,h,b)/(n_m,h,b+128). Total prior128 unchanged; othermode=3-m for m1/2.',
        'support_and_fallback':'No othermodeHH/bin counts gives exact original localPMF. UnknownHH/globalrows, bothmode and idle bitwise original. Original nHHjointcount w=.5n/(n+672) unchanged, n0 exactoldS10.',
        'fit_scope':'Originalouterfit strictlyprefix Jan-Mar/Jan-Aug, jointfiniteC/H/F only. TrueC/H choose fitmode/bin/category; query onlyoriginalC/Hpredictedmarginals andexogenousHH/Schedule/parity. No querytargets.',
        'unchanged':'Original244categories and quantization, pooledactive/globalmode/globalmodebin/HHmode definitions; all originalnative p/q inclS10fourstate, counterrankintegration,64bisection+atoms,quartergrid,T/C/Htargets.',
        'adaptive_history':'Proposed afterS11 and multiplefailedfan architectures. ExistingApr-Sepfit-onlycrossmodeF30 associations motivateda fixedsmallprior; no newcandidateoutcomes selectedstrength/bins/categories.',
        'negative_evidence':['Only30/46/18HH have >=32labelsperC/Hmode in first3runtimebins; last2bins2/4HH only.','F30crossmode correlations .911/.234/.764 do not establish full244PMF transfer; residualmedian .513/.620 in bins1/2 and shared.75dominance may confound.','Coolinghas essentiallynoF0 but heatinghasno-blowerequipment, fullPMFtransfer couldoversuppressheatingF0; noheat-only exception is added.','SharedHH does not guarantee samefanmechanism acrossC/H; policycontext and sampling canconfound.','MirroredH/Coccurrence fit-onlycrossperiodassociationswereweak, not evidenceofphysical symmetry.'],
        'gates':{'each_fan_delta_vs_confidence_le':0.,'mean_equal_month_weighted_delta_le':-.001,'fan_weight':.2},
        'order':FOLDS,'failure_policy':'AprilworseningstopsSeptember; devfailurestopsconfirmation/fullCSV. No priorstrength/mode/category/weightrescue.',
        'confirmation_if_pass':{'separate_source_plan_required':True,'winter_delta_le':0.,'forward_months':[3,5,7,8],'forward_improved_ge':3,'forward_mean_delta_lt':0.,'each_forward_delta_le':.01,'Q1overall_delta_lt':0.,'each_Q1_month_delta_le':.01,'Februaryexact':True},
        'preflight':preflight,'selfcheck':check,'versions':{'numpy':np.__version__,'pandas':pd.__version__},
        'limitations':['Repeatedvalidationmonthsareadaptiveevidence,notpristineholdouts.','FixedfullPMFcrossmodeassumptionmayfailespeciallywarm-onlyHHwinter.','Originalenergymarginalerrors/couplingandupper-tailassumptionsremain.'],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=read(OUT/'plan.json')['declared_utc']
    save(OUT/'plan.json',plan);save(OUT/'selfcheck.json',check);print('PREPARED_NO_FIT',sha(OUT/'plan.json'),'SOURCE',sha(__file__),flush=True)

def run(fold,replay=False):
    assert 'lightgbm' not in sys.modules and 'torch' not in sys.modules
    plan=read(OUT/'plan.json');verify(plan)
    if fold=='september':assert read(OUT/'april/metrics.json')['overall']['fan_delta_vs_confidence']<=0
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');c=control(raw,fold,rebuild=True);d=OUT/fold;d.mkdir(parents=True,exist_ok=True)
    contract={'plan_sha256':sha(OUT/'plan.json'),'fit_ids_sha256':ah(c['fit'].id.to_numpy()),'fit_C_H_F_sha256':ah(c['fit'][parent.TARGETS].to_numpy()),'fit_context_sha256':ah(parent.contexts(c['fit'][parent.COVARIATES])),
        'fit_household_sha256':ah(c['fit'].household_id.to_numpy()),'fit_rows':len(c['fit'])}
    if not replay:
        assert not (d/'tables.npz').exists(),'Noimplicitoverwrite/resume'
        tables,support=fit_tables(c['fit'].household_id.to_numpy(),parent.contexts(c['fit'][parent.COVARIATES]),*[c['fit'][t].to_numpy(float) for t in parent.TARGETS])
        np.savez(d/'tables.npz',**tables);array(d/'othermode_context_support.npy',support)
        save(d/'tables_manifest.json',{'contract':contract,'tables_sha256':sha(d/'tables.npz'),'arrays_sha256':{k:ah(v) for k,v in tables.items()}})
    else:assert (d/'metrics.json').exists()
    meta=read(d/'tables_manifest.json');assert meta['contract']==contract and meta['tables_sha256']==sha(d/'tables.npz')
    with np.load(d/'tables.npz') as z:loaded={k:z[k] for k in z.files}
    for k,v in loaded.items():assert ah(v)==meta['arrays_sha256'][k]
    prediction,detail=conf.predict(c['context'],c['energy'],c['fan'],loaded,c['weight']);candidate=np.rint(prediction*4)/4
    np.testing.assert_array_equal(prediction[c['support']==0],c['raw_baseline'][c['support']==0])
    assert np.isfinite(candidate).all() and ((candidate>=0)&(candidate<=30)).all()
    for name,a in [('ids',c['ids']),('query_support',c['support']),('query_weight',c['weight']),('raw_candidate',prediction),('candidate',candidate),('baseline',c['baseline'])]:
        if replay:assert (d/f'{name}.npy').exists()
        array(d/f'{name}.npy',a)
    save(d/'segments.json',detail)
    # First held target access after all predictions.
    truth=raw.loc[c['query_mask'],'fan_energy'].to_numpy(float);temp=raw.loc[c['query_mask'],'Outdoor_Temperature'].to_numpy(float);ok=np.isfinite(truth);metrics={}
    for name,take in {'overall':ok,'cold_lt50':ok&(temp<50),'extreme_le30':ok&(temp<=30),'unseen':ok&(c['support']==0),'truth0':truth==0,'truth5':truth==5,'truth30':truth==30}.items():
        if not take.any():continue
        a,b=[float(abs(truth[take]-p[take]).mean()) for p in [c['baseline'],candidate]]
        metrics[name]={'rows':int(take.sum()),'confidence_mae':a,'candidate_mae':b,'fan_delta_vs_confidence':b-a,'weighted_delta':.2*(b-a)}
    save(d/'metrics.json',metrics);verify(plan)
    completed=[f for f in FOLDS if (OUT/f/'metrics.json').exists()];deltas={f:read(OUT/f/'metrics.json')['overall']['fan_delta_vs_confidence'] for f in completed}
    if max(deltas.values())>0 or len(completed)==2:
        mean=.2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json',{'passed':len(completed)==2 and max(deltas.values())<=0 and mean<=-.001,'completed_folds':completed,'fan_deltas_vs_confidence':deltas,'mean_weighted_delta':mean,'production_eligible':False})
    if replay:save(d/'replay.json',{'passed':True,'native_training_calls':0,'histogram_fits':0,'saved_tables_CDF_arrays_metrics_exact':True})
    print(fold,json.dumps(metrics['overall']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['selfcheck','prepare','run']);p.add_argument('--fold',choices=FOLDS,default='april');p.add_argument('--replay',action='store_true');a=p.parse_args()
    if a.mode=='selfcheck':print(json.dumps(selfcheck(),indent=2))
    elif a.mode=='prepare':prepare()
    else:run(a.fold,a.replay)
