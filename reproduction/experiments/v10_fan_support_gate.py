"""Fit-covariate support gates for two already fitted neural fan distributions.

New adaptive hypothesis; standalone rejected candidates retain their status.
This runner does no model fitting or inference and stops after winter.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.v10_fan_cdf_math import GRID, quantile_cdf, mix_median
OUT=ROOT/'experiments/results/optimization_v10/fan_support_gate'
POOL=ROOT/'experiments/results/optimization_v9/distribution_pool'
NNS={'ce':ROOT/'experiments/results/optimization_v9/neural_fan_distribution',
     'ordinal':ROOT/'experiments/results/optimization_v10/ordinal_fan_distribution'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert json.loads(path.read_text())==obj,str(path)
    else:path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def array(path,a):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():np.testing.assert_array_equal(np.load(path),a)
    else:np.save(path,a)


def ahash(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def support_median(bp,bq,p,q,neural,weights):
    """Original piecewise inverse CDF, with one declared mixture weight per row."""
    n=len(p);weights=np.asarray(weights,dtype=float)
    for name,a,shape in [('bp',bp,(n,)),('bq',bq,(n,3)),('p',p,(n,4)),('q',q,(n,5)),('neural',neural,(n,121)),('weights',weights,(n,))]:
        assert a.shape==shape and np.isfinite(a).all(),name
    assert ((bp>=0)&(bp<=1)).all() and ((weights>=0)&(weights<=.25)).all()
    for a in [p,neural]:assert (a>=0).all() and np.max(abs(a.astype(float).sum(axis=1)-1))<=1e-5
    result=np.empty(n)
    for start in range(0,n,1500):
        sl=slice(start,start+1500)
        nbp,nbq,np4,nq,pn=bp[sl],bq[sl],p[sl],q[sl],neural[sl].astype(float)
        nw=weights[sl,None];pn/=pn.sum(axis=1,keepdims=True);cum=pn.cumsum(axis=1);size=len(pn)
        x=np.sort(np.column_stack([np.broadcast_to(GRID,(size,121)),nbq.clip(0,30),nq.clip(0,30)]),axis=1)
        rows=np.arange(size)[:,None]
        def evaluate(right):
            indicator=(lambda a:x>=a) if right else (lambda a:x>a)
            base=(1-nbp[:,None])*indicator(0)+nbp[:,None]*quantile_cdf(nbq,[.1,.3,.5],x,right)
            four=np4[:,0,None]*indicator(0)+np4[:,1,None]*indicator(5)+np4[:,3,None]*indicator(30)
            four+=np4[:,2,None]*quantile_cdf(nq,[.1,.3,.5,.7,.9],x,right)
            index=(np.floor(x*4) if right else np.ceil(x*4)-1).astype(int)
            discrete=np.where(index<0,0.,cum[rows,index.clip(0,120)])
            return (1-nw)*(.25*base+.75*four)+nw*discrete
        fr,fl=evaluate(True),evaluate(False)
        assert (fr[:,-1]>=.5).all()
        ix=np.argmax(fr>=.5,axis=1);previous=np.maximum(0,ix-1);r=np.arange(size)
        lo,hi=x[r,previous],x[r,ix];flo,fhi=fr[r,previous],fl[r,ix]
        fraction=np.divide(.5-flo,fhi-flo,out=np.zeros(size),where=fhi>flo).clip(0,1)
        result[sl]=np.where((ix>0)&(fhi>=.5)&(fhi>flo),lo+fraction*(hi-lo),hi)
    assert np.isfinite(result).all() and ((result>=0)&(result<=30)).all()
    return result


def support(fit,valid):
    observed=np.isfinite(fit.fan_energy.to_numpy(float))&np.isfinite(fit.Outdoor_Temperature.to_numpy(float))
    profiles={};weights=np.zeros(len(valid));temperature=valid.Outdoor_Temperature.to_numpy(float)
    for hh,group in fit.loc[observed].groupby('household_id',sort=True):
        if len(group)<672:continue
        knots=np.quantile(group.Outdoor_Temperature.to_numpy(float),[.01,.10,.90,.99],method='linear')
        profiles[str(int(hh))]={'rows':len(group),'quantiles':knots.tolist()}
        if knots[1]<=knots[0] or knots[3]<=knots[2]:continue
        mask=valid.household_id.eq(hh).to_numpy()&np.isfinite(temperature)
        t=temperature[mask]
        weights[mask]=.25*np.minimum(((t-knots[0])/(knots[1]-knots[0])).clip(0,1),((knots[3]-t)/(knots[3]-knots[2])).clip(0,1))
    contract={'fit_ids_sha256':ahash(fit.id.to_numpy()),'eligible_ids_sha256':ahash(fit.id.to_numpy()[observed]),
              'eligible_temperatures_sha256':ahash(fit.Outdoor_Temperature.to_numpy(float)[observed]),
              'evaluation_ids_sha256':ahash(valid.id.to_numpy()),'profiles':profiles}
    return weights,contract


def sources(name,fold):
    if fold in ['april','september']:
        four=ROOT/'experiments/results/optimization_v7/fan_four_mass/development'/fold;base=ROOT/'experiments/results/hurdle/base'
        paths={'ids':four/'ids.npy','probability':four/'probability.npy','quantiles':four/'quantiles.npy',
               'base_ids':base/f'{fold}_id.npy','base_probability':base/f'{fold}_fan_energy_probability.npy',
               'base_quantiles':base/f'{fold}_fan_energy_quantiles.npy','baseline':POOL/'development'/fold/'cdf75.npy'}
        folder=NNS[name]/fold
    else:
        old=json.loads((POOL/'confirmation/plan.json').read_text())['paths'][fold]
        paths={k:ROOT/v for k,v in old.items() if k in ['ids','base_ids','base_probability','base_quantiles','probability','quantiles']}
        paths['baseline']=POOL/'confirmation'/fold/'candidate.npy';folder=NNS[name]/'confirmation'/fold
    paths.update({'neural_ids':folder/'ids.npy','neural':folder/'probability.npy'})
    return paths,folder


def selfcheck():
    rng=np.random.default_rng(20261015);n=99;bp=rng.random(n);p=rng.dirichlet(np.ones(4),n)
    bq=np.sort(rng.random((n,3))*30,axis=1);q=np.sort(rng.random((n,5))*30,axis=1);nn=rng.dirichlet(np.ones(121),n)
    for w in [0,.25]:np.testing.assert_array_equal(support_median(bp,bq,p,q,nn,np.full(n,w)),mix_median(bp,bq,p,q,nn,w))
    weights=rng.random(n)*.25;got=support_median(bp,bq,p,q,nn,weights)
    individually=np.array([mix_median(bp[i:i+1],bq[i:i+1],p[i:i+1],q[i:i+1],nn[i:i+1],weights[i])[0] for i in range(n)])
    np.testing.assert_array_equal(got,individually)
    fit=pd.DataFrame({'id':np.arange(1000),'household_id':1,'fan_energy':0.,'Outdoor_Temperature':np.arange(1000,dtype=float)})
    valid=pd.DataFrame({'id':np.arange(7),'household_id':[1,1,1,1,1,1,2],'Outdoor_Temperature':[-1.,9.99,99.9,500.,999.,np.nan,500.]})
    w,profile=support(fit,valid);np.testing.assert_allclose(w,[0,0,.25,.25,0,0,0],atol=1e-15)
    changed=fit.copy();changed['fan_energy']=30.;np.testing.assert_array_equal(w,support(changed,valid)[0])
    changed['Outdoor_Temperature']=60.;np.testing.assert_array_equal(support(changed,valid)[0],np.zeros(7))
    return {'constant_weights_exact_old_math':True,'variable_weights_exact_rowwise_old_math':True,'fit_target_values_not_used':True,
            'missing_unknown_extreme_constant_temperature_zero':True,'candidate_count':2}


def prepare():
    checks=selfcheck();files=[Path(__file__),ROOT/'experiments/v10_fan_cdf_math.py',ROOT/'experiments/cache/train.pkl',POOL/'confirmation/plan.json']
    for name,folder in NNS.items():
        files += [folder/'plan.json',folder/'selection.json',folder/'independent_development_audit.json',folder/'confirmation/plan.json',folder/'confirmation/acceptance.json']
        for fold in ['april','september','winter']:
            paths,model=sources(name,fold);files+=list(paths.values())+[model/'manifest.json',model/'model.pt',model/'preprocessing.npz',model/'vocabulary.json',model/'training_history.json']
    plan={'hypothesis':'Use each fitted neural distribution only within the household outdoor-temperature support, reducing extrapolation exposure.',
          'candidate_count':2,'candidates':['ce','ordinal'],'parent':'S09, unchanged base/four-state CDF',
          'weights':'.25*min(clip((T-q01)/(q10-q01),0,1),clip((q99-T)/(q99-q90),0,1))',
          'profile':'Per-household linear empirical quantiles [.01,.10,.90,.99], fit finite fan AND finite Outdoor rows only; >=672 rows.',
          'fallback':'Weight0 for unknown/small-sample household, nonfinite evaluation T, or either ramp width<=0; no global profile.',
          'development':{'folds':['april','september'],'both_delta_le':0.,'mean_weighted_delta_le':-.001,
                         'selection':'Lowest equal-month weighted delta among eligible; tie lexicographic name. Only selected evaluated on winter.'},
          'confirmation':{'winter_first_delta_le':0.,'forward_months':[3,5,7,8],'min_improving':3,'mean_delta_lt':0.,'each_delta_le':.01,
                          'Q1':'Same warm-fit checkpoint and profile; quarter delta<0, each month<=.01; February exact. Separate runner required.'},
          'fit_scopes':'Development/forward strictly prior months; winter Apr-Sep fit, February query.',
          'no_model_fit_or_inference_in_this_runner':True,'production_eligible':False,
          'failure_policy':'Reject if selected winter fails, no alternative candidate winter rescue or threshold/weight search.',
          'limitations':['New adaptive hypothesis after seeing both original neural winter failures, not pristine holdout.',
                        'Temperature support does not cover schedule/other covariates or hidden seasonal changes.',
                        'Repeated validation and winter/Q1 household coverage limitations remain; no guaranteed Public/Private benefit.'],
          'selfcheck':checks,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    path=OUT/'plan.json';plan['declared_utc']=json.loads(path.read_text())['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    save(path,plan);print('SUPPORT_GATE_FROZEN',sha(path),flush=True)


def evaluate(name,fold,raw):
    paths,model=sources(name,fold)
    save(OUT/name/fold/'input_manifest.json',{'sources_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [*paths.values(),model/'manifest.json']}})
    manifest=json.loads((model/'manifest.json').read_text())
    for p,h in manifest['artifacts'].items():assert sha(model/p)==h,p
    month={'april':4,'september':9,'winter':2}[fold];fitmask=raw.timestamp.dt.month.isin([4,5,6,7,8,9]) if fold=='winter' else raw.timestamp.dt.month.lt(month)
    fit=raw.loc[fitmask].reset_index(drop=True);valid=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
    old_hash=lambda value:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    assert manifest['contract']['fit_ids_sha256']==old_hash(fit.id.to_numpy())
    assert manifest['contract']['fit_labels_sha256']==old_hash(fit.fan_energy.to_numpy())
    assert manifest['contract']['evaluation_ids_sha256']==old_hash(valid.id.to_numpy())
    weights,profile=support(fit,valid);save(OUT/name/fold/'profile.json',profile);array(OUT/name/fold/'weights.npy',weights)
    a={k:np.load(p) for k,p in paths.items()}
    for k in ['ids','base_ids','neural_ids']:
        if k in a:np.testing.assert_array_equal(a[k],valid.id.to_numpy())
    args=[a[k] for k in ['base_probability','base_quantiles','probability','quantiles','neural']]
    np.testing.assert_array_equal(np.rint(support_median(*args,np.zeros(len(valid)))*4)/4,a['baseline'])
    candidate=np.rint(support_median(*args,weights)*4)/4
    np.testing.assert_array_equal(candidate[weights==0],a['baseline'][weights==0])
    array(OUT/name/fold/'candidate.npy',candidate);array(OUT/name/fold/'ids.npy',valid.id.to_numpy())
    y=valid.fan_energy.to_numpy(float);obs=np.isfinite(y);reports={}
    masks={'overall':obs,'cold_lt50':obs&valid.Outdoor_Temperature.lt(50).to_numpy(),'extreme_le30':obs&valid.Outdoor_Temperature.le(30).to_numpy(),
           'zero_weight':obs&(weights==0),'positive_weight':obs&(weights>0)}
    for key,mask in masks.items():
        if not mask.any():continue
        b,c=[float(abs(y[mask]-v[mask]).mean()) for v in [a['baseline'],candidate]]
        reports[key]={'rows':int(mask.sum()),'baseline_mae':b,'candidate_mae':c,'fan_delta':c-b,'weighted_delta':.2*(c-b)}
    result={'scores':reports,'weights':{'zero_rows':int((weights==0).sum()),'full_rows':int((weights==.25).sum()),'mean':float(weights.mean()),'max':float(weights.max())}}
    save(OUT/name/fold/'metrics.json',result);print(name,fold,json.dumps(result),flush=True)
    return reports['overall']['fan_delta']


def run(winter=False,replay=False):
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan=json.loads((OUT/'plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert sha(ROOT/p)==h,p
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    if winter:
        selected=json.loads((OUT/'selection.json').read_text())['selected'];assert selected is not None
        delta=evaluate(selected,'winter',raw)
        save(OUT/'winter_selection.json',{'selected':selected,'passed':delta<=0,'fan_delta':delta,'production_eligible':False,
             'forward_not_run':True,'Q1_not_run':True,'plan_sha256':sha(OUT/'plan.json')})
    else:
        results={};eligible=[]
        for name in plan['candidates']:
            ds=[evaluate(name,f,raw) for f in ['april','september']];mean=.2*float(np.mean(ds));passed=max(ds)<=0 and mean<=-.001
            results[name]={'deltas':ds,'mean_weighted_delta':mean,'passed':passed}
            if passed:eligible.append((mean,name))
        selected=min(eligible)[1] if eligible else None
        result={'candidates':results,'selected':selected,'passed':selected is not None,'production_eligible':False,'plan_sha256':sha(OUT/'plan.json')}
        save(OUT/'selection.json',result);print(json.dumps(result,indent=2),flush=True)
    if replay:save(OUT/('winter_replay.json' if winter else 'replay.json'),{'passed':True,'no_model_import_fit_or_inference':True,'profiles_weights_candidates_scores_exact':True})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','replay','winter','winter-replay']);a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:run(a.mode.startswith('winter'),'replay' in a.mode)
