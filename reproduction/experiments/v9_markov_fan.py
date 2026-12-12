"""Single weak Markov posterior correction, training-only transition counts.

The current classifier probabilities and all magnitude models are reused.
No validation labels initialize or update the filter. This is a hypothesis
about state persistence, not a claim that boosted probabilities are emissions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments import v9_distribution_pool as shared
from experiments.v7_fan_four_mass import classes, four_mass_median

OUT=ROOT/'experiments/results/optimization_v9/markov_fan'
STRENGTH=.25


def estimate(fit):
    f=fit[['household_id','timestamp','fan_energy']].sort_values(['household_id','timestamp']).reset_index(drop=True)
    y=f.fan_energy.to_numpy();observed=np.isfinite(y);state=np.full(len(f),-1,dtype=int);state[observed]=classes(y[observed])
    hh=f.household_id.to_numpy(dtype=int)
    assert ((hh>=1)&(hh<=200)).all()
    counts=np.zeros((201,4,4),dtype=float);marginal=np.zeros((201,4),dtype=float)
    np.add.at(marginal,(hh[observed],state[observed]),1)
    elapsed=f.timestamp.diff().dt.total_seconds().to_numpy()
    pair=observed&np.roll(observed,1)&(hh==np.roll(hh,1))&(elapsed==1800)
    np.add.at(counts,(hh[pair],np.roll(state,1)[pair],state[pair]),1)
    pooled=counts.sum(axis=0)+1
    global_a=pooled/pooled.sum(axis=1,keepdims=True)
    pooled_pi=marginal.sum(axis=0)+1
    global_pi=pooled_pi/pooled_pi.sum()
    a=(counts+100*global_a[None,:,:])/(counts.sum(axis=2,keepdims=True)+100)
    pi=(marginal+100*global_pi[None,:])/(marginal.sum(axis=1,keepdims=True)+100)
    return a,pi,{'observed_fit_rows':int(observed.sum()),'adjacent_observed_pairs':int(pair.sum()),'global_transition':global_a.tolist(),'global_prior':global_pi.tolist()}


def filtered(frame,p,a,pi):
    assert p.shape==(len(frame),4) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-12,rtol=0)
    ids=frame.household_id.to_numpy(dtype=int)
    # pandas may store timestamps in microseconds or nanoseconds; use seconds.
    ticks=((frame.timestamp-pd.Timestamp('1970-01-01',tz='UTC')).dt.total_seconds().to_numpy()/1800).astype('int64')
    order=np.argsort(ticks,kind='stable');sorted_ticks=ticks[order]
    cut=np.r_[0,np.flatnonzero(np.diff(sorted_ticks))+1,len(frame)]
    last=np.full(201,-1000000000000,dtype=np.int64);previous=pi.copy();result=np.empty_like(p)
    for start,end in zip(cut[:-1],cut[1:]):
        take=order[start:end];homes=ids[take];t=ticks[take]
        assert len(np.unique(homes))==len(homes),'Duplicate household time'
        continuous=t-last[homes]==1
        prior=np.einsum('ni,nij->nj',previous[homes],a[homes])
        prior=np.where(continuous[:,None],prior,pi[homes])
        weights=np.maximum(prior/np.maximum(pi[homes],1e-15),1e-15)**STRENGTH
        new=p[take]*weights
        new/=new.sum(axis=1,keepdims=True)
        result[take]=new;previous[homes]=new;last[homes]=t
    return result


def checks():
    rng=np.random.default_rng(71015)
    f=pd.DataFrame({'household_id':[1]*10+[2]*10,'timestamp':list(pd.date_range('2017-01-01',periods=10,freq='30min',tz='UTC'))*2,'fan_energy':[0,0,5,5,5,10,30,30,0,5]*2})
    a,pi,_=estimate(f);p=rng.dirichlet(np.ones(4),20)
    original=filtered(f,p,a,pi)
    prefix=f.timestamp<=f.timestamp.iloc[5]
    np.testing.assert_array_equal(filtered(f.loc[prefix].reset_index(drop=True),p[prefix],a,pi),original[prefix])
    changed=f.copy();changed['fan_energy']=rng.normal(size=len(f))*10000
    np.testing.assert_array_equal(filtered(changed,p,a,pi),original)
    permutation=rng.permutation(len(f))
    np.testing.assert_array_equal(filtered(f.iloc[permutation].reset_index(drop=True),p[permutation],a,pi),original[permutation])
    p2=p.copy();p2[10:]=[1,0,0,0]
    np.testing.assert_array_equal(filtered(f,p2,a,pi)[:10],original[:10])
    # First observation resets to the training prior, hence posterior unchanged.
    np.testing.assert_allclose(original[[0,10]],p[[0,10]],atol=1e-15,rtol=0)
    return {'causal_prefix':True,'held_label_invariance':True,'row_order':True,'household_isolation':True,'first_step_raw_probability':True}


def prepare():
    paths=[Path(__file__),ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/v7_fan_four_mass.py',ROOT/'experiments/cache/train.pkl']
    for fold in ['april','september']:
        paths += [shared.OLD/'development'/fold/(n+'.npy') for n in ['ids','base','candidate_fan','probability','quantiles']]
    plan={'hypothesis':'Weak sequential prior correction of four-state posterior; cannot assume independent emissions.',
          'candidate_count':1,'strength':STRENGTH,'household_transition_prior_pseudocount_per_source_state':100,
          'global_transition_dirichlet_cell_pseudocount':1,'household_state_prior_pseudocount':100,
          'transition_pairs':'Fit labels only; same household, exactly30min, both finite',
          'recursion':'prior=previous filtered posterior @ training transition; p_new proportional p_raw*(prior/training_state_prior)^.25',
          'reset':'Every first observation or gap other than exactly30min resets to training prior; NEVER last validation truth',
          'base_and_quantiles_weights':'Same original v7, .25 base+.75 fourstate(filtered p,q), quarter rounding',
          'development_gate':{'each_fan_delta_le':0,'mean_weighted_delta_le':-.001},
          'confirmation':'Only if development passes; fixed March/May/July/August+Apr-Sep->Feb; no changes to strength/profile. Q1 same model stress.',
          'failure_policy':'No parameter/weight search to rescue','tests':checks(),
          'source_sha256':{str(p.relative_to(ROOT)):shared.sha(p) for p in paths}}
    shared.save(OUT/'plan.json',plan);print('Frozen Markov plan',shared.sha(OUT/'plan.json'),flush=True)


def run():
    plan=json.loads((OUT/'plan.json').read_text())
    for p,h in plan['source_sha256'].items():assert shared.sha(ROOT/p)==h,p
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');results={}
    for fold,month in [('april',4),('september',9)]:
        fit=raw.loc[raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
        valid=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        folder=shared.OLD/'development'/fold
        np.testing.assert_array_equal(valid.id.to_numpy(),np.load(folder/'ids.npy'))
        base,p,q,baseline=[np.load(folder/(n+'.npy')) for n in ['base','probability','quantiles','candidate_fan']]
        np.testing.assert_array_equal(baseline,shared.processed(.25*base+.75*four_mass_median(p,q)))
        a,pi,meta=estimate(fit);pf=filtered(valid,p,a,pi)
        candidate=shared.processed(.25*base+.75*four_mass_median(pf,q))
        y=valid.fan_energy.to_numpy(dtype=float);take=np.isfinite(y)
        before,after=[float(np.mean(np.abs(y[take]-v[take]))) for v in [baseline,candidate]]
        report={'baseline_mae':before,'candidate_mae':after,'fan_delta':after-before,'weighted_delta':.2*(after-before),'training_summary':meta}
        dest=OUT/fold;dest.mkdir(exist_ok=True,parents=True)
        for n,v in [('ids',valid.id.to_numpy()),('transition',a),('prior',pi),('probability',pf),('candidate',candidate)]:
            path=dest/(n+'.npy')
            if path.exists():np.testing.assert_array_equal(np.load(path),v)
            else:np.save(path,v)
        shared.save(dest/'metrics.json',report);results[fold]=report;print(fold,json.dumps(report),flush=True)
    deltas=[r['fan_delta'] for r in results.values()];mean=float(np.mean(deltas))*.2
    result={'passed':all(v<=0 for v in deltas) and mean<=-.001,'deltas':deltas,'mean_weighted_delta':mean,'no_model_training_or_inference':True}
    shared.save(OUT/'selection.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run','checks']);args=p.parse_args()
    if args.mode=='prepare':prepare()
    elif args.mode=='run':run()
    else:print(checks())
