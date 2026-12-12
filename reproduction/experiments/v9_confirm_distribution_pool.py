"""Fixed saved-array confirmation for the selected v9 fan distribution pool."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments import v9_distribution_pool as m

OUT=m.OUT/'confirmation'
FOLDS={'winter':2,'march':3,'may':5,'july':7,'august':8}


def source_paths():
    locations=json.loads((m.OLD/'confirmation/plan.json').read_text())['locations']
    paths={}
    for fold in FOLDS:
        old=m.OLD/'confirmation'/fold
        paths[fold]={n:str((old/(n+'.npy')).relative_to(ROOT)) for n in ['ids','base','candidate_fan','probability','quantiles']}
        if fold=='winter':
            folder=ROOT/'experiments/results/hurdle/cold_transfer'
            paths[fold].update({n:str((folder/('cold_transfer_'+suffix+'.npy')).relative_to(ROOT)) for n,suffix in [('base_ids','id'),('base_probability','fan_energy_probability'),('base_quantiles','fan_energy_quantiles')]})
        else:
            folder=ROOT/locations[fold]['base']
            paths[fold].update({n:str((folder/(suffix+'.npy')).relative_to(ROOT)) for n,suffix in [('base_ids','prediction_ids'),('base_probability','probability'),('base_quantiles','quantiles')]})
    q=m.OLD/'whole_q1'
    paths['Q1']={n:str((q/(suffix+'.npy')).relative_to(ROOT)) for n,suffix in [('ids','ids'),('base','base'),('base_probability','base_probability'),('base_quantiles','base_quantiles'),('probability','new_probability'),('quantiles','new_quantiles'),('candidate_fan','candidate_fan')]}
    return paths


def analytic_check():
    rng=np.random.default_rng(20261015)
    p=rng.dirichlet([1,1,1,1],10000);bp=rng.uniform(0,1,10000)
    continuous=.25*bp+.75*p[:,2]
    a0=.25*(1-bp)+.75*p[:,0];a5=.75*p[:,1]
    expected=np.where(a0>=.5,0,np.where(a0+continuous/6>=.5,30*(.5-a0)/continuous,
                np.where(a0+continuous/6+a5>=.5,5,np.minimum(30,30*(.5-a0-a5)/continuous))))
    actual=m.pooled_median(bp,np.tile(np.array([.1,.3,.5])*30,(len(p),1)),p,np.tile(np.array([.1,.3,.5,.7,.9])*30,(len(p),1)))
    np.testing.assert_allclose(actual,expected,atol=2e-13,rtol=0)
    return {'independent_uniform_continuous_plus_atoms_closed_form_cases':len(p),'max_absolute_difference':float(np.max(np.abs(actual-expected)))}


def prepare():
    selection=json.loads((m.OUT/'selection.json').read_text())
    assert selection['selected']=='cdf75' and selection['candidates']['cdf75']['passed']
    paths=source_paths()
    files=set(v for entry in paths.values() for v in entry.values())
    files.update(['experiments/v9_confirm_distribution_pool.py','experiments/v9_distribution_pool.py','experiments/results/optimization_v9/distribution_pool/plan.json','experiments/results/optimization_v9/distribution_pool/selection.json','experiments/cache/train.pkl'])
    plan={'selected':'cdf75','paths':paths,'policy':json.loads((m.OUT/'plan.json').read_text())['confirmation'],
          'Q1_policy':json.loads((m.OUT/'plan.json').read_text())['Q1'],
          'all_control_models_reused_no_fits':True,'source_sha256':{p:m.sha(ROOT/p) for p in sorted(files)},'analytic_check':analytic_check()}
    m.save(OUT/'plan.json',plan)
    print('Confirmation frozen',m.sha(OUT/'plan.json'),flush=True)


def scores(frame,baseline,prediction):
    y=frame.fan_energy.to_numpy(dtype=float)
    masks={'overall':np.ones(len(y),dtype=bool),'cold_lt50':frame.Outdoor_Temperature.lt(50).to_numpy(),
           'extreme_cold_le30':frame.Outdoor_Temperature.le(30).to_numpy(),
           'truth_zero':y==0,'truth_five':y==5,'truth_thirty':y==30,'truth_other_interior':(y>0)&(y<30)&(y!=5)}
    result={}
    for name,mask in masks.items():
        use=mask&np.isfinite(y)
        if not use.any():continue
        a,b=[float(np.mean(np.abs(y[use]-v[use]))) for v in [baseline,prediction]]
        result[name]={'n':int(use.sum()),'baseline_mae':a,'candidate_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a)}
    return result


def run():
    plan=json.loads((OUT/'plan.json').read_text())
    for path,h in plan['source_sha256'].items():assert m.sha(ROOT/path)==h,path
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');reports={};predictions={}
    for fold,month in FOLDS.items():
        d={n:np.load(ROOT/p) for n,p in plan['paths'][fold].items()}
        frame=raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        np.testing.assert_array_equal(d['ids'],frame.id.to_numpy());np.testing.assert_array_equal(d['ids'],d['base_ids'])
        np.testing.assert_allclose(d['base'],m.mixture_median(d['base_probability'],d['base_quantiles'],[.1,.3,.5]),rtol=1e-7,atol=1e-5)
        baseline=m.processed(.25*d['base']+.75*m.four_mass_median(d['probability'],d['quantiles']))
        np.testing.assert_array_equal(baseline,d['candidate_fan'])
        pred=m.processed(m.pooled_median(d['base_probability'],d['base_quantiles'],d['probability'],d['quantiles']))
        reports[fold]=scores(frame,baseline,pred);predictions[fold]=pred
        dest=OUT/fold;dest.mkdir(exist_ok=True,parents=True)
        for name,a in [('ids',d['ids']),('baseline',baseline),('candidate',pred)]:
            path=dest/(name+'.npy')
            if path.exists():np.testing.assert_array_equal(np.load(path),a)
            else:np.save(path,a)
        m.save(dest/'metrics.json',reports[fold]);print(fold,json.dumps(reports[fold]['overall']),flush=True)
    ds=[reports[f]['overall']['fan_delta'] for f in ['march','may','july','august']]
    gates={'winter_nonworse':reports['winter']['overall']['fan_delta']<=0,'mean_forward_lt0':float(np.mean(ds))<0,'at_least3of4':sum(x<0 for x in ds)>=3,'each_forward_le01':all(x<=.01 for x in ds)}
    result={'gates':gates,'passed':all(gates.values()),'mean_forward_weighted_delta':float(np.mean(ds))*.2,'plan_sha256':m.sha(OUT/'plan.json')}
    if result['passed']:
        d={n:np.load(ROOT/p) for n,p in plan['paths']['Q1'].items()}
        frame=raw.loc[raw.timestamp.dt.month.le(3)].reset_index(drop=True)
        np.testing.assert_array_equal(d['ids'],frame.id.to_numpy())
        pred=m.processed(m.pooled_median(d['base_probability'],d['base_quantiles'],d['probability'],d['quantiles']))
        feb=frame.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(pred[feb],predictions['winter'])
        q1={'quarter':scores(frame,d['candidate_fan'],pred),'months':{}}
        for month in [1,2,3]:
            take=frame.timestamp.dt.month.eq(month).to_numpy()
            q1['months'][str(month)]=scores(frame.loc[take].reset_index(drop=True),d['candidate_fan'][take],pred[take])
        q1['passed']=q1['quarter']['overall']['fan_delta']<0 and all(v['overall']['fan_delta']<=.01 for v in q1['months'].values())
        q1['households']=int(frame.household_id.nunique());q1['retrospective_not_independent']=True
        dest=OUT/'Q1';dest.mkdir(parents=True,exist_ok=True)
        path=dest/'candidate.npy'
        if path.exists():np.testing.assert_array_equal(np.load(path),pred)
        else:np.save(path,pred)
        m.save(dest/'metrics.json',q1);result['Q1_passed']=q1['passed'];print('Q1',json.dumps(q1['quarter']['overall']),flush=True)
    else:result['Q1_passed']=None
    result['production_eligible']=result['passed'] and result['Q1_passed'] is True
    m.save(OUT/'acceptance.json',result);print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);args=p.parse_args()
    prepare() if args.mode=='prepare' else run()
