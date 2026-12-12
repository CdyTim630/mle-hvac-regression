"""One adaptive .75-asymptote mechanism-CDF candidate; pure saved arrays.

Only development, no fitting or production. The accepted .5*n/(n+672) model and
its existing acceptance remain unchanged. No grid search or alternate weight.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import v10_conditional_confidence as confidence
parent, math = confidence.parent, confidence.math
sha, ahash, save, array = parent.sha, parent.ahash, parent.save, parent.array
OUT = ROOT/'experiments/results/optimization_v10/conditional_confidence_strength'
FOLDS = ['april','september']
ASYMPTOTE = .75
SUPPORT_PRIOR = 672.

def weighted_median(tables, piece, bp, bq, p, q, weight):
    """Original median algorithm, with only .5/.5 replaced by row weights.

    The zero-weight oracle is the exact accepted S10 inverse implementation,
    including its floating-point convention. Other rows retain original atom
    checks, clipping and 64 bisections.
    """
    n = len(bp)
    weight = np.asarray(weight, float)
    assert weight.shape == (n,) and np.isfinite(weight).all() and ((weight >= 0) & (weight <= .75)).all()
    zero = weight == 0
    fallback = parent.legacy_functions()['pooled_median'](bp, bq, p, q) if zero.any() else None
    if zero.all():
        return fallback
    def cdf(values, right=True):
        return weight * math.mechanism_cdf(tables, piece, values, right) + (1 - weight) * math.s09_cdf(bp, bq, p, q, values, right)
    low, high = np.zeros(n), np.full(n, 30.)
    for _ in range(64):
        mid = (low + high) / 2; above = cdf(mid) >= .5
        high = np.where(above, mid, high); low = np.where(above, low, mid)
    atom = np.full(n, np.nan); distance = np.full(n, np.inf)
    def propose(rows, value, valid):
        d = np.abs(value - high[rows]); chosen = valid & (d < distance[rows])
        if chosen.any():
            rr = rows[chosen]; vv = value[chosen]; dd = d[chosen]
            order = np.argsort(dd, kind='stable'); rr, vv, dd = rr[order], vv[order], dd[order]
            _, first = np.unique(rr, return_index=True); rr, vv, dd = rr[first], vv[first], dd[first]
            atom[rr] = vv; distance[rr] = dd
    rows = np.arange(n)
    for value in [np.zeros(n), np.full(n, 5.), np.full(n, 30.), *np.clip(bq, 0, 30).T, *np.clip(q, 0, 30).T]:
        propose(rows, value, np.ones(n, bool))
    flat = piece['lo'] == piece['hi']; rr = piece['row'][flat]; shift = piece['lo'][flat]; tt = piece['table'][flat]
    ix = np.rint((high[rr] - shift) * 4).astype(np.int64) + 120; valid = (ix >= 0) & (ix < 241); ix = ix.clip(0, 240)
    propose(rr, np.clip(shift + math.RESIDUAL[ix], 0, 30), valid & (tables['pmf'][tt, ix + 3] > 0))
    close = distance <= 1e-10; probe = np.where(close, atom, high)
    fl, fr = cdf(probe, False), cdf(probe, True)
    snap = close & (fl < .5) & (fr >= .5); high[snap] = atom[snap]
    high[cdf(np.zeros(n)) >= .5] = 0.
    if zero.any():
        high[zero] = fallback[zero]
    assert np.isfinite(high).all() and ((high >= 0) & (high <= 30)).all()
    return high


def predict(cov, energy, fan, model, weight):
    assert list(cov.columns)==parent.COVARIATES
    ctx=parent.contexts(cov);hi=math.household_index(model['households'],cov.household_id.to_numpy())
    tables=math.compiled_tables(model);prediction=np.empty(len(cov));pieces=[]
    for first in range(0,len(cov),parent.BATCH):
        sl=slice(first,first+parent.BATCH)
        pc,qc=energy['cooling'];ph,qh=energy['heating']
        piece=math.segments(pc[sl],qc[sl],ph[sl],qh[sl],hi[sl],ctx[sl])
        prediction[sl]=weighted_median(tables,piece,*[fan[k][sl] for k in ['bp','bq','p','q']],weight[sl])
        pieces.append({'start':first,'rows':len(prediction[sl]),'segments':len(piece['row']),'sha256':{k:ahash(v) for k,v in piece.items()}})
    return prediction,pieces


def algorithm_guard():
    old=ast.parse(Path(confidence.__file__).read_text())
    old=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='weighted_median')
    new=ast.parse(Path(__file__).read_text())
    new=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='weighted_median')
    changes=0
    for node in ast.walk(new):
        if isinstance(node,ast.Compare) and isinstance(node.left,ast.Name) and node.left.id=='weight' and len(node.ops)==1 and isinstance(node.ops[0],ast.LtE) and isinstance(node.comparators[0],ast.Constant) and node.comparators[0].value==.75:
            node.comparators[0].value=.5;changes+=1
    assert changes==1 and ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
    return True


def selfcheck():
    assert algorithm_guard()
    # Existing genuine held-label poisoning invariance is repeated synthetically;
    # no real candidate prediction or validation score is computed here.
    inherited=confidence.selfcheck();assert inherited['passed']
    rng=np.random.default_rng(7821);n=24
    model={'households':np.array([7]),'pmf':rng.dirichlet(np.ones(244),size=50)}
    tables=math.compiled_tables(model);pc,ph,bp=rng.random((3,n));qc,qh=rng.uniform(0,60,(2,n,3))
    pc[:3]=[0,1,1];ph[:3]=[0,0,1];qc[1]=30.;qh[2]=30.
    hi=rng.integers(0,2,n);ctx=rng.integers(0,10,n)
    piece=math.segments(pc,qc,ph,qh,hi,ctx)
    bq=rng.uniform(0,30,(n,3));q=rng.uniform(0,30,(n,5));p=rng.dirichlet(np.ones(4),size=n)
    support=np.resize(np.array([0,1,48,671,672,673,13104],np.int64),n)
    oldweight=.5*support/(support+672.);newweight=ASYMPTOTE*support/(support+SUPPORT_PRIOR)
    old=confidence.weighted_median(tables,piece,bp,bq,p,q,oldweight)
    np.testing.assert_array_equal(weighted_median(tables,piece,bp,bq,p,q,oldweight),old)
    prediction=weighted_median(tables,piece,bp,bq,p,q,newweight)
    np.testing.assert_array_equal(prediction[support==0],old[support==0])
    assert np.all((newweight>=0)&(newweight<ASYMPTOTE)) and newweight[4]==.375
    for i in range(n):
        take=piece['row']==i;one={k:v[take].copy() for k,v in piece.items()};one['row'][:]=0
        actual=weighted_median(tables,one,bp[i:i+1],bq[i:i+1],p[i:i+1],q[i:i+1],newweight[i:i+1])
        np.testing.assert_array_equal(actual,prediction[i:i+1])
    endpoint=weighted_median(tables,piece,bp,bq,p,q,np.full(n,.75))
    assert np.isfinite(endpoint).all() and ((endpoint>=0)&(endpoint<=30)).all()
    return {'passed':True,'synthetic_only':True,'median_AST_only_difference_weight_upper_guard':True,
            'old_weight_raw_prediction_exact':True,'zero_support_raw_and_final_exact':True,
            'vector_new_weight_exact_scalar_rows':True,'original_held_label_poisoning_checks':inherited['all_fold_held_label_poison_and_added_held_rows_invariance'],
            'support_counts':[0,1,48,671,672,673,13104],
            'new_weights':(.75*np.array([0,1,48,671,672,673,13104])/(np.array([0,1,48,671,672,673,13104])+672.)).tolist()}


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/candidate.npy'))
    files=[Path(__file__),Path(confidence.__file__),Path(parent.__file__),Path(math.__file__),
           ROOT/'experiments/v9_distribution_pool.py',ROOT/'experiments/cache/train.pkl',
           ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',confidence.OUT/'plan.json',
           ROOT/'experiments/results/optimization_v10/platform/conditional_confidence_public_record.json']
    for fold in FOLDS:
        files+=confidence.paths(fold);d=confidence.OUT/fold
        proof=confidence.OUT/f'independent_{fold}_audit.json'
        assert json.loads(proof.read_text())['passed'] and json.loads((d/'replay.json').read_text())['passed']
        files += [proof]+[d/name for name in ['replay.json','input_manifest.json','fit_support.json','segments.json','metrics.json']]
        files += [d/f'{name}.npy' for name in ['ids','query_support','query_weight','raw_candidate','candidate','baseline']]
    plan={'declared_utc':datetime.now(timezone.utc).isoformat(),'candidate_count':1,'no_fit':True,
          'candidate':'w=.75*n/(n+672); w*unchanged mechanismCDF+(1-w)*S10CDF; same64-bisection/atom median andquarter rounding.',
          'motivation':'S11 official1.61065 improved by.01640 before this hypothesis. Test whether more mechanism weight at same supportshape adds value; no per-row Public labels available.',
          'primary_control':'Accepted confidence w=.5*n/(n+672). S10 comparison descriptive only.',
          'support':'n=jointfinite C/H/F rows of query household in same outer-fit. Same672, no targetmagnitude/error/context count. n0 exactS10; 0<=w<.75.',
          'unchanged':'All parenthistograms/smoothing, C/H p/q, anti-rank energy coupling and exact integration, S10CDF, 0.25grid, other3targets unchanged. Only asymptote.5->.75.',
          'algorithm':'Full original weighted_median copied; AST proves only weightupperguard.5->.75. Before candidate, samehelper with originalweights must reproduce fullrawconfidence andsegments exactly.',
          'prior_search':'No earlier .75*n/(n+672) mechanism candidate found. Existing .75 in fourstateCDF and outerNN joint is different; no multiweight sweep.',
          'fit_scope':{'april':'Jan-Mar jointfinite labels','september':'Jan-Aug jointfinite labels'},
          'folds':FOLDS,'gates':{'each_fan_delta_vs_confidence_le':0.,'mean_equal_month_weighted_delta_le':-.001,'target_weight':.2},
          'failure_policy':'Aprilworsening stopsSeptember; developmentfailure stopsallconfirmation. No alternateasymptote/prior/weight rescue.',
          'confirmation_if_pass':{'separate_frozen_source_required':True,'winter_delta_vs_confidence_le':0.,'forward_months':[3,5,7,8],
                                  'forward_improved_ge':3,'forward_mean_weighted_lt':0.,'each_forward_delta_le':.01,
                                  'samewinter_Q1_delta_lt':0.,'each_Q1_month_delta_le':.01,'January_included':True,'February_exact':True},
          'production_eligible':False,'no_production_test_or_submission_path':True,
          'adaptive_limit':'NewmodelafterS11Public and repeatedmonthresults; not a pristineholdout andnot a modificationofoldacceptance. Expectedgainnotguaranteed.',
          'versions':{'numpy':np.__version__,'pandas':pd.__version__},'selfcheck':selfcheck(),
          'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(files))}}
    if (OUT/'plan.json').exists():plan['declared_utc']=json.loads((OUT/'plan.json').read_text())['declared_utc']
    save(OUT/'plan.json',plan);print('FROZEN',sha(OUT/'plan.json'),flush=True)


def run(fold,replay=False):
    assert fold in FOLDS and 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    def forbidden(*a,**k):raise AssertionError('No native orhistogramfit in thisbranch')
    math.fit_tables=forbidden;parent.new_control=forbidden
    plan=json.loads((OUT/'plan.json').read_text());assert algorithm_guard()
    assert plan['versions']=={'numpy':np.__version__,'pandas':pd.__version__}
    for path,digest in plan['source_sha256'].items():assert sha(ROOT/path)==digest,path
    if fold=='september':assert json.loads((OUT/'april/metrics.json').read_text())['overall']['fan_delta_vs_confidence']<=0
    destination=OUT/fold;control=confidence.OUT/fold;source=parent.OUT/fold
    if replay:
        for name in ['ids','query_support','query_weight','raw_candidate','candidate','confidence']:
            assert (destination/f'{name}.npy').exists()
        assert (destination/'metrics.json').exists()
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl');fit=confidence.fit_rows(raw,fold)
    vm=raw.timestamp.dt.month.eq(parent.FOLDS[fold]);cov=raw.loc[vm,parent.COVARIATES].reset_index(drop=True);ids=cov.id.to_numpy()
    np.testing.assert_array_equal(fit.id.to_numpy(),np.load(source/'observed_fit_ids.npy'))
    np.testing.assert_array_equal(fit[parent.TARGETS].to_numpy(),np.load(source/'observed_fit_C_H_F.npy'))
    counts,support,oldweight=confidence.support_weights(fit,cov);weight=ASYMPTOTE*support/(support+SUPPORT_PRIOR)
    assert np.isfinite(weight).all() and ((weight>=0)&(weight<ASYMPTOTE)).all()
    for name,value in [('ids',ids),('query_support',support),('query_weight',oldweight)]:
        np.testing.assert_array_equal(value,np.load(control/f'{name}.npy'))
    fitcontract={'fit_ids_sha256':ahash(fit.id.to_numpy()),'fit_labels_sha256':ahash(fit[parent.TARGETS].to_numpy()),
                 'fit_households_sha256':ahash(fit.household_id.to_numpy()),'fit_context_sha256':ahash(parent.contexts(fit[parent.COVARIATES]))}
    inherited=json.loads((control/'input_manifest.json').read_text())['fit_contract']
    assert fitcontract['fit_ids_sha256']==inherited['observed_fit_ids_hash'] and fitcontract['fit_labels_sha256']==inherited['observed_fit_C_H_F_hash']
    assert fitcontract['fit_households_sha256']==inherited['fit_households_hash'] and fitcontract['fit_context_sha256']==inherited['fit_context_hash']
    with np.load(source/'tables.npz') as z:model={k:z[k] for k in z.files}
    energy={t:tuple(np.load(source/f'{t}_{k}.npy') for k in ['p','q']) for t in ['cooling','heating']}
    fan={k:np.load(p) for k,p in parent.fan_sources()[fold].items()};fan['p']=np.load(confidence.parity_dir(fold)/'probability.npy')
    for name in ['ids','base_ids']:
        if name in fan:np.testing.assert_array_equal(ids,fan[name])
    # Real full-array positive control uses exactly the original supportweight.
    previous_raw,oldpieces=predict(cov,energy,fan,model,oldweight)
    np.testing.assert_array_equal(previous_raw,np.load(control/'raw_candidate.npy'))
    assert oldpieces==json.loads((control/'segments.json').read_text())
    previous=np.rint(previous_raw*4)/4;np.testing.assert_array_equal(previous,np.load(control/'candidate.npy'))
    prediction,pieces=predict(cov,energy,fan,model,weight);candidate=np.rint(prediction*4)/4
    assert pieces==oldpieces
    np.testing.assert_array_equal(prediction[support==0],previous_raw[support==0])
    np.testing.assert_array_equal(candidate[support==0],previous[support==0])
    for name,v in [('ids',ids),('query_support',support),('query_weight',weight),('raw_candidate',prediction),('candidate',candidate),('confidence',previous)]:array(destination/f'{name}.npy',v)
    save(destination/'segments.json',pieces)
    save(destination/'input_manifest.json',{'plan_sha256':sha(OUT/'plan.json'),'fit_contract':fitcontract,'parent_fit_contract':inherited,
          'tables_sha256':sha(source/'tables.npz'),'original_weight_raw_control_exact':True,'all_segment_hashes_unchanged':True})
    # Evaluation truth is read only after candidate/provenance have been saved.
    y=raw.loc[vm,'fan_energy'].to_numpy(float);temperature=raw.loc[vm,'Outdoor_Temperature'].to_numpy(float);observed=np.isfinite(y)
    baseline=np.load(control/'baseline.npy');report={}
    masks={'overall':observed,'unseen':observed&(support==0),'seen_lt672':observed&(support>0)&(support<672),'seen_ge672':observed&(support>=672),
           'cold_lt50':observed&(temperature<50),'extreme_le30':observed&(temperature<=30),'truth0':y==0,'truth5':y==5,'truth30':y==30}
    for name,use in masks.items():
        if not use.any():continue
        a,b,c=[float(np.abs(y[use]-v[use]).mean()) for v in [baseline,previous,candidate]]
        report[name]={'rows':int(use.sum()),'S10_mae':a,'confidence_mae':b,'candidate_mae':c,'fan_delta_vs_confidence':c-b,'fan_delta_vs_S10':c-a}
    save(destination/'metrics.json',report)
    complete=[f for f in FOLDS if (OUT/f/'metrics.json').exists()]
    deltas={f:json.loads((OUT/f/'metrics.json').read_text())['overall']['fan_delta_vs_confidence'] for f in complete}
    if max(deltas.values())>0 or len(complete)==2:
        mean=.2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json',{'passed':len(complete)==2 and max(deltas.values())<=0 and mean<=-.001,'completed_folds':complete,
                                 'fan_deltas_vs_confidence':deltas,'mean_weighted_delta':mean,'production_eligible':False})
    if replay:save(destination/'replay.json',{'passed':True,'all_fits_forbidden':True,'all_arrays_metrics_exact':True,'old_weight_raw_control_exact':True})
    print(fold,json.dumps(report['overall']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['selfcheck','prepare','run'])
    p.add_argument('--fold',choices=FOLDS,default='april');p.add_argument('--replay',action='store_true');args=p.parse_args()
    if args.mode=='selfcheck':print(json.dumps(selfcheck()),flush=True)
    elif args.mode=='prepare':prepare()
    else:run(args.fold,args.replay)
