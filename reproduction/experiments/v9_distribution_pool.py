"""Bounded, saved-array-only fan ensemble experiment against submitted v7.

Three predeclared alternatives: 90%/100% four-state median weights and a
25% base + 75% four-state distribution pool. No model fitting or inference.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.v7_fan_four_mass import four_mass_median
from experiments.hurdle import mixture_median

OUT = ROOT / 'experiments/results/optimization_v9/distribution_pool'
OLD = ROOT / 'experiments/results/optimization_v7/fan_four_mass'
BASE = ROOT / 'experiments/results/hurdle/base'
VARIANTS = ['median90', 'median100', 'cdf75']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == value, f'Immutable result changed: {path}'
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def processed(v):
    return np.rint(np.clip(v, 0, 30)*4)/4


def quantile_cdf(q, levels, values, side='right'):
    """CDF of a piecewise-linear quantile curve, including flat-curve atoms."""
    knots = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q, 0, 30), axis=1), np.full(len(q), 30.)])
    alpha = np.array([0., *levels, 1.])
    lower = ((values[:, :, None] >= knots[:, None, :]) if side == 'right'
             else (values[:, :, None] > knots[:, None, :])).sum(axis=2)-1
    lower = lower.clip(0, knots.shape[1]-2)
    row = np.arange(len(q))[:, None]
    lo, hi = knots[row, lower], knots[row, lower+1]
    frac = np.divide(values-lo, hi-lo, out=np.zeros_like(values), where=hi > lo)
    result = alpha[lower]+frac.clip(0, 1)*(alpha[lower+1]-alpha[lower])
    result = np.where(values >= 30 if side == 'right' else values > 30, 1., result)
    result = np.where(values < 0 if side == 'right' else values <= 0, 0., result)
    return result


def pooled_median(bp, bq, p, q, weight=.75):
    """Exact inversion on union of all piecewise-linear CDF breakpoints."""
    result = np.empty(len(p))
    for start in range(0, len(p), 20000):
        sl = slice(start, start+20000)
        pb, qb, pm, qm = bp[sl], bq[sl], p[sl], q[sl]
        n = len(pb)
        x = np.sort(np.column_stack([np.zeros(n), np.clip(qb, 0, 30),
                                    np.clip(qm, 0, 30), np.full(n, 5.), np.full(n, 30.)]), axis=1)
        def cdf(side):
            ge = (lambda k: x >= k) if side == 'right' else (lambda k: x > k)
            base = (1-pb[:, None])*ge(0)+pb[:, None]*quantile_cdf(qb, [.1, .3, .5], x, side)
            mass = (pm[:, 0, None]*ge(0)+pm[:, 1, None]*ge(5)
                    +pm[:, 2, None]*quantile_cdf(qm, [.1, .3, .5, .7, .9], x, side)
                    +pm[:, 3, None]*ge(30))
            return (1-weight)*base+weight*mass
        right, left = cdf('right'), cdf('left')
        assert (right[:, -1] >= .5).all()
        ix = np.argmax(right >= .5, axis=1)
        rows = np.arange(n)
        candidate, fl = x[rows, ix], left[rows, ix]
        prev = np.maximum(0, ix-1)
        xp, fp = x[rows, prev], right[rows, prev]
        interpolate = (ix > 0) & (fl >= .5) & (fl > fp)
        frac = np.divide(.5-fp, fl-fp, out=np.zeros(n), where=fl > fp).clip(0, 1)
        result[sl] = np.where(interpolate, xp+frac*(candidate-xp), candidate)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 30)).all()
    return result


def selfcheck():
    rng = np.random.default_rng(20261015)
    p = rng.dirichlet([1, 1, 1, 1], 1000)
    q = rng.uniform(.01, 29.99, (1000, 5))
    bp = rng.uniform(.001, .999, 1000)
    bq = rng.uniform(.01, 29.99, (1000, 3))
    np.testing.assert_allclose(pooled_median(bp, bq, p, q, 1.), four_mass_median(p, q), atol=1e-12, rtol=0)
    np.testing.assert_allclose(pooled_median(bp, bq, p, q, 0.), mixture_median(bp, bq, [.1,.3,.5]), atol=1e-12, rtol=0)
    atoms = np.array([[1.,0,0,0], [0,1.,0,0], [0,0,0,1.]])
    np.testing.assert_allclose(pooled_median(np.ones(3), np.ones((3,3))*10, atoms, np.ones((3,5))*10), [0,5,30])
    flat = quantile_cdf(np.full((1,3), 5.), [.1,.3,.5], np.array([[5.,30.]]))
    flat_left = quantile_cdf(np.full((1,3), 5.), [.1,.3,.5], np.array([[5.,30.]]), 'left')
    np.testing.assert_array_equal(flat, [[.5,1.]])
    np.testing.assert_array_equal(flat_left, [[.1,1.]])
    return {'base_and_four_mass_endpoints': True, 'three_point_atoms': True, 'quantile_flat_jump': True}


def prepare():
    paths = [Path(__file__), ROOT/'experiments/cache/train.pkl', ROOT/'experiments/v7_fan_four_mass.py',
             ROOT/'experiments/hurdle.py', ROOT/'submission_v7_four_mass.csv']
    for fold in ['april','september']:
        paths += [OLD/'development'/fold/(f+'.npy') for f in ['ids','base','component','candidate_fan','probability','quantiles']]
        paths += [BASE/f'{fold}_{f}.npy' for f in ['id','fan_energy_probability','fan_energy_quantiles']]
    plan = {'declared_date_client': '2026-10-15', 'baseline': 'Submitted v7 Public1.63132; same-fold saved predictions',
            'variants': VARIANTS, 'weights': {'median90':.9,'median100':1.,'cdf75':.75},
            'cdf': 'Base positive knots [0,.1,.3,.5,1] at [0, sorted clipped q,30]; four-state conditional knots [0,.1,.3,.5,.7,.9,1]. Right-continuous CDF including flat quantile atoms. Exact union-knot inverse at .5.',
            'tail_limit': 'Base positive upper tail is a linear extension from q.5 to cap30; not separately learned.',
            'development_gates': {'each_delta_le':0., 'mean_weighted_delta_le':-.001},
            'selection': 'Smallest equal-month mean weighted delta among qualifying candidates; declared order breaks ties. Freeze one winner for confirmation.',
            'confirmation': {'folds':['winter','march','may','july','august'], 'winter_le':0., 'minimum_forward_improved':3, 'mean_forward_lt':0., 'each_forward_le':.01},
            'Q1': {'same_winter_models':True, 'quarter_delta_lt':0., 'each_month_le':.01},
            'no_training_or_model_inference':True, 'postprocessing':'clip0..30; nearest .25',
            'selfcheck':selfcheck(), 'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths}}
    save(OUT/'plan.json', plan)
    print('Frozen distribution-pooling plan', sha(OUT/'plan.json'), flush=True)


def run():
    plan = json.loads((OUT/'plan.json').read_text())
    for p,h in plan['source_sha256'].items(): assert sha(ROOT/p)==h, p
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    results = {}
    for fold,month in [('april',4),('september',9)]:
        old = OLD/'development'/fold
        frame = raw.loc[raw.timestamp.dt.month.eq(month)]
        ids = np.load(old/'ids.npy')
        np.testing.assert_array_equal(ids, frame.id.to_numpy())
        np.testing.assert_array_equal(ids, np.load(BASE/f'{fold}_id.npy'))
        base, component, baseline, p, q = [np.load(old/(n+'.npy')) for n in ['base','component','candidate_fan','probability','quantiles']]
        bp, bq = [np.load(BASE/f'{fold}_fan_energy_{n}.npy') for n in ['probability','quantiles']]
        np.testing.assert_allclose(base, mixture_median(bp,bq,[.1,.3,.5]), rtol=1e-10,atol=1e-10)
        np.testing.assert_array_equal(component, four_mass_median(p,q))
        np.testing.assert_array_equal(baseline, processed(.25*base+.75*component))
        y = frame.fan_energy.to_numpy(dtype=float);take=np.isfinite(y)
        score = lambda v: float(np.abs(y[take]-v[take]).mean())
        before = score(baseline)
        candidates = {'median90':processed(.1*base+.9*component), 'median100':processed(component),
                      'cdf75':processed(pooled_median(bp,bq,p,q))}
        result = {'baseline_mae':before, 'rows':len(y), 'observed_rows':int(take.sum()), 'candidates':{}}
        dest=OUT/'development'/fold;dest.mkdir(parents=True,exist_ok=True)
        for name,v in candidates.items():
            after=score(v)
            result['candidates'][name]={'mae':after,'fan_delta':after-before,'weighted_delta':.2*(after-before)}
            path=dest/f'{name}.npy'
            if path.exists():np.testing.assert_array_equal(np.load(path),v)
            else:np.save(path,v)
        save(dest/'metrics.json', result);results[fold]=result
        print(fold, json.dumps(result), flush=True)
    candidates={}
    for name in VARIANTS:
        deltas=[results[f]['candidates'][name]['fan_delta'] for f in ['april','september']]
        mean=float(np.mean(deltas))*.2
        candidates[name]={'deltas':deltas,'mean_weighted_delta':mean,'passed':all(d<=0 for d in deltas) and mean<=-.001}
    qualified=[n for n in VARIANTS if candidates[n]['passed']]
    selected=min(qualified,key=lambda n:candidates[n]['mean_weighted_delta']) if qualified else None
    result={'plan_sha256':sha(OUT/'plan.json'),'candidates':candidates,'selected':selected,'no_training_or_model_inference':True}
    save(OUT/'selection.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['selfcheck','prepare','run'])
    mode=parser.parse_args().mode
    if mode=='selfcheck':print(selfcheck())
    elif mode=='prepare':prepare()
    else:run()
