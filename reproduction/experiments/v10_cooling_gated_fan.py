"""One fixed fan CDF mixture with neural weight .25*original P(cooling>0).

Saved experts only. No model or histogram fit, no threshold or weight search.
This new adaptive hypothesis preserves every previous branch's rejection.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import sys
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_neural_conditional_joint as source
from experiments import v10_cooling_gated_fan_math as decoder

confidence, parent, math = source.confidence, source.parent, source.math
sha, ah, save, array = source.sha, source.ahash, source.save, source.array
OUT = ROOT / 'experiments/results/optimization_v10/cooling_gated_fan'
FOLDS = ['april', 'september', 'winter']


def read(path): return json.loads(Path(path).read_text())


def selfcheck():
    rng = np.random.default_rng(20261015); n = 16
    pmf = rng.dirichlet(np.ones(244), size=50)
    tables = math.compiled_tables({'households': np.array([7]), 'pmf': pmf})
    pc, ph, bp = rng.random((3, n)); pc[:4] = [0, 1, 0, 1]; ph[:4] = [0, 0, 1, 1]
    qc, qh = rng.uniform(0, 60, (2, n, 3)); qc[1] = 0.; qh[2] = 60.
    piece = math.segments(pc, qc, ph, qh, rng.integers(0, 2, n), rng.integers(0, 10, n))
    bq = rng.uniform(0, 30, (n, 3)); q = rng.uniform(0, 30, (n, 5))
    bq[0] = 0.; q[1] = 5.
    p = rng.dirichlet(np.ones(4), n); pn = rng.dirichlet(np.ones(121), n).astype('float32')
    w = np.resize(np.array([0., .25, .49, .5]), n); nw = .25 * pc
    got = decoder.gated_median(tables, piece, bp, bq, p, q, pn, w, nw)
    answers = []
    for i in range(n):
        use = piece['row'] == i; one = {k: v[use].copy() for k, v in piece.items()}; one['row'][:] = 0
        answers.append(decoder.scalar_oracle(pmf, one, bp[i], bq[i], p[i], q[i], pn[i], w[i], nw[i]))
        row = decoder.gated_median(tables, one, bp[i:i+1], bq[i:i+1], p[i:i+1], q[i:i+1], pn[i:i+1], w[i:i+1], nw[i:i+1])
        np.testing.assert_array_equal(row, got[i:i+1])
    np.testing.assert_allclose(got, answers, atol=1e-10, rtol=0)
    old = confidence.weighted_median(tables, piece, bp, bq, p, q, w)
    np.testing.assert_array_equal(got[nw == 0], old[nw == 0])
    np.testing.assert_array_equal(decoder.gated_median(tables, piece, bp, bq, p, q, pn, w, np.zeros(n)), old)
    fixed = decoder.gated_median(tables, piece, bp, bq, p, q, pn, w, np.full(n, .25))
    np.testing.assert_array_equal(fixed, source.joint_median(tables, piece, bp, bq, p, q, pn, w))
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    return {'passed': True, 'scalar_rows': n, 'scalar_max_abs_error': float(np.max(abs(got-answers))),
        'rowwise_exact': True, 'zero_cooling_probability_exactS11': True,
        'constant_quarter_exact_original_joint': True, 'no_native_model_imports': True}


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/metrics.json'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    assert review['decoder_sha256'] == sha(decoder.__file__)
    oldplan = read(source.OUT / 'plan.json')
    sources = dict(oldplan['source_sha256'])
    for p, h in sources.items(): assert sha(ROOT / p) == h, p
    files = [Path(__file__), Path(decoder.__file__), Path(source.__file__),
        ROOT / 'experiments/v10_fan_support_gate.py', ROOT / 'experiments/v10_fan_cdf_math.py',
        OUT / 'prefit_source_review.json', source.OUT / 'plan.json', source.OUT / 'current_best_decision.json',
        source.OUT / 'independent_development_audit.json', source.OUT / 'independent_winter_audit.json',
        source.OUT / 'confirmation/independent_Q1_audit.json']
    for fold in FOLDS:
        for proof in [source.OUT / fold / 'replay.json', confidence.OUT / f'independent_{fold}_audit.json']:
            assert read(proof)['passed']; files.append(proof)
        files += [confidence.OUT / fold / n for n in ['ids.npy', 'candidate.npy', 'raw_candidate.npy', 'query_support.npy', 'query_weight.npy', 'segments.json']]
    sources.update({str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))})
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'formula': 'a=.25*original_cooling_probability; a*HHpriorNN_CDF+(1-a)*S11_CDF. S11=w*mechanism+(1-w)*S10;w=.5*n/(n+672).',
        'hypothesis': 'The fixed neural fan expert may transfer better in predicted cooling conditions; probability weighting limits its contribution when heating or idle is predicted. This is an assumption to test, not a known causal regime.',
        'adaptive_history': 'Chosen after fixed joint winter regressions, temperature-support gate failure and OOF loss selector May rejection. New declared functional gate, not retuning or accepting any rejected parent. Reused months are not untouched holdouts.',
        'weight_inputs': 'Only saved original same-fold cooling occurrence probability; no true cooling, fitted cooling sigmoid, household outcome, time or threshold.',
        'fixed_components': 'All native p/q, NN checkpoint/PMF, fit-only histogram, support, S11 CDF untouched. Only fan target changes.',
        'decoder': 'Float64 normalized NN PMF; analytic piecewise CDF;64bisections plus original/NN/residual atoms; median then nearest.25. a=0 returns exact original S11, not new numerical surrogate.',
        'order': FOLDS, 'development_gates': {'each_delta_le': 0., 'mean_weighted_delta_le': -.001, 'target_weight': .2},
        'winter_gate': {'fan_delta_le': 0.},
        'further_confirmation': {'forward_months':[3,5,7,8], 'forward_improved_ge':3, 'forward_mean_weighted_lt':0., 'each_forward_delta_le':.01, 'Q1_delta_lt':0., 'each_Q1_month_delta_le':.01, 'February_exact':True},
        'failure_policy': 'April worsening stopsSeptember; development failure stopswinter; winter failure stopsconfirmation. No coefficient, p exponent, threshold, expert or regime rescue.',
        'native_model_or_histogram_fit': False, 'production_eligible':False,
        'versions': {'numpy':np.__version__, 'pandas':pd.__version__}, 'selfcheck':selfcheck(), 'source_sha256':sources}
    save(OUT / 'plan.json',plan); print('FROZEN',sha(OUT / 'plan.json'),flush=True)


def predict(cov, energy, fan, model, pn, weight):
    assert list(cov) == parent.COVARIATES
    ctx = parent.contexts(cov); hi = math.household_index(model['households'], cov.household_id.to_numpy())
    tables = math.compiled_tables(model); out = np.empty(len(cov)); segments = []
    for start in range(0,len(cov),parent.BATCH):
        s = slice(start,start+parent.BATCH)
        pc,qc = [v[s] for v in energy['cooling']]; ph,qh = [v[s] for v in energy['heating']]
        piece = math.segments(pc,qc,ph,qh,hi[s],ctx[s])
        out[s] = decoder.gated_median(tables,piece,*[fan[k][s] for k in ['bp','bq','p','q']],pn[s],weight[s],.25*pc)
        segments.append({'start':start,'rows':len(out[s]),'segments':len(piece['row']),'sha256':{k:ah(v) for k,v in piece.items()}})
    return out,segments


def run(fold,replay=False):
    assert not any(k in sys.modules for k in ['torch','lightgbm','catboost'])
    plan = read(OUT / 'plan.json')
    assert plan['versions'] == {'numpy':np.__version__,'pandas':pd.__version__}
    for p,h in plan['source_sha256'].items(): assert sha(ROOT/p)==h,p
    def forbidden(*a,**kw): raise AssertionError('Histogram fitting forbidden in this saved-expert experiment')
    math.fit_tables=forbidden
    if fold=='september':
        assert read(OUT/'april/metrics.json')['fan_delta']<=0
        assert read(OUT/'april/replay.json')['passed'] and read(OUT/'independent_april_audit.json')['passed']
    if fold=='winter':
        assert read(OUT/'selection.json')['passed']
        assert read(OUT/'september/replay.json')['passed'] and read(OUT/'independent_september_audit.json')['passed']
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl'); use=raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    cov=raw.loc[use,parent.COVARIATES].reset_index(drop=True); ids=cov.id.to_numpy()
    component=parent.OUT/fold; old=confidence.OUT/fold; nd=source.nn_dir(fold)
    for path in [old/'ids.npy',nd/'ids.npy']:
        np.testing.assert_array_equal(ids,np.load(path))
    with np.load(component/'tables.npz') as z: model={k:z[k].copy() for k in z.files}
    energy={t:tuple(np.load(component/f'{t}_{k}.npy') for k in ['p','q']) for t in ['cooling','heating']}
    fan={k:np.load(v) for k,v in parent.fan_sources()[fold].items()}
    fan['p']=np.load(confidence.parity_dir(fold)/'probability.npy')
    for k in ['ids','base_ids']:
        if k in fan: np.testing.assert_array_equal(fan[k],ids)
    np.testing.assert_array_equal(ids,np.load(confidence.parity_dir(fold)/'ids.npy'))
    support,weight=[np.load(old/f'{k}.npy') for k in ['query_support','query_weight']]
    np.testing.assert_array_equal(weight,.5*support/(support+672))
    pn=np.load(nd/'probability.npy'); baseline=np.load(old/'candidate.npy')
    predicted,segments=predict(cov,energy,fan,model,pn,weight)
    assert segments==read(old/'segments.json')
    candidate=np.rint(predicted*4)/4; nw=.25*energy['cooling'][0]
    np.testing.assert_array_equal(predicted[nw==0],np.load(old/'raw_candidate.npy')[nw==0])
    d=OUT/fold
    if replay: assert (d/'candidate.npy').exists()
    for name,v in [('ids',ids),('neural_weight',nw),('baseline',baseline),('raw_candidate',predicted),('candidate',candidate)]:
        array(d/f'{name}.npy',v)
    save(d/'segments.json',segments)
    truth=raw.loc[use,'fan_energy'].to_numpy(float); finite=np.isfinite(truth)
    a,b=[float(abs(truth[finite]-v[finite]).mean()) for v in [baseline,candidate]]
    report={'observed_rows':int(finite.sum()),'S11_mae':a,'candidate_mae':b,'fan_delta':b-a,'weighted_delta':.2*(b-a),
        'neural_weight_mean':float(nw.mean()),'neural_zero_weight_rows':int((nw==0).sum()),'changed_query_rows':int((candidate!=baseline).sum())}
    save(d/'metrics.json',report)
    if replay: save(d/'replay.json',{'passed':True,'no_native_models_or_histogram_fit':True,'all_arrays_segments_metrics_exact':True})
    if b>a or fold=='september':
        delta={f:read(OUT/f/'metrics.json')['fan_delta'] for f in FOLDS[:2] if (OUT/f/'metrics.json').exists()}
        mean=.2*float(np.mean(list(delta.values())))
        save(OUT/'selection.json',{'passed':len(delta)==2 and max(delta.values())<=0 and mean<=-.001,
            'deltas':delta,'mean_weighted_delta':mean,'production_eligible':False})
    if fold=='winter': save(OUT/'winter_selection.json',{'passed':b<=a,'fan_delta':b-a,'production_eligible':False,'further_confirmation_not_run':True})
    print(fold,json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['selfcheck','prepare','run','replay'])
    p.add_argument('--fold',choices=FOLDS,default='april');a=p.parse_args()
    if a.mode=='selfcheck': print(json.dumps(selfcheck()))
    elif a.mode=='prepare': prepare()
    else: run(a.fold,a.mode=='replay')
