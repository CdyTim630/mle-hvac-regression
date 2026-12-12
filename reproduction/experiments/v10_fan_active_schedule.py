"""One active-fan Schedule refinement of the accepted confidence distribution.

Pure NumPy histogram fit; existing energy distributions and confidence weights.
Only April/September development. No native models, production or submission.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_conditional_confidence as confidence

parent, math = confidence.parent, confidence.math
OUT = ROOT / 'experiments/results/optimization_v10/fan_active_schedule'
FOLDS = ['april', 'september']
sha, ahash, save, array = parent.sha, parent.ahash, parent.save, parent.array
STRENGTH = 128.


def expand_prior(model):
    old = model['pmf'].reshape(-1, 25, 244)
    result = np.concatenate([np.repeat(old[:, :15], 5, axis=1), old[:, 15:]], axis=1)
    return {'households': model['households'].copy(), 'pmf': result.reshape(-1, 244)}


def fit_tables(fit, original):
    assert np.isfinite(fit[parent.TARGETS].to_numpy(float)).all()
    vocab = original['households']; hi = math.household_index(vocab, fit.household_id.to_numpy())
    assert (hi > 0).all() and np.array_equal(np.unique(fit.household_id), vocab)
    ctx = parent.contexts(fit[parent.COVARIATES])
    c, h, f = [fit[t].to_numpy(float) for t in parent.TARGETS]
    mode, bins, category = math.label_categories(c, h, f)
    active = mode > 0; n = len(vocab) + 1
    index = hi[active] * 75 + ((mode[active] - 1) * 5 + bins[active]) * 5 + ctx[active] // 2
    counts = np.bincount(index * 244 + category[active], minlength=n * 75 * 244).reshape(n, 75, 244)
    model = expand_prior(original); table = model['pmf'].reshape(n, 85, 244)
    use = counts.sum(axis=2) > 0
    # Preserve empty contexts bitwise. The same observations also inform the
    # old table: this is empirical regularization, not independent Bayes data.
    table[:, :75][use] = (counts[use] + STRENGTH * table[:, :75][use]) / (counts[use].sum(axis=1, keepdims=True) + STRENGTH)
    np.testing.assert_array_equal(table[:, 75:], original['pmf'].reshape(n, 25, 244)[:, 15:])
    np.testing.assert_array_equal(table[0], expand_prior(original)['pmf'].reshape(n, 85, 244)[0])
    np.testing.assert_allclose(model['pmf'].sum(axis=1), 1., atol=2e-15, rtol=0)
    assert np.isfinite(model['pmf']).all() and (model['pmf'] >= 0).all()
    return model, counts.sum(axis=2)


def remap_piece(piece, contexts):
    piece = {k: v.copy() for k, v in piece.items()}
    hh, local = np.divmod(piece['table'], 25)
    kind = contexts[piece['row']] // 2
    piece['table'] = hh * 85 + np.where(local < 15, local * 5 + kind, 75 + local - 15)
    return piece


def predict(cov, energy, fan, model, weight):
    assert list(cov.columns) == parent.COVARIATES
    ctx = parent.contexts(cov); hi = math.household_index(model['households'], cov.household_id.to_numpy())
    compiled = math.compiled_tables(model); prediction = np.empty(len(cov)); pieces = []
    for start in range(0, len(cov), parent.BATCH):
        sl = slice(start, start + parent.BATCH)
        piece = math.segments(*[v[sl] for t in ['cooling', 'heating'] for v in energy[t]], hi[sl], ctx[sl])
        piece = remap_piece(piece, ctx[sl])
        prediction[sl] = confidence.weighted_median(compiled, piece, *[fan[k][sl] for k in ['bp', 'bq', 'p', 'q']], weight[sl])
        pieces.append({'start': start, 'rows': len(prediction[sl]), 'segments': len(piece['row']), 'sha256': {k: ahash(v) for k, v in piece.items()}})
    return prediction, pieces


def selfcheck():
    rng = np.random.default_rng(3901); n = 160
    fit = pd.DataFrame({'id': np.arange(n), 'household_id': np.repeat([21, 42], n // 2),
        'Schedule': np.tile(['Home', 'Sleep', 'Away', None], n // 4),
        'timestamp': pd.date_range('2017-04-01', periods=n, freq='30min', tz='UTC'),
        'cooling_energy': rng.choice([0., 2., 7., 17., 27., 30., 60.], n),
        'heating_energy': rng.choice([0., 3., 8., 18., 28., 30., 60.], n),
        'fan_energy': rng.integers(0, 121, n) / 4})
    original = math.fit_tables(fit.household_id, parent.contexts(fit[parent.COVARIATES]), *[fit[t] for t in parent.TARGETS])
    model, counts = fit_tables(fit, original)
    old = original['pmf'].reshape(3, 25, 244); new = model['pmf'].reshape(3, 85, 244)
    expected_prior = expand_prior(original)['pmf'].reshape(3, 85, 244)
    np.testing.assert_array_equal(new[:, :75][counts == 0], expected_prior[:, :75][counts == 0])
    assert counts.sum() == ((fit.cooling_energy > 0) | (fit.heating_energy > 0)).sum()
    # Exhaustive old table / five schedule mapping; idle minute context remains.
    local = np.tile(np.arange(25), 15); hh = np.repeat(np.arange(3), 125)
    kinds = np.tile(np.repeat(np.arange(5), 25), 3); rows = np.arange(len(hh))
    oldpiece = {'row': rows, 'table': hh * 25 + local, 'weight': np.ones(len(rows)), 'lo': np.zeros(len(rows)), 'hi': np.zeros(len(rows))}
    mapped = remap_piece(oldpiece, kinds * 2)
    np.testing.assert_array_equal(expected_prior.reshape(-1, 244)[mapped['table']], old.reshape(-1, 244)[oldpiece['table']])
    # Repeating the old prior does not change the analytic CDF/median model.
    oldcompiled, priorcompiled = math.compiled_tables(original), math.compiled_tables(expand_prior(original))
    for right in [False, True]:
        for value in [0., .25, 5., 10.125, 29.75, 30.]:
            x = np.full(len(rows), value)
            np.testing.assert_array_equal(math.mechanism_cdf(oldcompiled, oldpiece, x, right), math.mechanism_cdf(priorcompiled, mapped, x, right))
    return {'passed': True, 'synthetic_only': True, 'unknown_idle_and_empty_context_exact': True,
        'all_table_schedule_mappings_exact': True, 'expanded_old_prior_left_and_right_CDF_exact': True}


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/tables.npz'))
    files = [Path(__file__), Path(confidence.__file__), Path(parent.__file__), Path(math.__file__),
        ROOT / 'experiments/v9_distribution_pool.py', ROOT / 'experiments/cache/train.pkl',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv',
        ROOT / 'experiments/v10_active_schedule_feasibility.py',
        ROOT / 'experiments/results/optimization_v10/active_schedule_feasibility/description.json']
    for fold in FOLDS:
        files += confidence.paths(fold)
        d = confidence.OUT / fold
        audit = confidence.OUT / f'independent_{fold}_audit.json'
        assert json.loads(audit.read_text())['passed'] and json.loads((d / 'replay.json').read_text())['passed']
        files += [audit, d / 'replay.json', d / 'metrics.json', d / 'input_manifest.json', d / 'fit_support.json', d / 'segments.json']
        files += [d / f'{k}.npy' for k in ['ids', 'query_support', 'query_weight', 'baseline', 'candidate', 'raw_candidate']]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Active fan conditional policy may depend on Schedule beyond household, mode and coarse energy bin. Fit-only AprJun/JulSep differences motivate this; no validation gain assumed.',
        'candidate': 'Only active histogram: counts[HH,mode,bin,ScheduleKind] +128*oldHHmodebinPMF, divided by count+128. Five fixed kinds Home/Sleep/Away/custom/missing; no new active parity split. Same244atom/residual categories. Empty contexts, unknownHH and idle PMFs unchanged exactly.',
        'regularization_limit': 'The old PMF also uses these fitting observations. This is empirical smoothing, not an independent-prior posterior. No per-household or per-bin selection.',
        'unchanged': 'C/H p and three quantiles, all energy coupling/integration, S10CDF and n-based w=.5*n/(n+672), quarter rounding, other3targets. Only histogram changes.',
        'fit_scope': 'Strict Jan-before-query-month joint-finite C/H/F, source IDs/labels/contexts must match existing accepted confidence contract. Query only id/HH/Schedule/timestamp; no held targets.',
        'folds': FOLDS, 'primary_control': 'Accepted confidence S11; official1.61065 known before this source. S10 comparisons are diagnostic only.',
        'gates': {'each_fan_delta_vs_confidence_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'April worsening stops before September. No alternative prior/count/weight/context rescue. Passing requires replay and independent audit before a separately frozen confirmation.',
        'confirmation_if_pass': {'winter_delta_vs_confidence_le': 0., 'forward_months': [3, 5, 7, 8], 'forward_improved_ge': 3, 'forward_mean_lt': 0., 'each_forward_delta_le': .01, 'samewinter_Q1_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
        'no_native_model_training': True, 'production_eligible': False,
        'limitations': 'Repeated months and new hypothesis after S11 are adaptive evidence. Within-fit schedule association can reflect omitted temperature/time/energy-bin variation.',
        'selfcheck': selfcheck(), 'versions': {'numpy': np.__version__, 'pandas': pd.__version__},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['versions'] == {'numpy': np.__version__, 'pandas': pd.__version__}
    for path, digest in plan['source_sha256'].items(): assert sha(ROOT / path) == digest, path
    if fold == 'september': assert json.loads((OUT / 'april/metrics.json').read_text())['overall']['fan_delta_vs_confidence'] <= 0
    d = OUT / fold; source = parent.OUT / fold; control = confidence.OUT / fold
    if replay:
        assert (d / 'metrics.json').exists() and (d / 'tables.npz').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fit = confidence.fit_rows(raw, fold); vm = raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    np.testing.assert_array_equal(fit.id.to_numpy(), np.load(source / 'observed_fit_ids.npy'))
    np.testing.assert_array_equal(fit[parent.TARGETS].to_numpy(), np.load(source / 'observed_fit_C_H_F.npy'))
    counts, support, weight = confidence.support_weights(fit, cov)
    for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight)]:
        np.testing.assert_array_equal(values, np.load(control / f'{name}.npy')); array(d / f'{name}.npy', values)
    with np.load(source / 'tables.npz') as z: original = {k: z[k] for k in z.files}
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fit_ids_sha256': ahash(fit.id.to_numpy()),
        'fit_labels_sha256': ahash(fit[parent.TARGETS].to_numpy()), 'fit_context_sha256': ahash(parent.contexts(fit[parent.COVARIATES])),
        'fit_households_sha256': ahash(fit.household_id.to_numpy()), 'original_tables_sha256': sha(source / 'tables.npz')}
    if replay:
        def forbidden(*a, **k): raise AssertionError('Replay cannot fit histograms')
        globals()['fit_tables'] = forbidden; math.fit_tables = forbidden
        meta = json.loads((d / 'tables_manifest.json').read_text()); assert meta['contract'] == contract and meta['tables_sha256'] == sha(d / 'tables.npz')
        assert meta['context_counts_sha256'] == sha(d / 'context_counts.npy')
        with np.load(d / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    else:
        assert not (d / 'tables.npz').exists()
        model, context_counts = fit_tables(fit, original)
        np.savez(d / 'tables.npz', **model); np.save(d / 'context_counts.npy', context_counts)
        save(d / 'tables_manifest.json', {'contract': contract, 'tables_sha256': sha(d / 'tables.npz'), 'context_counts_sha256': sha(d / 'context_counts.npy')})
    energy = {t: tuple(np.load(source / f'{t}_{k}.npy') for k in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(p) for k, p in parent.fan_sources()[fold].items()}; fan['p'] = np.load(confidence.parity_dir(fold) / 'probability.npy')
    for name in ['ids', 'base_ids']:
        if name in fan: np.testing.assert_array_equal(ids, fan[name])
    previous_raw, oldpieces = confidence.predict(cov, energy, fan, original, weight)
    np.testing.assert_array_equal(previous_raw, np.load(control / 'raw_candidate.npy'))
    assert oldpieces == json.loads((control / 'segments.json').read_text())
    previous = np.rint(previous_raw * 4) / 4; np.testing.assert_array_equal(previous, np.load(control / 'candidate.npy'))
    candidate_raw, pieces = predict(cov, energy, fan, model, weight); candidate = np.rint(candidate_raw * 4) / 4
    np.testing.assert_array_equal(candidate_raw[support == 0], previous_raw[support == 0])
    for name, values in [('raw_candidate', candidate_raw), ('candidate', candidate), ('confidence', previous)]: array(d / f'{name}.npy', values)
    save(d / 'segments.json', pieces)
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); temperature = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
    observed = np.isfinite(y); baseline = np.load(control / 'baseline.npy')
    masks = {'overall': observed, 'cold_lt50': observed & (temperature < 50), 'extreme_le30': observed & (temperature <= 30), 'unseen': observed & (support == 0)}
    report = {}
    for name, use in masks.items():
        if not use.any(): continue
        a, b, c = [float(np.abs(y[use] - v[use]).mean()) for v in [baseline, previous, candidate]]
        report[name] = {'rows': int(use.sum()), 'S10_mae': a, 'confidence_mae': b, 'candidate_mae': c, 'fan_delta_vs_confidence': c - b, 'fan_delta_vs_S10': c - a}
    save(d / 'metrics.json', report)
    complete = [f for f in FOLDS if (OUT / f / 'metrics.json').exists()]
    deltas = {f: json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_confidence'] for f in complete}
    if max(deltas.values()) > 0 or len(complete) == 2:
        mean = .2 * float(np.mean(list(deltas.values())))
        save(OUT / 'selection.json', {'passed': len(complete) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
            'completed_folds': complete, 'fan_deltas_vs_confidence': deltas, 'mean_weighted_delta': mean, 'production_eligible': False})
    if replay: save(d / 'replay.json', {'passed': True, 'histogram_fits_forbidden': True, 'all_arrays_metrics_exact': True})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run', 'selfcheck'])
    p.add_argument('--fold', choices=FOLDS, default='april'); p.add_argument('--replay', action='store_true'); args = p.parse_args()
    if args.mode == 'prepare': prepare()
    elif args.mode == 'selfcheck': print(json.dumps(selfcheck()), flush=True)
    else: run(args.fold, args.replay)
