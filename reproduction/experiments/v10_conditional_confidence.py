"""One adaptive, fit-support-weighted conditional fan CDF; existing parents only.

No fitting, no new energy models, no production path. Initial April/September,
winter and March gates only; a passing result requires a new confirmation plan.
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
from experiments import v10_fan_conditional as parent

math = parent.math
OUT = ROOT / 'experiments/results/optimization_v10/conditional_confidence'
PAR = ROOT / 'experiments/results/optimization_v10/fan_half_hour'
DIAG = ROOT / 'experiments/results/optimization_v10/conditional_support_diagnostic'
DEVELOPMENT = ['april', 'september']
FOLDS = [*DEVELOPMENT, 'winter', 'march']
SUPPORT_PRIOR = 672.
sha, save, array, ahash = parent.sha, parent.save, parent.array, parent.ahash


def parity_dir(fold):
    return PAR / ('development' if fold in DEVELOPMENT else 'confirmation') / fold


def audit_path(fold):
    return parent.OUT / ('independent_april_september_audit.json' if fold in DEVELOPMENT else f'independent_{fold}_audit.json')


def paths(fold):
    model = parent.OUT / fold
    items = [model / n for n in ['tables.npz', 'tables_manifest.json', 'metrics.json', 'segments.json']]
    items += [model / f'{n}.npy' for n in ['ids', 'candidate', 'raw_candidate', 'cooling_p', 'cooling_q', 'heating_p', 'heating_q', 'observed_fit_ids', 'observed_fit_C_H_F']]
    items += [parity_dir(fold) / f'{n}.npy' for n in ['ids', 'probability', 'candidate']]
    items += [parity_dir(fold) / 'integrity.json', audit_path(fold)]
    items += list(parent.fan_sources()[fold].values())
    return sorted(set(items))


def fit_rows(raw, fold):
    """Apply time scope BEFORE reading labels; future/held labels cannot count."""
    assert fold in FOLDS
    month = pd.to_datetime(raw.timestamp, utc=True).dt.month
    fm = month.between(4, 9) if fold == 'winter' else month.lt(parent.FOLDS[fold])
    fit = raw.loc[fm, parent.COVARIATES + parent.TARGETS].copy()
    good = np.isfinite(fit[parent.TARGETS].to_numpy(float)).all(axis=1)
    return fit.loc[good].reset_index(drop=True)


def support_weights(fit, covariates):
    assert list(covariates.columns) == parent.COVARIATES, 'No query targets permitted'
    assert np.isfinite(fit[parent.TARGETS].to_numpy(float)).all()
    counts = fit.groupby('household_id', sort=True).size()
    n = covariates.household_id.map(counts).fillna(0).to_numpy(np.int64)
    w = .5 * n / (n + SUPPORT_PRIOR)
    assert (n >= 0).all() and np.isfinite(w).all() and ((w >= 0) & (w < .5)).all()
    return counts, n, w


def weighted_median(tables, piece, bp, bq, p, q, weight):
    """Original median algorithm, with only .5/.5 replaced by row weights.

    The zero-weight oracle is the exact accepted S10 inverse implementation,
    including its floating-point convention. Other rows retain original atom
    checks, clipping and 64 bisections.
    """
    n = len(bp)
    weight = np.asarray(weight, float)
    assert weight.shape == (n,) and np.isfinite(weight).all() and ((weight >= 0) & (weight <= .5)).all()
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


def predict(context, energy, fan, model, weight):
    assert list(context.columns) == parent.COVARIATES
    assert weight.shape == (len(context),)
    ctx = parent.contexts(context)
    hi = math.household_index(model['households'], context.household_id.to_numpy())
    tables = math.compiled_tables(model); prediction = np.empty(len(context)); hashes = []
    for first in range(0, len(context), parent.BATCH):
        sl = slice(first, first + parent.BATCH)
        pc, qc = [v[sl] for v in energy['cooling']]; ph, qh = [v[sl] for v in energy['heating']]
        piece = math.segments(pc, qc, ph, qh, hi[sl], ctx[sl])
        prediction[sl] = weighted_median(tables, piece, *[fan[k][sl] for k in ['bp', 'bq', 'p', 'q']], weight[sl])
        hashes.append({'start': first, 'rows': len(prediction[sl]), 'segments': len(piece['row']), 'sha256': {k: ahash(v) for k, v in piece.items()}})
    return prediction, hashes


def selfcheck():
    # Entirely synthetic distributions; no real candidate predictions or scores.
    rng = np.random.default_rng(2911); n = 48
    pmf = rng.dirichlet(np.ones(244), size=50)
    pmf[0] = 0.; pmf[0, 0] = 1.
    model = {'households': np.array([7]), 'pmf': pmf}
    tables = math.compiled_tables(model)
    pc, ph, bp = rng.random((3, n))
    qc, qh = rng.uniform(0, 60, (2, n, 3))
    pc[:3] = [0, 1, 1]; ph[:3] = [0, 0, 1]; qc[1] = 30.; qh[2] = 30.
    hi = rng.integers(0, 2, n); ctx = rng.integers(0, 10, n)
    piece = math.segments(pc, qc, ph, qh, hi, ctx)
    bq = rng.uniform(0, 30, (n, 3)); q = rng.uniform(0, 30, (n, 5)); p = rng.dirichlet(np.ones(4), size=n)
    p[:3] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
    old = math.mixed_median(tables, piece, bp, bq, p, q)
    np.testing.assert_array_equal(weighted_median(tables, piece, bp, bq, p, q, np.full(n, .5)), old)
    base = parent.legacy_functions()['pooled_median'](bp, bq, p, q)
    np.testing.assert_array_equal(weighted_median(tables, piece, bp, bq, p, q, np.zeros(n)), base)
    weight = np.resize(np.array([0., .5 * 48 / 720, .25, .4, .5]), n)
    vector = weighted_median(tables, piece, bp, bq, p, q, weight)
    np.testing.assert_array_equal(vector[weight == 0], base[weight == 0])
    for i in range(n):
        m = piece['row'] == i; one = {k: a[m].copy() for k, a in piece.items()}; one['row'][:] = 0
        actual = weighted_median(tables, one, bp[i:i+1], bq[i:i+1], p[i:i+1], q[i:i+1], weight[i:i+1])
        np.testing.assert_array_equal(actual, vector[i:i+1])
    raw = pd.DataFrame({'id': np.arange(12), 'household_id': [1, 1, 2, 3] * 3,
        'Schedule': ['Home'] * 12, 'timestamp': pd.to_datetime(['2017-01-01'] * 4 + ['2017-04-01'] * 4 + ['2017-09-01'] * 4, utc=True),
        **{t: np.ones(12) for t in parent.TARGETS}})
    for j, target in enumerate(parent.TARGETS): raw.loc[1 + j, target] = np.nan
    cov = raw[parent.COVARIATES].copy(); cov.loc[0, 'household_id'] = 999
    for fold in FOLDS:
        fit = fit_rows(raw, fold); counts, support, w = support_weights(fit, cov)
        scope = raw.timestamp.dt.month.between(4, 9) if fold == 'winter' else raw.timestamp.dt.month.lt(parent.FOLDS[fold])
        poisoned = raw.copy(); poisoned.loc[~scope, parent.TARGETS] = [np.nan, np.inf, -1e30]
        appended = pd.concat([poisoned, poisoned.loc[~scope]], ignore_index=True)
        for modified in [poisoned, appended]:
            c2, s2, w2 = support_weights(fit_rows(modified, fold), cov)
            pd.testing.assert_series_equal(counts, c2)
            np.testing.assert_array_equal(support, s2); np.testing.assert_array_equal(w, w2)
        assert support[0] == 0 and w[0] == 0
    f = fit_rows(raw, 'april'); assert len(f) == 1 and int(f.id.iloc[0]) == 0
    support = np.array([0, 1, 48, 671, 672, 673, 13104], np.int64)
    weight = .5 * support / (support + SUPPORT_PRIOR)
    assert weight[0] == 0 and weight[4] == .25 and np.all(np.diff(weight) > 0) and weight[-1] < .5
    return {'passed': True, 'synthetic_rows': n, 'weight_half_exact_original_median': True,
        'weight_zero_exact_S10_raw_and_rounding': True, 'vector_weight_exact_scalar_rows': True,
        'all_fold_held_label_poison_and_added_held_rows_invariance': True,
        'all_three_fit_label_missingness_excluded': True, 'boundary_counts': support.tolist(), 'boundary_weights': weight.tolist(),
        'real_candidate_predictions_or_scores_computed': False}


def prepare():
    assert not list(OUT.glob('*/metrics.json')), 'Freeze before new real predictions/scores'
    checks = selfcheck(); save(OUT / 'selfcheck.json', checks)
    assert json.loads((PAR / 'confirmation/acceptance.json').read_text())['production_eligible']
    assert json.loads((PAR / 'confirmation/predict_only_audit.json').read_text())['passed']
    assert json.loads((PAR / 'confirmation/independent_audit.json').read_text())['audit_passed']
    files = [Path(__file__), Path(parent.__file__), Path(math.__file__), ROOT / 'experiments/v9_distribution_pool.py',
        ROOT / 'experiments/cache/train.pkl', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv',
        parent.OUT / 'plan.json', parent.POOL / 'confirmation/plan.json', DIAG / 'describe.py', DIAG / 'description.json',
        PAR / 'plan.json', PAR / 'confirmation/plan.json', PAR / 'confirmation/acceptance.json',
        PAR / 'confirmation/predict_only_audit.json', PAR / 'confirmation/independent_audit.json', OUT / 'selfcheck.json']
    for fold in FOLDS:
        proof = json.loads(audit_path(fold).read_text()); assert proof['passed'] and fold in proof['folds']
        files += paths(fold)
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1, 'no_fit': True,
        'candidate': 'w=.5*n/(n+672); w*unchanged mechanism CDF+(1-w)*S10 CDF; median64 plus same atom checks, nearest.25.',
        'support_definition': 'n=jointly finite cooling/heating/fan row count for the query household within the same outer-fit slice. No context-specific count or target magnitude, no test labels.',
        'support_prior_origin': '672=14 days of half-hour rows, the preexisting local-model minimum-support rule. Not selected by an error/threshold sweep.',
        'fallback': 'n=0 uses bitwise exact original S10 raw pooled_median and its nearest.25 result. Otherwise 0<w<.5; no threshold or hard cap.',
        'unchanged': 'Parent histogram hierarchy/shrinkage/tables, energy p/q, anti-rank integration, S10 base/four-state CDF/quantiles. Other three deployed targets unchanged.',
        'adaptive_history': 'Proposed after observing original conditional and conditional+S10 March failures. Parent fixed-prediction diagnostic showed unseen-HH error concentration and test support shift. Both old branches remain rejected. Repeated months are not untouched holdouts.',
        'fit_scope': {'april': 'Jan-Mar', 'september': 'Jan-Aug', 'winter': 'Apr-Sep only; no Q1 labels', 'march': 'Jan-Feb'},
        'order': FOLDS, 'development_gate': {'each_fan_delta_vs_S10_le': 0., 'mean_weighted_delta_le': -.001},
        'winter_gate': {'fan_delta_vs_S10_le': 0.}, 'march_gate': {'fan_delta_vs_S10_le': .01},
        'failure_policy': 'Both development months run unchanged. Development failure stops. Winter failure stops before March; March failure stops. No alternate weight/support/parent rescue.',
        'passing_initial_gates_is_not_production_acceptance': True,
        'remaining_confirmation': 'Requires a separately frozen extension before any new May/July energy-control fitting; unchanged remaining forward/Q1 conditions must be specified there. This source has no production, test prediction or submission path.',
        'selfcheck': checks, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def score(y, temperature, baseline, candidate, support):
    observed = np.isfinite(y)
    masks = {'overall': observed, 'unseen': observed & (support == 0),
        'seen_lt672': observed & (support > 0) & (support < 672), 'seen_ge672': observed & (support >= 672),
        'cold_lt50': observed & (temperature < 50), 'extreme_le30': observed & (temperature <= 30),
        'truth0': y == 0, 'truth5': y == 5, 'truth30': y == 30}
    report = {}
    for key, m in masks.items():
        if not m.any(): continue
        old = float(np.abs(y[m] - baseline[m]).mean()); new = float(np.abs(y[m] - candidate[m]).mean())
        report[key] = {'rows': int(m.sum()), 'baseline_S10_mae': old, 'candidate_mae': new, 'fan_delta_vs_S10': new - old}
    return report


def update_selection(fold, report):
    if all((OUT / f / 'metrics.json').exists() for f in DEVELOPMENT):
        delta = {f: json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] for f in DEVELOPMENT}
        mean = .2 * float(np.mean(list(delta.values())))
        passed = all(d <= 0 for d in delta.values()) and mean <= -.001
        save(OUT / 'selection.json', {'passed': passed, 'fan_deltas_vs_S10': delta, 'mean_weighted_delta': mean})
        if not passed:
            save(OUT / 'initial_acceptance.json', {'initial_gates_passed': False, 'production_eligible': False, 'reason': 'Development gate failed; no winter/March/remaining confirmation.'})
    if fold in ['winter', 'march']:
        limit = 0. if fold == 'winter' else .01
        if report['overall']['fan_delta_vs_S10'] > limit:
            save(OUT / 'initial_acceptance.json', {'initial_gates_passed': False, 'production_eligible': False, 'reason': f'{fold} necessary gate failed; no later confirmation.'})
        elif fold == 'march':
            save(OUT / 'initial_acceptance.json', {'initial_gates_passed': True, 'production_eligible': False,
                'reason': 'Only initial gates passed. Separate frozen remaining forward/Q1 confirmation is required.'})


def run(fold, replay=False):
    assert fold in FOLDS and 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    def forbidden(*args, **kwargs): raise AssertionError('No model or histogram fitting in this branch')
    math.fit_tables = forbidden; parent.new_control = forbidden
    plan = json.loads((OUT / 'plan.json').read_text())
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    for p, digest in json.loads((parent.OUT / 'plan.json').read_text())['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    if fold not in DEVELOPMENT: assert json.loads((OUT / 'selection.json').read_text())['passed']
    if fold == 'march': assert json.loads((OUT / 'winter/metrics.json').read_text())['overall']['fan_delta_vs_S10'] <= 0
    if replay:
        for name in ['ids', 'query_support', 'query_weight', 'raw_candidate', 'candidate', 'baseline']:
            assert (OUT / fold / f'{name}.npy').exists(), f'Replay requires existing {name}'
        assert (OUT / fold / 'metrics.json').exists()
    for p, digest in json.loads((parity_dir(fold) / 'integrity.json').read_text())['files_sha256'].items(): assert sha(ROOT / p) == digest, p
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fit = fit_rows(raw, fold); vm = raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    counts, support, weight = support_weights(fit, cov)
    d = parent.OUT / fold; meta = json.loads((d / 'tables_manifest.json').read_text())
    expected = {'plan_sha256': sha(parent.OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(fit.id.to_numpy()),
        'observed_fit_C_H_F_hash': ahash(fit[parent.TARGETS].to_numpy()), 'fit_context_hash': ahash(parent.contexts(fit[parent.COVARIATES])),
        'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
    assert meta['contract'] == expected and sha(d / 'tables.npz') == meta['tables_sha256']
    np.testing.assert_array_equal(fit.id.to_numpy(), np.load(d / 'observed_fit_ids.npy'))
    np.testing.assert_array_equal(fit[parent.TARGETS].to_numpy(), np.load(d / 'observed_fit_C_H_F.npy'))
    for p in [d / 'ids.npy', parity_dir(fold) / 'ids.npy']: np.testing.assert_array_equal(ids, np.load(p))
    save(OUT / fold / 'input_manifest.json', {'fit_contract': expected, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths(fold)}})
    save(OUT / fold / 'fit_support.json', {str(k): int(v) for k, v in counts.items()})
    with np.load(d / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    energy = {t: tuple(np.load(d / f'{t}_{s}.npy') for s in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(p) for k, p in parent.fan_sources()[fold].items()}
    for k in ['ids', 'base_ids']:
        if k in fan: np.testing.assert_array_equal(ids, fan[k])
    # First verify the unchanged old parent algorithm/arrays exactly.
    old_raw, old_segments = parent.predict(cov, energy, fan, model)
    np.testing.assert_array_equal(old_raw, np.load(d / 'raw_candidate.npy'))
    np.testing.assert_array_equal(np.rint(old_raw * 4) / 4, np.load(d / 'candidate.npy'))
    assert old_segments == json.loads((d / 'segments.json').read_text())
    fan['p'] = np.load(parity_dir(fold) / 'probability.npy')
    assert fan['p'].shape == (len(ids), 4) and np.isfinite(fan['p']).all() and (fan['p'] >= 0).all()
    np.testing.assert_allclose(fan['p'].sum(axis=1), 1., rtol=0, atol=1e-12)
    baseline_raw = parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']])
    baseline = np.rint(baseline_raw * 4) / 4
    np.testing.assert_array_equal(baseline, np.load(parity_dir(fold) / 'candidate.npy'))
    candidate_raw, pieces = predict(cov, energy, fan, model, weight)
    candidate = np.rint(candidate_raw * 4) / 4
    np.testing.assert_array_equal(candidate_raw[support == 0], baseline_raw[support == 0])
    np.testing.assert_array_equal(candidate[support == 0], baseline[support == 0])
    assert pieces == old_segments
    for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight), ('raw_candidate', candidate_raw), ('candidate', candidate), ('baseline', baseline)]:
        array(OUT / fold / f'{name}.npy', values)
    save(OUT / fold / 'segments.json', pieces)
    # Held labels first used AFTER candidate predictions and provenance are saved.
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); t = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
    report = score(y, t, baseline, candidate, support)
    save(OUT / fold / 'metrics.json', report); update_selection(fold, report)
    if replay:
        save(OUT / fold / 'replay.json', {'passed': True, 'training_forbidden': True,
            'all_arrays_metrics_exact': True, 'no_native_model_library_import': True, 'zero_support_exact_S10': True})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['selfcheck', 'prepare', 'run'])
    p.add_argument('--fold', choices=FOLDS, default='april'); p.add_argument('--replay', action='store_true')
    args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck()), flush=True)
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.replay)
