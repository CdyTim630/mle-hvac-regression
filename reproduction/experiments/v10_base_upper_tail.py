"""Isolated learned q.7/q.9 for S09's base fan conditional upper tail.

All occurrence probabilities, original lower quantiles and four-state heads stay
fixed. New upper heads are projected upward, never sorted into the lower knots.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v9_distribution_pool as legacy

OUT = ROOT / 'experiments/results/optimization_v10/base_upper_tail'
POOL = legacy.OUT
FOLDS = {'april': 4, 'september': 9, 'winter': 2, 'march': 3, 'may': 5, 'july': 7, 'august': 8}
FORWARD = ['march', 'may', 'july', 'august']
NEW_LEVELS = [.7, .9]
ROUNDS = 1200


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def ahash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists(): assert path.read_text() == text, f'Immutable artifact changed: {path}'
    else: path.write_text(text)


def array(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): np.testing.assert_array_equal(np.load(path), a)
    else: np.save(path, a)


def projected_base(bq, new_upper):
    lower = np.sort(np.clip(bq, 0., 30.), axis=1)
    q7 = np.maximum(lower[:, 2], np.clip(new_upper[:, 0], 0., 30.))
    q9 = np.maximum(q7, np.clip(new_upper[:, 1], 0., 30.))
    result = np.column_stack([lower, q7, q9])
    np.testing.assert_array_equal(result[:, :3], lower)
    assert (np.diff(result, axis=1) >= 0).all()
    return result


def curve_cdf(q, levels, values, right=True):
    """CDF of already monotone quantile knots; no sorting of these knots."""
    assert np.isfinite(q).all() and ((q >= 0) & (q <= 30)).all() and (np.diff(q, axis=1) >= 0).all()
    knots = np.column_stack([np.zeros(len(q)), q, np.full(len(q), 30.)])
    alpha = np.array([0., *levels, 1.])
    lower = ((values[:, :, None] >= knots[:, None]) if right else (values[:, :, None] > knots[:, None])).sum(axis=2) - 1
    lower = lower.clip(0, knots.shape[1] - 2); row = np.arange(len(q))[:, None]
    lo, hi = knots[row, lower], knots[row, lower + 1]
    part = np.divide(values - lo, hi - lo, out=np.zeros_like(values), where=hi > lo)
    result = alpha[lower] + part.clip(0, 1) * (alpha[lower + 1] - alpha[lower])
    result = np.where(values >= 30 if right else values > 30, 1., result)
    return np.where(values < 0 if right else values <= 0, 0., result)


def pooled(bp, bq, p, q, upper, enable_upper=True):
    # The disabled path is only an oracle; the sole candidate always enables it.
    if not enable_upper: return legacy.pooled_median(bp, bq, p, q)
    result = np.empty(len(bp))
    for start in range(0, len(bp), 20000):
        sl = slice(start, start + 20000); pb, pm = bp[sl], p[sl]
        qb = projected_base(bq[sl], upper[sl]); qm = np.sort(np.clip(q[sl], 0., 30.), axis=1); n = len(pb)
        knots = np.sort(np.column_stack([np.zeros(n), qb, qm, np.full(n, 5.), np.full(n, 30.)]), axis=1)
        def cdf(right):
            indicator = (lambda k: knots >= k) if right else (lambda k: knots > k)
            base = (1 - pb[:, None]) * indicator(0) + pb[:, None] * curve_cdf(qb, [.1, .3, .5, .7, .9], knots, right)
            four = pm[:, 0, None] * indicator(0) + pm[:, 1, None] * indicator(5) + pm[:, 2, None] * curve_cdf(qm, [.1, .3, .5, .7, .9], knots, right) + pm[:, 3, None] * indicator(30)
            return .25 * base + .75 * four
        after, before = cdf(True), cdf(False); assert (after[:, -1] >= .5).all()
        ix = np.argmax(after >= .5, axis=1); rows = np.arange(n); prev = np.maximum(ix - 1, 0)
        value, upper_left = knots[rows, ix], before[rows, ix]
        lo, lower_right = knots[rows, prev], after[rows, prev]
        between = (ix > 0) & (upper_left >= .5) & (upper_left > lower_right)
        fraction = np.divide(.5 - lower_right, upper_left - lower_right, out=np.zeros(n), where=upper_left > lower_right).clip(0, 1)
        result[sl] = np.where(between, lo + fraction * (value - lo), value)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 30)).all()
    return result


def interval_cdf(q, levels, value):
    """Independent oracle: integrate the uniform quantile coordinate intervals."""
    knots = np.column_stack([np.zeros(len(q)), q, np.full(len(q), 30.)]); alpha = np.array([0., *levels, 1.])
    result = np.zeros(len(q))
    for j, mass in enumerate(np.diff(alpha)):
        lo, hi = knots[:, j], knots[:, j + 1]; width = hi - lo
        fraction = np.divide(value - lo, width, out=np.zeros(len(q)), where=width > 0).clip(0, 1)
        fraction = np.where(width == 0, value >= lo, fraction)
        result += mass * fraction
    return result


def checks():
    rng = np.random.default_rng(20261015); n = 1200
    bp = rng.uniform(0, 1, n); p = rng.dirichlet(np.ones(4), n)
    bq = rng.uniform(-2, 32, (n, 3)); q = rng.uniform(-2, 32, (n, 5)); upper = rng.uniform(-2, 32, (n, 2))
    old = np.sort(np.clip(bq, 0, 30), axis=1); new = projected_base(bq, upper)
    # The original quantile function for all u<=.5 is unchanged, including q.5.
    for i in range(n):
        u = np.linspace(0, .5, 21)
        np.testing.assert_array_equal(np.interp(u, [0, .1, .3, .5, 1], np.r_[0, old[i], 30]),
                                      np.interp(u, [0, .1, .3, .5, .7, .9, 1], np.r_[0, new[i], 30]))
    values = old[:, 2, None] - np.array([1e-5, .1, 1, 10, 40])[None]
    for side in [True, False]: np.testing.assert_array_equal(curve_cdf(old, [.1, .3, .5], values, side), curve_cdf(new, [.1, .3, .5, .7, .9], values, side))
    original = legacy.pooled_median(bp, bq, p, q)
    np.testing.assert_array_equal(pooled(bp, bq, p, q, upper, False), original)
    straight = old[:, 2, None] + (30 - old[:, 2, None]) * np.array([.4, .8])[None]
    linear_recovery = pooled(bp, bq, p, q, straight)
    np.testing.assert_allclose(linear_recovery, original, atol=2e-12, rtol=0)
    qm = np.sort(np.clip(q, 0, 30), axis=1); low = np.zeros(n); high = np.full(n, 30.)
    for _ in range(60):
        value = (low + high) / 2
        base = 1 - bp + bp * interval_cdf(new, [.1, .3, .5, .7, .9], value)
        four = p[:, 0] + p[:, 1] * (value >= 5) + p[:, 2] * interval_cdf(qm, [.1, .3, .5, .7, .9], value) + p[:, 3] * (value >= 30)
        above = .25 * base + .75 * four >= .5
        high = np.where(above, value, high); low = np.where(above, low, value)
    actual = pooled(bp, bq, p, q, upper); np.testing.assert_allclose(actual, high, atol=2e-12, rtol=0)
    atoms = np.array([[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 0, 1.]])
    np.testing.assert_array_equal(pooled(np.ones(3), np.full((3, 3), 10.), atoms, np.full((3, 5), 10.), np.full((3, 2), 20.)), [0., 5., 30.])
    return {'lower_positive_quantile_function_u_le_half_exact': True, 'CDF_strictly_below_old_q50_exact_both_sides': True,
        'disabled_tail_S09_bitwise_exact': True, 'old_straight_tail_recovered_max_difference': float(np.max(abs(linear_recovery - original))),
        'independent_integrated_quantile_CDF_bisection_cases': n, 'oracle_max_difference': float(np.max(abs(actual - high))),
        'zero_five_thirty_atoms_exact': True, 'q50_right_CDF_may_increase_when_new_tail_is_flat_at_q50': True}


def sources():
    paths = {}
    for f in ['april', 'september']:
        base = ROOT / 'experiments/results/hurdle/base'; four = legacy.OLD / 'development' / f
        paths[f] = {'ids': four / 'ids.npy', 'base_ids': base / f'{f}_id.npy', 'bp': base / f'{f}_fan_energy_probability.npy', 'bq': base / f'{f}_fan_energy_quantiles.npy',
                    'p': four / 'probability.npy', 'q': four / 'quantiles.npy', 'baseline': POOL / 'development' / f / 'cdf75.npy'}
    previous = json.loads((POOL / 'confirmation/plan.json').read_text())['paths']
    for f in [*FOLDS.keys()][2:] + ['Q1']:
        d = previous[f]
        paths[f] = {name: ROOT / d[key] for name, key in [('ids', 'ids'), ('bp', 'base_probability'), ('bq', 'base_quantiles'), ('p', 'probability'), ('q', 'quantiles')]}
        if 'base_ids' in d: paths[f]['base_ids'] = ROOT / d['base_ids']
        paths[f]['baseline'] = POOL / 'confirmation' / f / 'candidate.npy'
    return paths


def prepare():
    recipe = json.loads((ROOT / 'experiments/recipes/frozen_v4.json').read_text())
    spec = recipe['components']['fan_energy__hurdle_base']; assert len(spec['features']) == 58 and spec['levels'] == [.1, .3, .5]
    paths = sources(); files = [Path(__file__), ROOT / 'experiments/v9_distribution_pool.py', ROOT / 'experiments/v7_fan_four_mass.py', ROOT / 'experiments/hurdle.py',
        ROOT / 'experiments/recipes/frozen_v4.json', POOL / 'plan.json', POOL / 'confirmation/plan.json', POOL / 'confirmation/acceptance.json',
        ROOT / 'experiments/results/optimization_v10/base_tail_feasibility/diagnostic.json',
        ROOT / 'experiments/cache/train.pkl', ROOT / 'experiments/cache/train_features.pkl']
    files += [v for item in paths.values() for v in item.values()]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'hypothesis': 'Learning the base conditional q.7/q.9 improves the accepted25/75 pooled fan CDF beyond its unlearned q.5-to30 linear tail.',
        'candidate_count': 1, 'positive_fit_cohort': 'All finite fan>0 fit labels, including30; no validation targets enter head fitting.',
        'new_head_levels': NEW_LEVELS, 'new_head_rounds': ROUNDS, 'features': spec['features'], 'categorical_features': spec['categorical_features'],
        'parameters': dict(spec['parameters'], objective='quantile', num_threads=3), 'early_stopping': False,
        'projection': 'Keep sorted clipped original3 lower knots exactly. q7=max(effective_oldq5,clip(newq7,0,30)); q9=max(q7,clip(newq9,0,30)). Never sort new heads into old lower knots.',
        'unchanged': 'Original base p/lower3q, four-state p/all5q,25/75 distribution weights, other3targets, cap30 and nearest.25 finalization.',
        'baseline': 'Complete accepted S09 same-fold pooled-CDF final fan, not v7 median blend.',
        'old_base_counts_note': 'Preserve all existing per-fold choices. Original April307/434/471/1000; September+forward549/426/990/999; historical winter keeps original April-count base. No old-head refit or count substitution.',
        'development': ['april', 'september'], 'development_gates': {'each_fan_delta_le': 0., 'mean_weighted_delta_le': -.001},
        'confirmation_order': ['winter', *FORWARD], 'winter_fit': 'April-September, evaluateFebruary retrospectively; no winter tuning',
        'confirmation_gates': {'winter_delta_le': 0., 'forward_improved_ge': 3, 'forward_mean_weighted_delta_lt': 0., 'each_forward_delta_le': .01},
        'Q1': {'same_winter_upper_models': True, 'quarter_delta_lt': 0., 'each_month_delta_le': .01, 'exact_February_upper_and_final_prediction_recovery': True},
        'failure_policy': 'Both development folds; only if passed winter first. Winter failure stops4forward. Only if5foldpass scoreQ1 using existing winter models; no weight/round/projection rescue.',
        'exposure': 'S09 test effective-upper-tail exposure10.7434%, nonatom6.9948%; prediction-only exposure is not accuracy gain or guarantee of Public<1.55.',
        'validation_limit': 'Repeated developmental/seasonal folds; winter/Q1 retrospective, not pristine external validation.',
        'paths': {f: {k: str(v.relative_to(ROOT)) for k, v in item.items()} for f, item in paths.items()},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}, 'oracle_checks': checks()}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print(json.dumps({'prepared': True, 'plan_sha256': sha(OUT / 'plan.json'), 'oracle_checks': plan['oracle_checks']}), flush=True)


def train_heads(fit, ids, x, xv, plan, directory, replay):
    directory.mkdir(parents=True, exist_ok=True); positive = fit.fan_energy.gt(0).to_numpy()
    predictions = []; y = fit.loc[positive, 'fan_energy'].to_numpy()
    for alpha in NEW_LEVELS:
        path = directory / f'q{alpha}.txt'; meta = directory / f'q{alpha}_manifest.json'
        contract = {'plan_sha256': sha(OUT / 'plan.json'), 'alpha': alpha, 'rounds': ROUNDS,
            'parameters': dict(plan['parameters'], alpha=alpha), 'features': plan['features'],
            'positive_fit_ids_hash': ahash(fit.loc[positive, 'id'].to_numpy()), 'positive_fit_label_hash': ahash(y),
            'positive_fit_rows': int(positive.sum()), 'validation_ids_hash': ahash(ids)}
        if meta.exists():
            saved = json.loads(meta.read_text()); assert saved['contract'] == contract and sha(path) == saved['model_sha256']
            model = lgb.Booster(model_file=str(path))
        else:
            assert not replay and not path.exists()
            ds = lgb.Dataset(x.loc[positive], label=y, categorical_feature=plan['categorical_features']); started = time.monotonic()
            print(f'FIT {directory.parent.name} base q{alpha} positive={len(y)} rounds={ROUNDS}', flush=True)
            model = lgb.train(contract['parameters'], ds, num_boost_round=ROUNDS); model.save_model(str(path))
            save(meta, {'contract': contract, 'model_sha256': sha(path), 'fit_seconds': time.monotonic() - started})
            del ds
        assert model.num_trees() == ROUNDS and model.feature_name() == plan['features'] and float(model.params['alpha']) == alpha
        predictions.append(model.predict(xv, num_threads=3)); del model
    return np.column_stack(predictions)


def score(raw, base, candidate):
    y = raw.fan_energy.to_numpy(float); observed = np.isfinite(y)
    masks = {'overall': observed, 'cold_lt50': observed & raw.Outdoor_Temperature.lt(50).to_numpy(),
        'truth_zero': y == 0, 'truth_five': y == 5, 'truth_thirty': y == 30, 'truth_other': (y > 0) & (y < 30) & (y != 5)}
    reports = {}
    for name, take in masks.items():
        if not take.any(): continue
        a, b = [float(np.mean(abs(y[take] - p[take]))) for p in [base, candidate]]
        reports[name] = {'rows': int(take.sum()), 'baseline_mae': a, 'candidate_mae': b, 'fan_delta': b - a, 'weighted_delta': .2 * (b - a)}
    return reports


def run(fold, replay=False):
    plan = json.loads((OUT / 'plan.json').read_text())
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT / name) == digest, name
    if fold not in plan['development']:
        assert json.loads((OUT / 'selection.json').read_text())['passed']
        if fold != 'winter': assert json.loads((OUT / 'winter/metrics.json').read_text())['scores']['overall']['fan_delta'] <= 0
    if fold == 'Q1': assert json.loads((OUT / 'seasonal_selection.json').read_text())['passed']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')[['id', 'timestamp', 'household_id', 'Outdoor_Temperature', 'fan_energy']]
    x = pd.read_pickle(ROOT / 'experiments/cache/train_features.pkl'); assert x.index.equals(raw.index) and list(x.columns) == plan['features']
    month = FOLDS.get(fold)
    fm = raw.timestamp.dt.month.ge(4) if fold in ['winter', 'Q1'] else raw.timestamp.dt.month.lt(month)
    vm = raw.timestamp.dt.month.le(3) if fold == 'Q1' else raw.timestamp.dt.month.eq(month)
    ids = raw.loc[vm, 'id'].to_numpy(); fit = raw.loc[fm, ['id', 'fan_energy']].reset_index(drop=True)
    xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
    saved = {n: np.load(ROOT / path) for n, path in plan['paths'][fold].items()}; np.testing.assert_array_equal(ids, saved['ids'])
    if 'base_ids' in saved: np.testing.assert_array_equal(ids, saved['base_ids'])
    bp, bq, p, q = [saved[k] for k in ['bp', 'bq', 'p', 'q']]
    base = np.rint(legacy.pooled_median(bp, bq, p, q) * 4) / 4; np.testing.assert_array_equal(base, saved['baseline'])
    folder = OUT / fold; folder.mkdir(exist_ok=True, parents=True)
    if fold == 'Q1':
        upper = np.column_stack([lgb.Booster(model_file=str(OUT / 'winter/models' / f'q{a}.txt')).predict(xv, num_threads=3) for a in NEW_LEVELS])
        feb = raw.loc[vm, 'timestamp'].dt.month.eq(2).to_numpy(); np.testing.assert_array_equal(upper[feb], np.load(OUT / 'winter/new_upper.npy'))
    else: upper = train_heads(fit, ids, xx, xv, plan, folder / 'models', replay)
    projected = projected_base(bq, upper)
    raw_candidate = pooled(bp, bq, p, q, upper); candidate = np.rint(raw_candidate * 4) / 4
    if fold == 'Q1': np.testing.assert_array_equal(candidate[feb], np.load(OUT / 'winter/candidate.npy'))
    for name, value in [('ids', ids), ('positive_fit_ids', fit.loc[fit.fan_energy.gt(0), 'id'].to_numpy()),
                        ('positive_fit_labels', fit.loc[fit.fan_energy.gt(0), 'fan_energy'].to_numpy()),
                        ('base_probability', bp), ('base_lower_quantiles', bq), ('four_probability', p), ('four_quantiles', q),
                        ('new_upper', upper), ('projected_base_quantiles', projected), ('baseline', base), ('raw_candidate', raw_candidate), ('candidate', candidate)]: array(folder / f'{name}.npy', value)
    valid = raw.loc[vm].reset_index(drop=True)  # Targets first enter scoring after complete predictions.
    report = {'scores': score(valid, base, candidate), 'plan_sha256': sha(OUT / 'plan.json'),
              'changed_rows': int((candidate != base).sum()), 'q7_projected_up_rows': int((projected[:, 3] > np.clip(upper[:, 0], 0, 30)).sum()),
              'q9_projected_up_rows': int((projected[:, 4] > np.clip(upper[:, 1], 0, 30)).sum()), 'old_effective_lower3_exact': True,
              'other_probabilities_quantiles_and_targets_unchanged': True}
    if fold == 'Q1': report['months'] = {str(m): score(valid.loc[valid.timestamp.dt.month.eq(m)], base[valid.timestamp.dt.month.eq(m)], candidate[valid.timestamp.dt.month.eq(m)]) for m in [1, 2, 3]}
    save(folder / 'metrics.json', report)
    save(folder / 'manifest.json', {'plan_sha256': sha(OUT / 'plan.json'), 'fit_ids_hash': ahash(fit.id.to_numpy()), 'fit_fan_label_hash': ahash(fit.fan_energy.to_numpy()),
        'validation_ids_hash': ahash(ids), 'model_files_sha256': {str(a): sha(OUT / ('winter' if fold == 'Q1' else fold) / 'models' / f'q{a}.txt') for a in NEW_LEVELS},
        'new_head_rounds': ROUNDS, 'training_targets_passed_to_features': False, 'validation_targets_passed_to_fit': False})
    print(fold, json.dumps(report['scores']['overall']), flush=True)
    if all((OUT / f / 'metrics.json').exists() for f in plan['development']):
        ds = {f: json.loads((OUT / f / 'metrics.json').read_text())['scores']['overall']['fan_delta'] for f in plan['development']}; mean = .2 * float(np.mean(list(ds.values())))
        save(OUT / 'selection.json', {'passed': all(d <= 0 for d in ds.values()) and mean <= -.001, 'deltas': ds, 'mean_weighted_delta': mean, 'plan_sha256': sha(OUT / 'plan.json')})
    if fold == 'winter' and report['scores']['overall']['fan_delta'] > 0:
        save(OUT / 'seasonal_selection.json', {'passed': False, 'reason': 'Winter necessary gate failed; no forward/Q1', 'production_eligible': False})
    if all((OUT / f / 'metrics.json').exists() for f in ['winter', *FORWARD]):
        ds = {f: json.loads((OUT / f / 'metrics.json').read_text())['scores']['overall']['fan_delta'] for f in ['winter', *FORWARD]}
        dd = [ds[f] for f in FORWARD]
        save(OUT / 'seasonal_selection.json', {'passed': bool(ds['winter'] <= 0 and sum(d < 0 for d in dd) >= 3 and np.mean(dd) < 0 and max(dd) <= .01),
             'deltas': ds, 'forward_mean_weighted_delta': .2 * float(np.mean(dd))})
    if fold == 'Q1':
        passed = report['scores']['overall']['fan_delta'] < 0 and all(v['overall']['fan_delta'] <= .01 for v in report['months'].values())
        save(OUT / 'acceptance.json', {'production_eligible': bool(passed), 'Q1_passed': bool(passed), 'same_winter_models': True, 'February_replay_exact': True, 'plan_sha256': sha(OUT / 'plan.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run', 'checks'])
    parser.add_argument('--fold', choices=[*FOLDS, 'Q1'], default='april'); parser.add_argument('--predict-only', action='store_true'); args = parser.parse_args()
    if args.mode == 'prepare': prepare()
    elif args.mode == 'checks': print(json.dumps(checks()))
    else:
        if args.predict_only:
            def forbidden(*a, **k): raise AssertionError('LightGBM fit forbidden during saved-model replay')
            lgb.train = forbidden
        run(args.fold, replay=args.predict_only)
