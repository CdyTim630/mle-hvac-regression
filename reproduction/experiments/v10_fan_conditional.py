"""Frozen conditional fan-CDF transport through predicted cooling/heating marginals.

One .5 mechanism/.5 S09 CDF candidate. Actual held C/H never enter prediction.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(name, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_fan_conditional_math as math

OUT = ROOT / 'experiments/results/optimization_v10/fan_conditional'
FEAS = ROOT / 'experiments/results/optimization_v10/fan_conditional_marginal_feasibility'
POOL = ROOT / 'experiments/results/optimization_v9/distribution_pool'
FOLDS = {'april': 4, 'september': 9, 'winter': 2, 'march': 3, 'may': 5, 'july': 7, 'august': 8}
FORWARD = ['march', 'may', 'july', 'august']
COVARIATES = ['id', 'household_id', 'Schedule', 'timestamp']
TARGETS = ['cooling_energy', 'heating_energy', 'fan_energy']
BATCH = 4096


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def ahash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists(): assert path.read_text() == text, f'Immutable artifact differs: {path}'
    else: path.write_text(text)


def array(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): np.testing.assert_array_equal(np.load(path), value)
    else: np.save(path, value)


def contexts(frame):
    assert list(frame.columns) == COVARIATES, 'Prediction context must exclude all held target columns'
    schedule = frame.Schedule.fillna('')
    kind = schedule.map({'Home': 0, 'Sleep': 1, 'Away': 2, '': 4}).fillna(3).to_numpy(np.int64)
    dates = pd.to_datetime(frame.timestamp, utc=True)
    assert dates.notna().all() and dates.dt.minute.isin([0, 30]).all()
    return kind * 2 + dates.dt.minute.eq(30).to_numpy(np.int64)


def legacy_functions():
    # Exact old pure NumPy functions, without importing unrelated native fit APIs.
    path = ROOT / 'experiments/v9_distribution_pool.py'; tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['quantile_cdf', 'pooled_median']]
    scope = {'np': np}; exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def fan_sources():
    paths = {}
    for f in ['april', 'september']:
        base = ROOT / 'experiments/results/hurdle/base'; four = ROOT / 'experiments/results/optimization_v7/fan_four_mass/development' / f
        paths[f] = {'ids': four / 'ids.npy', 'base_ids': base / f'{f}_id.npy', 'bp': base / f'{f}_fan_energy_probability.npy',
            'bq': base / f'{f}_fan_energy_quantiles.npy', 'p': four / 'probability.npy', 'q': four / 'quantiles.npy',
            'baseline': POOL / 'development' / f / 'cdf75.npy'}
    previous = json.loads((POOL / 'confirmation/plan.json').read_text())['paths']
    for f in ['winter', *FORWARD, 'Q1']:
        d = previous[f]
        paths[f] = {k: ROOT / d[v] for k, v in [('ids', 'ids'), ('bp', 'base_probability'), ('bq', 'base_quantiles'), ('p', 'probability'), ('q', 'quantiles')]}
        if 'base_ids' in d: paths[f]['base_ids'] = ROOT / d['base_ids']
        paths[f]['baseline'] = POOL / 'confirmation' / f / 'candidate.npy'
    return paths


def features(spec):
    cache = ROOT / 'experiments/cache'
    base = pd.read_pickle(cache / 'train_features.pkl'); extra = pd.read_pickle(cache / 'extra_features_train.pkl'); thermal = pd.read_pickle(cache / 'thermal_features_train.pkl')
    assert base.index.equals(extra.index) and base.index.equals(thermal.index)
    return pd.concat([base, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)[spec['features']]


def new_control(raw, fm, vm, spec, directory, replay):
    """Missing same-fold control only; never early stops or reads valid targets."""
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **k): raise AssertionError('LightGBM fit prohibited on replay')
        lgb.train = forbidden
    x = features(spec); assert x.index.equals(raw.index)
    target = spec['target']; predictions = []; directory.mkdir(parents=True, exist_ok=True)
    observed = fm & raw[target].notna(); positive = observed & raw[target].gt(0)
    for head, count in spec['rounds'].items():
        use = observed if head == 'classifier' else positive
        label = raw.loc[use, target].gt(0).to_numpy(int) if head == 'classifier' else raw.loc[use, target].to_numpy(float)
        params = dict(spec['parameters'], num_threads=3, objective='binary' if head == 'classifier' else 'quantile')
        if head != 'classifier': params['alpha'] = float(head)
        path = directory / ('classifier.txt' if head == 'classifier' else f'q{head}.txt'); meta = path.with_suffix('.json')
        contract = {'plan_sha256': sha(OUT / 'plan.json'), 'spec': spec, 'parameters': params, 'requested_rounds': count,
            'fit_ids_hash': ahash(raw.loc[use, 'id'].to_numpy()), 'fit_label_hash': ahash(label), 'validation_ids_hash': ahash(raw.loc[vm, 'id'].to_numpy())}
        if meta.exists():
            old = json.loads(meta.read_text()); assert old['contract'] == contract and sha(path) == old['model_sha256']
            booster = lgb.Booster(model_file=str(path))
        else:
            assert not replay and not path.exists()
            ds = lgb.Dataset(x.loc[use], label=label, categorical_feature=spec['categorical_features'])
            print('FIT fixed control', target, head, count, flush=True)
            booster = lgb.train(params, ds, num_boost_round=count); booster.save_model(str(path))
            save(meta, {'contract': contract, 'model_sha256': sha(path)})
        assert booster.num_trees() == count and booster.feature_name() == spec['features']
        predictions.append(booster.predict(x.loc[vm], num_threads=3)); del booster
    p, q = predictions[0], np.column_stack(predictions[1:])
    for k, v in [('ids', raw.loc[vm, 'id'].to_numpy()), ('p', p), ('q', q)]: array(directory / f'{k}.npy', v)
    return p, q


def energy_predictions(plan, fold, raw, fm, vm, replay):
    values = {}; evidence = {}
    for target in ['cooling', 'heating']:
        spec = plan['energy_specs'][target]
        if fold == 'Q1':
            import lightgbm as lgb
            winter = json.loads((OUT / 'winter/energy_models.json').read_text())[target]
            x = features(spec); pred = []
            for head, count in spec['rounds'].items():
                item = winter[head]; path = ROOT / item['path']; assert sha(path) == item['sha256']
                booster = lgb.Booster(model_file=str(path)); assert booster.num_trees() == count and booster.feature_name() == spec['features']
                pred.append(booster.predict(x.loc[vm], num_threads=3))
            p, q = pred[0], np.column_stack(pred[1:]); evidence[target] = winter
            feb = raw.loc[vm, 'timestamp'].dt.month.eq(2).to_numpy()
            np.testing.assert_array_equal(p[feb], np.load(OUT / 'winter' / f'{target}_p.npy'))
            np.testing.assert_array_equal(q[feb], np.load(OUT / 'winter' / f'{target}_q.npy'))
        elif plan['energy_sources'][fold][target]['available']:
            entries = plan['energy_sources'][fold][target]['files']; ids, p, q = [np.load(ROOT / entries[k]['path']) for k in ['ids', 'p', 'q']]
            np.testing.assert_array_equal(ids, raw.loc[vm, 'id'].to_numpy())
            if fold == 'winter':
                folder = ROOT / 'experiments/results/hurdle/thermal_noannual_cold_transfer/models/cold_transfer'
                evidence[target] = {h: {'path': str((folder / ('heating_energy_classifier.txt' if h == 'classifier' else f'heating_energy_q{h}.txt')).relative_to(ROOT)),
                    'sha256': sha(folder / ('heating_energy_classifier.txt' if h == 'classifier' else f'heating_energy_q{h}.txt'))} for h in spec['rounds']}
        else:
            folder = OUT / fold / 'energy_models' / target
            p, q = new_control(raw, fm, vm, spec, folder, replay)
            evidence[target] = {h: {'path': str((folder / ('classifier.txt' if h == 'classifier' else f'q{h}.txt')).relative_to(ROOT)),
                'sha256': sha(folder / ('classifier.txt' if h == 'classifier' else f'q{h}.txt'))} for h in spec['rounds']}
        assert p.shape == (int(vm.sum()),) and q.shape == (int(vm.sum()), 3)
        values[target] = (p, q)
    return values, evidence


def predict(context, energy, fan, table_model, oracle_disable_mechanism=False):
    assert list(context.columns) == COVARIATES
    if oracle_disable_mechanism:
        # Oracle only, never used as a scored candidate or a tunable weight.
        return legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']]), []
    ctx = contexts(context); hi = math.household_index(table_model['households'], context.household_id.to_numpy())
    tables = math.compiled_tables(table_model); prediction = np.empty(len(context)); hashes = []
    for first in range(0, len(context), BATCH):
        sl = slice(first, first + BATCH)
        pc, qc = [v[sl] for v in energy['cooling']]; ph, qh = [v[sl] for v in energy['heating']]
        piece = math.segments(pc, qc, ph, qh, hi[sl], ctx[sl])
        prediction[sl] = math.mixed_median(tables, piece, *[fan[k][sl] for k in ['bp', 'bq', 'p', 'q']])
        hashes.append({'start': first, 'rows': len(prediction[sl]), 'segments': len(piece['row']), 'sha256': {k: ahash(v) for k, v in piece.items()}})
    return prediction, hashes


def independent_kernel(pmf, table, shift, values, right=True):
    """Dense-u oracle: direct discrete residual counts, no segment integration."""
    out = np.zeros(len(values)); side = 'right' if right else 'left'
    for tid in np.unique(table):
        take = table == tid; prefix = np.r_[0., np.cumsum(pmf[tid, 3:])]
        k = np.searchsorted(math.RESIDUAL, values[take] - shift[take], side=side)
        out[take] = prefix[k]
        for j, atom in enumerate(math.ATOMS): out[take] += pmf[tid, j] * ((values[take] >= atom) if right else (values[take] > atom))
    out[(values < 0) if right else (values <= 0)] = 0.
    out[(values >= 30) if right else (values > 30)] = 1.
    return out


def selfcheck():
    rng = np.random.default_rng(20261015)
    # Mixture masses are unnormalized residual weights, not a second full PMF.
    pmf = np.zeros((4, 244)); pmf[0, [0, 1, 2, 123, 126]] = [.1, .2, .3, .25, .15]
    pmf[1, 126] = 1.; pmf[2, 3] = 1.; pmf[3, 243] = 1.
    tables = math.compiled_tables({'households': np.array([1]), 'pmf': pmf})
    for a, b in [(0., 0.), (6.125, 6.125), (6., 10.), (29., 30.), (0., 1e-12)]:
        v = np.array([-.1, 0., .75, 5., 6.875, 7., 15., 29.9, 30., 31.])
        for right in [True, False]:
            actual = math.kernel_cdf(tables, np.zeros(len(v), int), np.full(len(v), a), np.full(len(v), b), v, right)
            expected = np.zeros(len(v))
            for j, atom in enumerate(math.ATOMS): expected += pmf[0, j] * ((v >= atom) if right else (v > atom))
            for k in [123, 126]:
                r = math.RESIDUAL[k - 3]
                if b == a: term = (v >= a + r) if right else (v > a + r)
                else: term = ((v - a - r) / (b - a)).clip(0, 1)
                expected += pmf[0, k] * term
            expected[(v < 0) if right else (v <= 0)] = 0.; expected[(v >= 30) if right else (v > 30)] = 1.
            np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0)
    for table, shift, atom in [(2, 0., 0.), (3, 1., 30.)]:
        for right, expected in [(False, 0.), (True, 1.)]:
            value = math.kernel_cdf(tables, np.array([table]), np.array([shift]), np.array([shift]), np.array([atom]), right)
            np.testing.assert_array_equal(value, [expected])
    # Arbitrary atom, not only0/5/30: clip(6.125 + .75)=6.875 exactly.
    piece = {'row': np.array([0]), 'table': np.array([1]), 'weight': np.array([1.]), 'lo': np.array([6.125]), 'hi': np.array([6.125])}
    args = [np.ones(1), np.full((1, 3), 6.875), np.array([[0., 0., 1., 0.]]), np.full((1, 5), 6.875)]
    np.testing.assert_array_equal(math.mixed_median(tables, piece, *args), [6.875])
    assert math.mechanism_cdf(tables, piece, np.array([6.875]), False)[0] == 0
    assert math.mechanism_cdf(tables, piece, np.array([6.875]), True)[0] == 1
    # Synthetic hierarchy, missing heating/both support, unknown households.
    n = 600; hh = rng.integers(1, 5, n); ctx = rng.integers(0, 10, n)
    c = rng.choice([0., .25, 3., 5., 15., 30., 60.], n); h = np.zeros(n)
    f = np.minimum(c + rng.choice([0., .75], n), 30.); f[::11] = 5.; f[::13] = 0.; f[::17] = 30.
    model = math.fit_tables(hh, ctx, c, h, f); tab = math.compiled_tables(model)
    unknown = math.household_index(model['households'], np.array([999, 0, 1])); np.testing.assert_array_equal(unknown, [0, 0, 1])
    idle_only = math.fit_tables(hh, ctx, np.zeros(n), np.zeros(n), f)
    active_only = math.fit_tables(hh, ctx, np.ones(n), np.zeros(n), f)
    assert np.isfinite(idle_only['pmf']).all() and np.isfinite(active_only['pmf']).all()
    # Dense inverse-CDF quadrature independently recomputes mode and bins.
    size = 16; pc = rng.random(size); ph = rng.random(size)
    pc[:4] = [0, 1, 0, 1]; ph[:4] = [0, 0, 1, 1]
    qc, qh = rng.uniform(-5, 65, (size, 3)), rng.uniform(-5, 65, (size, 3))
    qc[:4] = [[0, 0, 0], [60, 60, 60], [0, 0, 0], [60, 60, 60]]
    qh[:4] = [[60, 60, 60], [0, 0, 0], [0, 0, 0], [60, 60, 60]]
    hc = np.arange(size) % 5; contexts_ = np.arange(size) % 10
    seg = math.segments(pc, qc, ph, qh, hc, contexts_)
    position = seg['table'] % 25; segmode = np.where(position < 15, position // 5 + 1, 0)
    effective = []
    for probability, quantiles in [(pc, qc), (ph, qh)]:
        zero = np.max(np.where(np.sort(np.clip(quantiles, 0, 60), axis=1) == 0, np.array([.1, .3, .5]), 0), axis=1)
        effective.append(probability * (1 - zero))
    for take, expected in [((segmode == 1) | (segmode == 3), effective[0]),
                           ((segmode == 2) | (segmode == 3), effective[1]),
                           (segmode == 3, np.maximum(effective[0] + effective[1] - 1, 0))]:
        np.testing.assert_allclose(np.bincount(seg['row'], weights=seg['weight'] * take, minlength=size), expected, atol=2e-15, rtol=0)
    dense_n = 65536; u = (np.arange(dense_n) + .5) / dense_n; worst = 0.
    for i in range(size):
        def inverse(p, q, v):
            if p == 0: return np.zeros_like(v)
            alpha = ((v - (1 - p)) / p).clip(0, 1)
            return np.interp(alpha, math.LEVELS, np.r_[0., np.sort(np.clip(q, 0, 60)), 60.])
        cc, ht = inverse(pc[i], qc[i], u), inverse(ph[i], qh[i], 1 - u)
        mode = (cc > 0).astype(int) + 2 * (ht > 0); shift = np.minimum(cc + ht, 30.)
        bins = np.searchsorted([5., 15., 25., 30.], shift, side='right')
        index = hc[i] * 25 + np.where(mode == 0, 15 + contexts_[i], (mode - 1) * 5 + bins)
        use = seg['row'] == i; small = {k: v[use] for k, v in seg.items()}; small['row'] = np.zeros(int(use.sum()), int)
        previous = {True: -1., False: -1.}
        for v in [-.1, 0., 1.3, 5., 7.125, 15., 29.999, 30., 31.]:
            sides = {}
            for right in [True, False]:
                exact = math.mechanism_cdf(tab, small, np.array([v]), right)[0]
                assert exact >= previous[right] - 2e-12; previous[right] = exact; sides[right] = exact
                dense = independent_kernel(tab['pmf'], index, shift, np.full(dense_n, v), right).mean()
                error = abs(exact - dense); worst = max(worst, error)
                assert error <= (2 * int(use.sum()) + 2) / dense_n + 2e-12, (i, v, right, error)
            assert sides[False] <= sides[True] + 2e-12
    # Old S09 implementation independently validates our CDF formula and baseline.
    old = legacy_functions(); m = 200; bp = rng.random(m); bq = rng.uniform(-3, 35, (m, 3)); pp = rng.dirichlet(np.ones(4), m); qq = rng.uniform(-3, 35, (m, 5))
    val = rng.uniform(-1, 31, m)
    for right in [True, False]:
        side = 'right' if right else 'left'; ge = (lambda a: val >= a) if right else (lambda a: val > a)
        base = (1 - bp) * ge(0) + bp * old['quantile_cdf'](bq, [.1, .3, .5], val[:, None], side)[:, 0]
        four = pp[:, 0] * ge(0) + pp[:, 1] * ge(5) + pp[:, 2] * old['quantile_cdf'](qq, [.1, .3, .5, .7, .9], val[:, None], side)[:, 0] + pp[:, 3] * ge(30)
        np.testing.assert_array_equal(math.s09_cdf(bp, bq, pp, qq, val, right), .25 * base + .75 * four)
    cov0 = pd.DataFrame({'id': np.arange(m), 'household_id': np.ones(m, int), 'Schedule': ['Home'] * m,
                        'timestamp': pd.date_range('2017-01-01', periods=m, freq='30min', tz='UTC')})
    disabled, empty = predict(cov0, None, {'bp': bp, 'bq': bq, 'p': pp, 'q': qq}, None, oracle_disable_mechanism=True)
    np.testing.assert_array_equal(disabled, old['pooled_median'](bp, bq, pp, qq)); assert not empty
    # Narrow API refuses accidental held targets; missing/custom Schedule fixed.
    cov = pd.DataFrame({'id': [1, 2, 3], 'household_id': [1, 999, 2], 'Schedule': [None, 'new_custom', 'Home'],
                        'timestamp': pd.to_datetime(['2017-01-01 00:00Z', '2017-01-01 00:30Z', '2017-01-01 01:00Z'])})
    np.testing.assert_array_equal(contexts(cov), [8, 7, 0])
    try: contexts(cov.assign(cooling_energy=99))
    except AssertionError: pass
    else: raise AssertionError('Held target input was accepted')
    return {'synthetic_only': True, 'clipped_support_left0_right30_exact': True, 'residual_mass_not_renormalized': True,
        'arbitrary_flat_residual_atom_6_875_exact': True, 'p_zero_one_q_allzero_allsixty_missing_modes_unknown_households_passed': True,
        'dense_inverse_oracle_samples_per_case': dense_n, 'dense_inverse_oracle_cases': size,
        'dense_inverse_oracle_max_CDF_difference': worst, 'dense_bound': '(2*segments+2)/65536+2e-12',
        'S09_CDF_bitwise_matches_frozen_original': True, 'disable_mechanism_oracle_exact_S09': True,
        'effective_positive_marginals_minimum_overlap_preserved': True, 'CDF_monotonicity_left_right_order': True,
        'held_energy_columns_rejected_by_context_API': True}


def prepare():
    assert not list(OUT.glob('*/metrics.json')), 'Freeze before actual candidate scores'
    check = selfcheck(); inventory = json.loads((FEAS / 'inputs.json').read_text())
    recipe = json.loads((ROOT / 'experiments/recipes/frozen_v4.json').read_text())
    specs = {t: recipe['components'][f'{t}_energy__hurdle_' + ('thermal' if t == 'cooling' else 'thermal_noannual')] for t in ['cooling', 'heating']}
    fan = fan_sources(); all_files = [Path(__file__), Path(math.__file__), FEAS / 'README.md', FEAS / 'inputs.json', FEAS / 'effective_zero.json',
        FEAS / 'inspect_sources.py', FEAS / 'inspect_effective_zero.py', ROOT / 'experiments/recipes/frozen_v4.json', ROOT / 'experiments/v9_distribution_pool.py',
        POOL / 'plan.json', POOL / 'confirmation/plan.json', POOL / 'confirmation/acceptance.json']
    all_files += [OUT / 'synthetic_benchmark.json']
    all_files += [ROOT / 'experiments/cache' / f for f in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    all_files += [v for item in fan.values() for v in item.values()]
    for entries in inventory['folds'].values():
        for t in ['cooling', 'heating']:
            if entries[t]['available']: all_files += [ROOT / v['path'] for v in entries[t]['files'].values()]
    all_files += [ROOT / f'experiments/results/hurdle/thermal_noannual_cold_transfer/models/cold_transfer/heating_energy_{h}.txt' for h in ['classifier', 'q0.1', 'q0.3', 'q0.5']]
    all_files += [ROOT / 'experiments/results/optimization_v9' / branch / name for branch in ['cooling_four_mass', 'heating_normalized'] for name in ['plan.json', 'completion_audit.json']]
    baseline_checks = {}
    old = legacy_functions()
    for f in ['april', 'september']:
        a = {k: np.load(v) for k, v in fan[f].items()}; np.testing.assert_array_equal(a['ids'], a['base_ids'])
        raw = old['pooled_median'](*[a[k] for k in ['bp', 'bq', 'p', 'q']])
        np.testing.assert_array_equal(np.rint(raw * 4) / 4, a['baseline']); baseline_checks[f] = {'S09_exact': True, 'rows': len(raw)}
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Outer-fit conditional fan distribution transported through fixed predicted C/H marginals improves cross-season fan median.',
        'candidate': '.5 mechanism CDF +.5 accepted S09 CDF; median64 bisections plus actual-atom checks, nearest.25; other3targets unchanged',
        'actual_fit_started_before_prepare': False, 'batch_rows': BATCH, 'shrinkage': 128,
        'active_bins': ['[0,5)', '[5,15)', '[15,25)', '[25,30)', '{30}'], 'active_output': '3 atoms0/5/30 +241 residuals R=F-min(30,C+H) in[-30,30]step.25; residual mass=1-sum(atoms)',
        'active_hierarchy': 'mode<-pooled128; globalmodebin<-mode128; HHmode<-mode128; HHmodebin<-64HHmode+64globalmodebin; unknownHH=globalmodebin',
        'idle_hierarchy': 'Full fan121-grid, context5Schedule x2half-hour; globalcontext<-globalidle128; HHidle<-globalidle128; HHcontext<-64HHidle+64globalcontext; unknownHH=globalcontext',
        'fallbacks': 'No active globally: deterministic residual0. Missing mode: pooledactive through fixed hierarchy. No idle globally: full fit empiricalfan. Emptyfit forbidden. UnknownHH usesglobal; missingSchedule explicit4, othercustom3.',
        'conditioning_fit': 'Only same-outer-fit rows with finite C,H,F; true C/H may condition fit table. No validation C/H/F may enter histogram, context, segments or prediction.',
        'joint': 'U uniform, C=unconditional_Qc(U),H=unconditional_Qh(1-U); preserves full frozen marginals, lower Frechet overlap. Mode uses actual draw>0, including any extra zero atom from clipped positive quantiles; not a learned copula.',
        'energy_curve': 'Sorted clipped0..60 original q.1/.3/.5, knots(0,0)and(1,60); unchanged p. Upper half is unlearned linear extrapolation, not claimed calibrated.',
        'integration': 'Analytic: quantile-knot union plus runtime-bin crossing cuts; segment/table indices and residual cumulative probability/first-moment lookups; no MonteCarlo or N x244 x64 tensor.',
        'energy_specs': specs, 'energy_sources': {f: {t: inventory['folds'][f][t] for t in ['cooling', 'heating']} for f in FOLDS},
        'missing_control_policy': 'Only after devgate: winter cooling4 heads; May/July each cooling+heating8heads, exact frozen rounds and params, no validation/earlystop; reuse all saved matching sources. Q1 uses exact winter models and tables with pre-predict hash guards.',
        'fan_sources': {f: {k: str(v.relative_to(ROOT)) for k, v in entries.items()} for f, entries in fan.items()},
        'development': ['april', 'september'], 'development_gate': {'each_fan_delta_le': 0., 'mean_weighted_delta_le': -.001},
        'confirmation_order': ['winter', *FORWARD], 'confirmation_gate': {'winter_fan_delta_le': 0., 'forward_improved_ge': 3, 'forward_mean_weighted_delta_lt': 0., 'each_forward_delta_le': .01},
        'Q1_gate': {'same_winter_models_and_tables': True, 'quarter_delta_lt': 0., 'each_month_delta_le': .01, 'February_exact': True},
        'failure_policy': 'Bothdev; if rejected stop. Winter first necessary gate; iffailed no4forward. No bin/shrinkage/coupling/blend rescue after scoring. No test/fullfit/submit in this runner.',
        'validation_limit': 'Repeated development and retrospective winter/Q1, not pristine external validation; does not guarantee Public<1.55.',
        'synthetic_oracles': check, 'baseline_checks': baseline_checks,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(all_files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print(json.dumps({'prepared': True, 'plan_sha256': sha(OUT / 'plan.json'), 'oracles': check}), flush=True)


def run(fold, replay=False):
    if replay:
        def forbidden(*a, **k): raise AssertionError('Histogram fit prohibited on replay')
        math.fit_tables = forbidden
    plan = json.loads((OUT / 'plan.json').read_text())
    for path, digest in plan['source_sha256'].items(): assert sha(ROOT / path) == digest, path
    if fold not in plan['development']:
        assert json.loads((OUT / 'selection.json').read_text())['passed']
        if fold != 'winter': assert json.loads((OUT / 'winter/metrics.json').read_text())['fan_delta'] <= 0
    if fold == 'Q1': assert json.loads((OUT / 'seasonal_selection.json').read_text())['passed']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')[COVARIATES + TARGETS]
    fm = raw.timestamp.dt.month.ge(4) if fold in ['winter', 'Q1'] else raw.timestamp.dt.month.lt(FOLDS[fold])
    vm = raw.timestamp.dt.month.le(3) if fold == 'Q1' else raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm].reset_index(drop=True); cov = raw.loc[vm, COVARIATES].reset_index(drop=True)
    observed = np.isfinite(fit[TARGETS].to_numpy(float)).all(axis=1)
    fit = fit.loc[observed].reset_index(drop=True); context_fit = contexts(fit[COVARIATES])
    destination = OUT / fold; destination.mkdir(parents=True, exist_ok=True)
    model_dir = OUT / ('winter' if fold == 'Q1' else fold); model_path = model_dir / 'tables.npz'; meta_path = model_dir / 'tables_manifest.json'
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(fit.id.to_numpy()),
        'observed_fit_C_H_F_hash': ahash(fit[TARGETS].to_numpy()), 'fit_context_hash': ahash(context_fit),
        'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
    if model_path.exists():
        meta = json.loads(meta_path.read_text()); assert meta['contract'] == contract and sha(model_path) == meta['tables_sha256']
        with np.load(model_path) as z: model = {k: z[k] for k in z.files}
    else:
        assert not replay and fold != 'Q1'
        model = math.fit_tables(fit.household_id.to_numpy(), context_fit, *[fit[t].to_numpy() for t in TARGETS])
        np.savez(model_path, **model); save(meta_path, {'contract': contract, 'tables_sha256': sha(model_path)})
    energy, evidence = energy_predictions(plan, fold, raw, fm, vm, replay)
    if fold in ['winter', 'Q1']: save(destination / 'energy_models.json', evidence)
    fan = {k: np.load(ROOT / v) for k, v in plan['fan_sources'][fold].items()}
    np.testing.assert_array_equal(cov.id.to_numpy(), fan['ids'])
    if 'base_ids' in fan: np.testing.assert_array_equal(fan['ids'], fan['base_ids'])
    baseline_raw = legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']])
    baseline = np.rint(baseline_raw * 4) / 4; np.testing.assert_array_equal(baseline, fan['baseline'])
    started = time.monotonic(); candidate_raw, pieces = predict(cov, energy, fan, model)
    candidate = np.rint(candidate_raw * 4) / 4
    if fold == 'Q1':
        feb = cov.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(candidate_raw[feb], np.load(OUT / 'winter/raw_candidate.npy'))
        np.testing.assert_array_equal(candidate[feb], np.load(OUT / 'winter/candidate.npy'))
    for name, value in [('ids', cov.id.to_numpy()), ('observed_fit_ids', fit.id.to_numpy()), ('observed_fit_C_H_F', fit[TARGETS].to_numpy()),
                        ('baseline', baseline), ('raw_candidate', candidate_raw), ('candidate', candidate)]: array(destination / f'{name}.npy', value)
    for target, (p, q) in energy.items():
        array(destination / f'{target}_p.npy', p); array(destination / f'{target}_q.npy', q)
    save(destination / 'segments.json', pieces)
    # Only now read held labels, after predictions and provenance are complete.
    truth = raw.loc[vm, 'fan_energy'].to_numpy(float); observed_valid = np.isfinite(truth)
    before, after = [float(np.mean(np.abs(truth[observed_valid] - p[observed_valid]))) for p in [baseline, candidate]]
    report = {'rows': len(candidate), 'observed_rows': int(observed_valid.sum()), 'baseline_mae': before, 'candidate_mae': after,
        'fan_delta': after - before, 'weighted_delta': .2 * (after - before), 'changed_rows': int((candidate != baseline).sum()),
        'plan_sha256': sha(OUT / 'plan.json'), 'tables_sha256': sha(model_path), 'held_C_H_used_in_prediction': False, 'other3targets_unchanged': True}
    if fold == 'Q1':
        report['months'] = {}
        for month in [1, 2, 3]:
            use = cov.timestamp.dt.month.eq(month).to_numpy() & observed_valid
            report['months'][str(month)] = float(np.mean(abs(truth[use] - candidate[use])) - np.mean(abs(truth[use] - baseline[use])))
    save(destination / 'metrics.json', report)
    print(fold, json.dumps(dict(report, inference_seconds=time.monotonic() - started)), flush=True)
    if all((OUT / f / 'metrics.json').exists() for f in plan['development']):
        d = {f: json.loads((OUT / f / 'metrics.json').read_text())['fan_delta'] for f in plan['development']}; mean = .2 * float(np.mean(list(d.values())))
        save(OUT / 'selection.json', {'passed': all(v <= 0 for v in d.values()) and mean <= -.001, 'deltas': d, 'mean_weighted_delta': mean})
    if fold == 'winter' and report['fan_delta'] > 0:
        save(OUT / 'seasonal_selection.json', {'passed': False, 'reason': 'Winter necessary gate failed; no forward/Q1'})
    if all((OUT / f / 'metrics.json').exists() for f in ['winter', *FORWARD]):
        d = {f: json.loads((OUT / f / 'metrics.json').read_text())['fan_delta'] for f in ['winter', *FORWARD]}; dd = [d[f] for f in FORWARD]
        save(OUT / 'seasonal_selection.json', {'passed': bool(d['winter'] <= 0 and sum(v < 0 for v in dd) >= 3 and np.mean(dd) < 0 and max(dd) <= .01), 'deltas': d})
    if fold == 'Q1': save(OUT / 'acceptance.json', {'production_eligible': report['fan_delta'] < 0 and max(report['months'].values()) <= .01,
        'same_winter_models_and_tables': True, 'February_exact': True, 'plan_sha256': sha(OUT / 'plan.json')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['checks', 'prepare', 'run'])
    p.add_argument('--fold', choices=[*FOLDS, 'Q1'], default='april'); p.add_argument('--predict-only', action='store_true'); a = p.parse_args()
    if a.mode == 'checks': print(json.dumps(selfcheck()), flush=True)
    elif a.mode == 'prepare': prepare()
    else: run(a.fold, a.predict_only)
