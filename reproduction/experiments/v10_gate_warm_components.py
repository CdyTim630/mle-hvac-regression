"""Warm-only inner expert stacks for the frozen expected-loss gate.

Reproduce the winter query expert recipe on Apr->May, Apr-Jun->July and
Apr-Jul->August. No held-target interface, scores, tuning or submission.
Native LightGBM and pure-Torch neural fitting use different processes.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import re
import sys
import time
for key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_neural_conditional_joint as joint

confidence, parent, math = joint.confidence, joint.parent, joint.math
sha, ahash, save, array = parent.sha, parent.ahash, parent.save, parent.array
BASE = ROOT / 'experiments/results/optimization_v10'
GATE = BASE / 'fan_oof_loss_gate'
CONFIRM = GATE / 'confirmation'
OUT = CONFIRM / 'warm_components'
CACHE = ROOT / 'experiments/cache'
NN = BASE / 'neural_fan_hh_bias'
NN_RUNNER = ROOT / 'experiments/v10_gate_warm_neural.py'
FOLDS = {'may': 5, 'july': 7, 'august': 8}
BASE_COUNTS = {'classifier': 307, '0.1': 434, '0.3': 471, '0.5': 1000}
FOUR_COUNTS = {'classifier': 432, '0.1': 448, '0.3': 1063, '0.5': 4140, '0.7': 2000, '0.9': 1599}
EXPECTED_COUNTS = {'base': BASE_COUNTS, 'four': FOUR_COUNTS,
    'cooling': {'classifier': 998, '0.1': 776, '0.3': 999, '0.5': 999},
    'heating': {'classifier': 580, '0.1': 91, '0.3': 299, '0.5': 538}}
RECIPE_FILES = [ROOT / 'experiments/recipes/frozen_v4.json',
    ROOT / 'experiments/results/optimization_v7/fan_four_mass/plan.json',
    ROOT / 'experiments/results/optimization_v7/fan_four_mass/confirmation/plan.json',
    BASE / 'fan_half_hour/plan.json', BASE / 'fan_half_hour/confirmation/plan.json',
    ROOT / 'experiments/results/hurdle/cold_transfer/metrics.json', NN / 'plan.json']
LEGACY_BASE = ROOT / 'experiments/results/hurdle/cold_transfer/models/cold_transfer'
FORWARD_BASE = ROOT / 'optimized/frozen_v4/march/models/fan_energy/fan_energy__hurdle_base'


def read(path): return json.loads(Path(path).read_text())


def winter_base_proof(spec):
    """Read native text, including all stored defaults; never load native code."""
    forward = read(FORWARD_BASE / 'manifest.json')
    for key in ['features', 'parameters', 'categorical_features']:
        assert forward['spec'][key] == spec[key]
    assert forward['lightgbm'] == importlib.metadata.version('lightgbm')
    proof = {}
    for head, count in BASE_COUNTS.items():
        name = 'classifier' if head == 'classifier' else 'q' + head
        old_path, ref_path = LEGACY_BASE / f'fan_energy_{name}.txt', FORWARD_BASE / f'{name}.txt'
        old, ref = old_path.read_text(), ref_path.read_text()
        a, b = [dict(re.findall(r'^\[([^:]+): (.*)\]$', text, re.M)) for text in [old, ref]]
        assert int(a['num_iterations']) == count
        differences = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert differences == {'num_iterations'}, (head, differences)
        for text in [old, ref]:
            assert re.search(r'^feature_names=(.*)$', text, re.M).group(1).split() == spec['features']
        assert a['categorical_feature'] == ','.join(str(spec['features'].index(c)) for c in spec['categorical_features'])
        effective = dict(spec['parameters'], objective='binary' if head == 'classifier' else 'quantile')
        if head != 'classifier': effective['alpha'] = float(head)
        for key, value in effective.items():
            assert a[key] == value if isinstance(value, str) else float(a[key]) == float(value), (head, key)
        assert a['metric'] == ('binary_logloss' if head == 'classifier' else 'quantile')
        assert len(re.findall(r'^Tree=\d+$', old, re.M)) == count
        proof[head] = {'legacy_path': str(old_path.relative_to(ROOT)), 'legacy_sha256': sha(old_path),
            'reference_path': str(ref_path.relative_to(ROOT)), 'reference_sha256': sha(ref_path),
            'all_stored_native_parameters_equal_except_num_iterations': True,
            'all_explicit_parameters_including_num_threads_equal': True,
            'features_and_category_indices_exact': True, 'legacy_iterations': count,
            'reference_iterations': int(b['num_iterations'])}
    return proof


def recipe():
    frozen = read(RECIPE_FILES[0])['components']; four = read(RECIPE_FILES[1])
    confirmation = read(RECIPE_FILES[2]); parity = read(RECIPE_FILES[3])
    assert confirmation['winter_base_counts'] == BASE_COUNTS
    assert confirmation['rounds'] == FOUR_COUNTS
    assert read(RECIPE_FILES[5])['cold_transfer']['rounds']['fan_energy'] == BASE_COUNTS
    specs = {}
    for name, key in [('base', 'fan_energy__hurdle_base'), ('cooling', 'cooling_energy__hurdle_thermal'),
                      ('heating', 'heating_energy__hurdle_thermal_noannual')]:
        original = frozen[key]
        specs[name] = {k: original[k] for k in ['target', 'features', 'categorical_features', 'parameters']}
        specs[name]['rounds'] = BASE_COUNTS if name == 'base' else original['rounds']
    specs['four'] = {'target': 'fan_energy', 'features': four['features'],
        'classifier_features': parity['features'], 'categorical_features': four['categorical_features'],
        'parameters': four['parameters'], 'classifier_parameters': parity['parameters'], 'rounds': FOUR_COUNTS}
    assert all(specs[k]['rounds'] == EXPECTED_COUNTS[k] for k in specs)
    assert [len(specs[k]['features']) for k in ['base', 'four', 'cooling', 'heating']] == [58, 141, 141, 139]
    assert parity['features'] == four['features'] + ['half_hour_slot']
    assert parity['parameters'] == dict(four['parameters'], objective='multiclass', metric='multi_logloss', num_class=4)
    assert specs['cooling']['features'] == four['features']
    assert specs['heating']['features'] == [c for c in four['features'] if c not in ['year_sin', 'year_cos']]
    assert sum(sum(v.values()) for v in EXPECTED_COUNTS.values()) == 17174
    return specs


def scope(raw, fold):
    """Select fit scope first; the query result contains no target columns."""
    month = pd.to_datetime(raw.timestamp, utc=True).dt.month
    fm = month.ge(4) & month.lt(FOLDS[fold]); vm = month.eq(FOLDS[fold])
    fit = raw.loc[fm, parent.COVARIATES + parent.TARGETS].reset_index(drop=True)
    query = raw.loc[vm, parent.COVARIATES].reset_index(drop=True)
    assert len(fit) and len(query) and fit.timestamp.max() < query.timestamp.min()
    assert set(fit.id).isdisjoint(query.id) and fit.timestamp.dt.month.ge(4).all()
    return fm, vm, fit, query


def load_data():
    raw = pd.read_pickle(CACHE / 'train.pkl')
    parts = [pd.read_pickle(CACHE / n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in parts)
    parts[1] = parts[1].loc[:, ~parts[1].columns.str.startswith('future_')]
    x = pd.concat(parts, axis=1)
    dates = raw.timestamp
    assert dates.notna().all() and dates.dt.minute.isin([0, 30]).all() and dates.dt.second.eq(0).all()
    x['half_hour_slot'] = dates.dt.minute.eq(30).to_numpy('float32')
    return raw, x


def labels(fit, family, head):
    target = 'fan_energy' if family in ['base', 'four'] else family + '_energy'
    y = fit[target].to_numpy(float); use = np.isfinite(y)
    cap = 30 if target == 'fan_energy' else 60
    assert ((y[use] >= 0) & (y[use] <= cap)).all()
    assert np.equal(y[use] * 4, np.rint(y[use] * 4)).all()
    if family == 'four':
        if head == 'classifier':
            yy = np.where(y[use] == 0, 0, np.where(y[use] == 5, 1, np.where(y[use] == 30, 3, 2))).astype('int64')
        else:
            use &= (y > 0) & (y < 30) & (y != 5); yy = y[use]
    elif head == 'classifier': yy = (y[use] > 0).astype('int64')
    else: use &= y > 0; yy = y[use]
    assert len(yy), (family, head, 'empty fit cohort')
    if head == 'classifier': assert len(np.unique(yy)) >= 2, 'Fail closed on single-class warm cohort'
    return use, yy


def frame_contract(x):
    return {'columns': list(x.columns), 'dtypes': [str(x[c].dtype) for c in x],
        'values_sha256': ahash(x.to_numpy()), 'rows': len(x)}


def fit_head(fit, query, x, xv, family, head, spec, directory, replay, lgb):
    use, yy = labels(fit, family, head)
    cols = spec['classifier_features'] if family == 'four' and head == 'classifier' else spec['features']
    a, b = x.loc[use, cols], xv[cols]
    if family == 'four' and head == 'classifier': params = dict(spec['classifier_parameters'])
    else:
        params = dict(spec['parameters'], objective='binary' if head == 'classifier' else 'quantile')
        if head != 'classifier': params['alpha'] = float(head)
        if family == 'four': params['metric'] = 'quantile'
    params['num_threads'] = 3; count = spec['rounds'][head]
    contract = {'warm_plan_sha256': sha(OUT / 'plan.json'), 'family': family, 'head': head,
        'parameters': params, 'requested_iterations': count, 'features': cols,
        'categorical_features': spec['categorical_features'],
        'fit_ids_sha256': ahash(fit.loc[use, 'id'].to_numpy()), 'fit_labels_sha256': ahash(yy),
        'fit_design': frame_contract(a), 'query_design': frame_contract(b),
        'query_ids_sha256': ahash(query.id.to_numpy()), 'query_target_columns': []}
    directory.mkdir(parents=True, exist_ok=True)
    model_path, meta_path = directory / 'model.txt', directory / 'manifest.json'
    if meta_path.exists():
        record = read(meta_path); assert record['contract'] == contract
        for name, digest in record['artifacts'].items(): assert sha(directory / name) == digest, name
        booster = lgb.Booster(model_file=str(model_path))
    else:
        assert not replay and not model_path.exists(), 'No implicit fit on replay/incomplete artifact'
        started = time.monotonic()
        print('FIT_WARM', directory.parent.parent.name, family, head, len(yy), count, flush=True)
        booster = lgb.train(params, lgb.Dataset(a, label=yy, categorical_feature=spec['categorical_features']), num_boost_round=count)
        original = booster.predict(b, num_threads=3)
        booster.save_model(str(model_path))
        array(directory / 'fit_ids.npy', fit.loc[use, 'id'].to_numpy()); array(directory / 'fit_labels.npy', yy)
        array(directory / 'query_ids.npy', query.id.to_numpy()); array(directory / 'prediction.npy', original)
        actual = booster.current_iteration(); multiplier = 4 if family == 'four' and head == 'classifier' else 1
        assert 1 <= actual <= count and booster.num_trees() == actual * multiplier
        names = ['model.txt', 'fit_ids.npy', 'fit_labels.npy', 'query_ids.npy', 'prediction.npy']
        save(meta_path, {'contract': contract, 'actual_iterations': actual, 'actual_trees': booster.num_trees(),
            'native_structural_stop': actual < count, 'no_validation_or_early_stopping': True,
            'seconds': time.monotonic() - started, 'artifacts': {n: sha(directory / n) for n in names}})
        del booster
        booster = lgb.Booster(model_file=str(model_path))
    record = read(meta_path); multiplier = 4 if family == 'four' and head == 'classifier' else 1
    assert 1 <= booster.current_iteration() == record['actual_iterations'] <= count
    assert booster.num_trees() == record['actual_trees'] == booster.current_iteration() * multiplier
    assert booster.feature_name() == cols
    prediction = booster.predict(b, num_threads=3)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction, np.load(directory / 'prediction.npy'))
    np.testing.assert_array_equal(yy, np.load(directory / 'fit_labels.npy'))
    np.testing.assert_array_equal(fit.loc[use, 'id'].to_numpy(), np.load(directory / 'fit_ids.npy'))
    np.testing.assert_array_equal(query.id.to_numpy(), np.load(directory / 'query_ids.npy'))
    return prediction


def save_tables(fit, query, directory, replay):
    observed = np.isfinite(fit[parent.TARGETS].to_numpy(float)).all(axis=1)
    rows = fit.loc[observed].reset_index(drop=True)
    model = math.fit_tables(rows.household_id.to_numpy(), parent.contexts(rows[parent.COVARIATES]),
        *[rows[t].to_numpy(float) for t in parent.TARGETS])
    path = directory / 'tables.npz'
    if path.exists():
        with np.load(path) as old:
            assert set(old.files) == set(model)
            for k, v in model.items(): np.testing.assert_array_equal(old[k], v)
    else: assert not replay; np.savez(path, **model)
    counts, support, weight = confidence.support_weights(rows, query)
    for name, value in [('observed_fit_ids', rows.id.to_numpy()), ('observed_fit_C_H_F', rows[parent.TARGETS].to_numpy(float)),
                        ('query_support', support), ('query_weight', weight)]: array(directory / f'{name}.npy', value)
    save(directory / 'tables_manifest.json', {'warm_plan_sha256': sha(OUT / 'plan.json'),
        'fit_rows': len(rows), 'fit_ids_sha256': ahash(rows.id.to_numpy()),
        'labels_sha256': ahash(rows[parent.TARGETS].to_numpy(float)),
        'tables_sha256': sha(path), 'query_ids_sha256': ahash(query.id.to_numpy()),
        'model_array_sha256': {k: ahash(v) for k, v in model.items()},
        'support_by_household': {str(k): int(v) for k, v in counts.items()}, 'query_labels_read': False})


def verify():
    assert 'torch' not in sys.modules, 'Do not mix native LightGBM and Torch'
    plan = read(OUT / 'plan.json')
    assert plan['versions'] == {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'lightgbm', 'torch']}
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT / name) == digest, name
    assert plan['specs'] == recipe()
    assert read(CONFIRM / 'forward_selection.json')['passed']
    return plan


def native(fold, replay=False):
    plan = verify()
    import lightgbm as lgb
    if replay:
        def forbidden(*args, **kwargs): raise AssertionError('Native fitting forbidden during replay')
        lgb.train = forbidden
    raw, features = load_data(); fm, vm, fit, query = scope(raw, fold)
    x, xv = features.loc[fm].reset_index(drop=True), features.loc[vm].reset_index(drop=True)
    directory = OUT / fold; directory.mkdir(parents=True, exist_ok=True)
    for family in ['base', 'four', 'cooling', 'heating']:
        spec = plan['specs'][family]; result = []
        for head in spec['rounds']:
            result.append(fit_head(fit, query, x, xv, family, head, spec, directory / 'native' / family / head, replay, lgb))
        p, q = result[0], np.column_stack(result[1:])
        assert p.shape == ((len(query), 4) if family == 'four' else (len(query),))
        assert ((p >= 0) & (p <= 1)).all()
        if family == 'four': np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12)
        for name, value in [('p', p), ('q', q)]: array(directory / f'{family}_{name}.npy', value)
    array(directory / 'ids.npy', query.id.to_numpy()); save_tables(fit, query, directory, replay)
    if replay: save(directory / 'native_replay.json', {'passed': True, 'lgb_train_forbidden': True,
        'all_18_saved_models_predictions_labels_IDs_tables_exact': True, 'query_labels_read': False})
    print('WARM_NATIVE_DONE', fold, 'replay', replay, flush=True)


def decode(fold, replay=False):
    verify(); assert 'lightgbm' not in sys.modules
    directory = OUT / fold
    assert read(directory / 'native_replay.json')['passed'] and read(directory / 'neural/replay.json')['passed']
    raw = pd.read_pickle(CACHE / 'train.pkl'); _, _, _, query = scope(raw, fold)
    ids = np.load(directory / 'ids.npy'); np.testing.assert_array_equal(query.id.to_numpy(), ids)
    np.testing.assert_array_equal(np.load(directory / 'neural/ids.npy'), ids)
    probability = np.load(directory / 'neural/probability.npy')
    energy = {k: (np.load(directory / f'{k}_p.npy'), np.load(directory / f'{k}_q.npy')) for k in ['cooling', 'heating']}
    fan = {k: np.load(directory / f'{fam}_{head}.npy') for k, fam, head in [('bp', 'base', 'p'), ('bq', 'base', 'q'), ('p', 'four', 'p'), ('q', 'four', 'q')]}
    with np.load(directory / 'tables.npz') as z: model = {k: z[k].copy() for k in z.files}
    support, weight = [np.load(directory / f'{k}.npy') for k in ['query_support', 'query_weight']]
    np.testing.assert_array_equal(weight, .5 * support / (support + 672.))
    hi = math.household_index(model['households'], query.household_id.to_numpy()); ctx = parent.contexts(query)
    tables = math.compiled_tables(model); old = np.empty(len(ids)); new = old.copy(); detail = []
    for start in range(0, len(ids), 4096):
        s = slice(start, start + 4096)
        piece = math.segments(*[v[s] for k in ['cooling', 'heating'] for v in energy[k]], hi[s], ctx[s])
        args = [fan[k][s] for k in ['bp', 'bq', 'p', 'q']]
        old[s] = confidence.weighted_median(tables, piece, *args, weight[s])
        new[s] = joint.joint_median(tables, piece, *args, probability[s], weight[s])
        detail.append({'start': start, 'rows': len(ids[s]), 'segments': len(piece['row']), 'sha256': {k: ahash(v) for k, v in piece.items()}})
    for name, value in [('raw_S11', old), ('raw_joint', new), ('S11', np.rint(old * 4) / 4), ('joint', np.rint(new * 4) / 4)]:
        assert np.isfinite(value).all() and ((value >= 0) & (value <= 30)).all()
        if replay: assert (directory / f'{name}.npy').exists()
        array(directory / f'{name}.npy', value)
    save(directory / 'segments.json', detail)
    names = ['ids.npy', 'tables.npz', 'tables_manifest.json', 'native_replay.json',
        'observed_fit_ids.npy', 'observed_fit_C_H_F.npy', 'query_support.npy', 'query_weight.npy',
        'raw_S11.npy', 'raw_joint.npy', 'S11.npy', 'joint.npy', 'segments.json', 'neural/replay.json']
    for family in EXPECTED_COUNTS:
        names += [f'{family}_p.npy', f'{family}_q.npy']
        for head in EXPECTED_COUNTS[family]:
            prefix = f'native/{family}/{head}/'
            names += [prefix + 'manifest.json']
            names += [prefix + name for name in read(directory / prefix / 'manifest.json')['artifacts']]
    names += ['neural/manifest.json']
    names += ['neural/' + name for name in read(directory / 'neural/manifest.json')['artifacts']]
    inputs = [directory / n for n in sorted(set(names))]
    save(directory / 'decode_manifest.json', {'warm_plan_sha256': sha(OUT / 'plan.json'),
        'artifacts': {str(p.relative_to(directory)): sha(p) for p in sorted(inputs)},
        'query_labels_read': False, 'new_candidate_scores_computed': False,
        'CDF_formula': '.25 NN + .75 * (w mechanism + (1-w) S10); S10=.25 base+.75 four; w=.5*n/(n+672)'})
    if replay: save(directory / 'decode_replay.json', {'passed': True, 'no_native_imports': True, 'all_predictions_and_segments_exact': True})
    print('WARM_DECODE_DONE', fold, 'replay', replay, flush=True)


def selfcheck():
    dates = pd.to_datetime([f'2017-{m:02d}-01' for m in range(1, 10)], utc=True)
    raw = pd.DataFrame({'id': np.arange(9), 'timestamp': dates, 'household_id': 1, 'Schedule': 'Home',
        'cooling_energy': np.arange(9, dtype=float), 'heating_energy': 0., 'fan_energy': np.arange(9, dtype=float)})
    for fold, month in FOLDS.items():
        fm, vm, fit, query = scope(raw, fold)
        np.testing.assert_array_equal(fit.timestamp.dt.month, np.arange(4, month))
        poison = raw.copy(); poison.loc[~fm, parent.TARGETS] = [np.nan, np.inf, -1e30]
        _, _, other, qq = scope(poison, fold)
        pd.testing.assert_frame_equal(fit, other); pd.testing.assert_frame_equal(query, qq)
        assert list(query) == parent.COVARIATES and not set(query).intersection(parent.TARGETS)
    yy = pd.DataFrame({'fan_energy': [0., 5., .25, 29.75, 30., np.nan], 'cooling_energy': [0., 1., 2., 3., 60., np.nan]})
    use, y = labels(yy, 'four', 'classifier'); np.testing.assert_array_equal(y, [0, 1, 2, 2, 3])
    use, y = labels(yy, 'four', '0.5'); np.testing.assert_array_equal(y, [.25, 29.75])
    use, y = labels(yy, 'base', '0.5'); np.testing.assert_array_equal(y, [5., .25, 29.75, 30.])
    specs = recipe(); assert len(specs) == 4
    assert len(winter_base_proof(specs['base'])) == 4
    checks = joint.selfcheck()
    return {'passed': True, 'warm_prefixes_and_target_poison_invariance': True, 'exact_cohort_classes': True,
        'winter_counts_not_forward_base_counts': True, 'legacy_base_full_native_parameters_and_features_match': True,
        'source_CDF_oracle': checks, 'real_fit_or_scores': False}


def prepare():
    assert not any((OUT / f / 'native').exists() or (OUT / f / 'neural').exists() for f in FOLDS)
    assert read(CONFIRM / 'forward_selection.json')['passed']
    checks = selfcheck()
    files = [Path(__file__), NN_RUNNER, Path(joint.__file__), Path(confidence.__file__), Path(parent.__file__), Path(math.__file__),
        ROOT / 'experiments/v9_distribution_pool.py', ROOT / 'experiments/v10_neural_fan_hh_bias.py',
        ROOT / 'experiments/v10_joint_neural_components.py', *RECIPE_FILES,
        GATE / 'plan.json', CONFIRM / 'plan.json', CONFIRM / 'forward_selection.json',
        ROOT / 'experiments/v10_confirm_fan_oof_loss_gate.py',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    files += [FORWARD_BASE / 'manifest.json']
    for head in BASE_COUNTS:
        name = 'classifier' if head == 'classifier' else 'q' + head
        files += [LEGACY_BASE / f'fan_energy_{name}.txt', FORWARD_BASE / f'{name}.txt']
    for fold in ['april', 'september']:
        files += [GATE / fold / 'replay.json', GATE / f'independent_{fold}_audit.json']
        assert read(files[-2])['passed'] and read(files[-1])['passed']
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'purpose': 'Winter gate fit data, complete matched warm-only OOF expert stacks; no scores or candidate selection here.',
        'folds': {f: {'fit_months': list(range(4, m)), 'query_month': m} for f, m in FOLDS.items()},
        'specs': recipe(), 'neural_spec_sha256': sha(NN / 'plan.json'),
        'native_heads_per_fold': 18, 'requested_iterations_per_fold': 17174, 'requested_trees_per_fold': 18470,
        'legacy_base_native_parameter_proof': winter_base_proof(recipe()['base']),
        'legacy_base_provenance_limit': 'Winter legacy base lacks original fit-ID/label manifest. Exact historical rounds and feature/parameter recipe are reproduced here with new complete manifests, not invented legacy proof.',
        'fixed_native_budget_policy': 'No validation or early stopping. Request each fixed full budget; permit native structural exhaustion 1..budget, recording actual iterations/trees. No re-fit or tuning based on actual count.',
        'table': 'Original 128-shrinkage hierarchy, strictly joint-finite C/H/F within warm prefix. Same residual/atoms, antirank coupling and analytic integration.',
        'S11': 'w mechanism+(1-w)S10 with w=.5*n/(n+672), S10=.25base+.75four.',
        'joint': '.25 fixed HH-prior neural CDF+.75S11 CDF; median then nearest .25; no median blending.',
        'neural': 'Original 141 features, 28 epochs, seed20261015, HH prior128, same preprocessing/RNG/dropout/CE/lr. Pure Torch separate process, 2CPUthreads, MPS if available.',
        'query_targets': 'Never selected or used. Only gate confirmation may later read query fan as OOF cost labels after these predictions are fixed.',
        'features': 'Existing pinned target-free causal caches; no future_ columns. Prefix-fitting parameters/scalers/vocab/HH priors use only Apr onward prior rows.',
        'staging': 'First native and neural fit; native replay forbids LightGBM training and recomputes fixed fit-only histograms; neural replay forbids AdamW. Then pure NumPy decode and exact replay. No train labels from Jan-Mar, no held selection.',
        'adaptive_history': 'Produced only if original unchanged cheap forward gate passes. These recipes were fixed before that result and are not selected against winter labels.',
        'selfcheck': checks, 'versions': {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'lightgbm', 'torch']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = read(OUT / 'plan.json')['declared_utc']
    save(OUT / 'selfcheck.json', checks); save(OUT / 'plan.json', plan)
    print('WARM_PLAN_FROZEN', sha(OUT / 'plan.json'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['selfcheck', 'prepare', 'native', 'decode']); p.add_argument('--fold', choices=FOLDS)
    p.add_argument('--replay', action='store_true'); a = p.parse_args()
    if a.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif a.mode == 'prepare': prepare()
    else:
        assert a.fold
        (native if a.mode == 'native' else decode)(a.fold, a.replay)
