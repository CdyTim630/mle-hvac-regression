"""Fixed CatBoost thermal-residual complement to the accepted indoor ensemble.

Only finite outer-prefix temperature labels enter the scalar MAE Pool. The
query Pool has no labels and every prediction is saved before query scoring.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
import time
for key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v11/indoor_catboost_residual'
CACHE = ROOT / 'experiments/cache'
RECIPE = ROOT / 'experiments/recipes/neural_frozen_v1.json'
import numpy as np
import pandas as pd

TARGET = 'indoor_temperature'
CATS = ['household_id', 'schedule_code', 'schedule_kind']
FOLDS = {'april': 4, 'september': 9}
PARAMETERS = dict(iterations=2000, depth=8, learning_rate=.05, l2_leaf_reg=5,
    loss_function='MAE', boosting_type='Plain', bootstrap_type='MVS',
    random_seed=20261008, thread_count=3, allow_writing_files=False,
    one_hot_max_size=2, nan_mode='Min', use_best_model=False, task_type='CPU')
FLOAT_DISPLAY_FIELDS = {'bayesian_matrix_reg', 'learning_rate', 'subsample'}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)


def array(path, value, replay=False):
    if replay:
        np.testing.assert_array_equal(np.load(path), value)
    else:
        assert not Path(path).exists(), path
        np.save(path, value)


def versions():
    return {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'catboost']}


def baseline_paths(fold):
    base = ROOT / 'experiments/results/neural'
    return {'ids': base / f'residual_mlp_long/{fold}_ids.npy',
            'baseline': base / f'{fold}_frozen_v3_development.npy'}


def load_data(features):
    raw = pd.read_pickle(CACHE / 'train.pkl')
    parts = [pd.read_pickle(CACHE / n) for n in
             ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(z.index) for z in parts)
    parts[1] = parts[1].loc[:, ~parts[1].columns.str.startswith('future_')]
    x = pd.concat(parts, axis=1)
    assert list(x.columns) == features and len(features) == 141
    assert not any(c.startswith('future_') or c in [TARGET, 'cooling_energy', 'heating_energy', 'fan_energy'] for c in features)
    return raw, x


def anchor(x):
    midpoint = (x.Indoor_CoolSetpoint + x.Indoor_HeatSetpoint) / 2
    result = x.thermal_tau72_gain10_state.fillna(midpoint).fillna(72.).to_numpy(float)
    assert np.isfinite(result).all()
    return result


def transform(x, features):
    assert list(x.columns) == features
    out = x.copy()
    for c in CATS:
        out[c] = out[c].astype(object).map(lambda v: 'nan' if pd.isna(v) else str(v)).astype(object)
    assert not np.isinf(out.drop(columns=CATS).to_numpy(float)).any()
    assert all(out[c].map(type).eq(str).all() for c in CATS)
    return out


def frame_hash(x):
    return {'rows': len(x), 'columns': list(x), 'dtypes': [str(t) for t in x.dtypes],
            'row_hash_sha256': ah(pd.util.hash_pandas_object(x, index=False).to_numpy())}


def metadata_equal(after, before):
    assert set(after) == set(before)
    for key, value in before.items():
        if after[key] == value:
            continue
        assert key in FLOAT_DISPLAY_FIELDS and type(value) is float and type(after[key]) is float, key
        assert after[key] == float(format(value, '.10g')), (key, value, after[key])
    return True


def selfcheck():
    x = pd.DataFrame({'Indoor_CoolSetpoint': [76., 76., np.nan],
                      'Indoor_HeatSetpoint': [68., 68., np.nan],
                      'thermal_tau72_gain10_state': [71., np.nan, np.nan]})
    np.testing.assert_array_equal(anchor(x), [71., 72., 72.])
    z = pd.DataFrame({'household_id': pd.Categorical([1, None]),
                      'schedule_code': [2, -1], 'schedule_kind': [0, 4],
                      'value': [np.nan, 3.]})
    before = z.copy(deep=True); transformed = transform(z, list(z))
    assert transformed.household_id.tolist() == ['1', 'nan']
    assert transformed.schedule_code.tolist() == ['2', '-1']
    assert np.isnan(transformed.value.iloc[0])
    pd.testing.assert_frame_equal(z, before)
    bad = z.copy(); bad.loc[1, 'value'] = np.inf
    try:
        transform(bad, list(z))
    except AssertionError:
        pass
    else:
        raise AssertionError('Infinity accepted')
    assert metadata_equal({'learning_rate': .05000000075}, {'learning_rate': .05000000074505806})
    try:
        metadata_equal({'depth': 8.0001}, {'depth': 8.})
    except AssertionError:
        pass
    else:
        raise AssertionError('Unexpected metadata change accepted')
    b = np.array([70., 72.]); c = np.array([71., 70.])
    np.testing.assert_array_equal(.75*b + .25*c, [70.25, 71.5])
    return {'passed': True, 'synthetic_only': True, 'thermal_midpoint_72_fallbacks': True,
            'categorical_missing_and_unknown_strings': True, 'numeric_nan_retained_inf_rejected': True,
            'transform_immutable': True, 'fixed_blend': True,
            'only_known_3_metadata_float_display_changes_allowed': True}


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.cbm'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    recipe = read(RECIPE)
    assert len(recipe['features']) == 141 and recipe['categorical_features'] == CATS
    raw, x = load_data(recipe['features']); preflight = {}
    for fold, month in FOLDS.items():
        fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
        assert raw.loc[fm, 'timestamp'].max() < raw.loc[vm, 'timestamp'].min()
        ids = raw.loc[vm, 'id'].to_numpy()
        np.testing.assert_array_equal(ids, np.load(baseline_paths(fold)['ids']))
        baseline = np.load(baseline_paths(fold)['baseline'])
        assert baseline.shape == (len(ids), 4) and np.isfinite(baseline[:, 0]).all()
        use = pd.Series(False, index=raw.index)
        use.loc[fm] = np.isfinite(raw.loc[fm, TARGET].to_numpy(float))
        preflight[fold] = {'fit_rows': int(fm.sum()), 'finite_T_fit_rows': int(use.sum()),
                           'query_rows': len(ids), 'query_ids_exact': True,
                           'fit_labels_hash': ah(raw.loc[use, TARGET].to_numpy(float))}
    files = [Path(__file__), RECIPE, OUT / 'prefit_source_review.json',
             ROOT / 'experiments/global_search.py', ROOT / 'experiments/neural_baseline.py',
             ROOT / 'experiments/feature_search.py', ROOT / 'train_hvac.py',
             ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv',
             ROOT / 'optimized/conditional_confidence_candidate/production_plan.json',
             ROOT / 'optimized/conditional_confidence_candidate/independent_audit.json',
             ROOT / 'experiments/results/global/catboost/april_indoor_temperature.json',
             ROOT / 'experiments/results/global/catboost/september_indoor_temperature.json']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS:
        files += list(baseline_paths(fold).values())
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Symmetric categorical trees on the full causal thermal representation and a finite thermal residual may complement accepted temperature predictions beyond the earlier absolute58-feature CatBoost.',
        'history': 'Earlier CatBoost global/catboost used58features, absoluteT, max1600depth8 and held eval/earlystop. No completed141-feature thermal-residual CatBoost found in experiment sources/plans. MLP specialist, TCN, noannual and OOFenergy failed branches are known. Months are adaptive checks, not pristine holdouts.',
        'features': recipe['features'], 'categorical_features': CATS, 'parameters': PARAMETERS,
        'folds': FOLDS, 'fit_cohort': 'Only finite indoor_temperature labels in months strictly before query month. No other target used for labels or features; no validation Pool, eval_set, earlystop or weights.',
        'anchor': 'Original thermal_tau72_gain10_state -> (CoolSetpoint+HeatSetpoint)/2 ->72F. Fit target finiteT minus anchor; inference adds anchor.',
        'transform': 'All original141causalfeatures in order. Three categories object strings, missing fixednan token, unknown passednative; numericalNaN retained andInf rejected. No learned preprocessing outsideCatBoost.',
        'candidate': '.75*S11 indoor +.25*(CatBoost residual+anchor), for all query households including unseen. No rounding/clipping/local adjustment or learned blend. Other3outputs held fixed.',
        'baseline': 'AcceptedS11 changes fan only; indoor equals saved frozen_v3_development[:,0], exact query ID alignment required.',
        'reload_contract': '2000actualtrees, feature/category order exact, predictions array_equal before/afterCBM. All actual parameter keys/values exact except the predeclared3float display fields may equal float(format(before,.10g)); this knownCatBoost serialization behavior cannot excuse prediction changes.',
        'gates': {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'indoor_weight': .4},
        'order': ['april', 'september'], 'failure_policy': 'April worsening stopsSeptember. No parameter/weight/cohort rescue after score. If bothnonworse and meanweighted<=-.001, freeze separatewinter/forward/Q1confirmation beforeproduction.',
        'production_eligible': False, 'versions': versions(), 'preflight': preflight, 'selfcheck': selfcheck(),
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan)
    print('PREPARED_NO_FIT', sha(OUT / 'plan.json'), preflight, flush=True)


def verify(plan):
    assert plan['versions'] == versions() and plan['parameters'] == PARAMETERS
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    for p, h in plan['source_sha256'].items():
        assert sha(ROOT / p) == h, p


def run(fold, replay=False):
    plan = read(OUT / 'plan.json'); verify(plan)
    import catboost
    from catboost import CatBoostRegressor, Pool
    if replay:
        def forbidden(*args, **kwargs):
            raise AssertionError('Replay forbids CatBoost training')
        CatBoostRegressor.fit = forbidden; catboost.train = forbidden
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['indoor_delta'] <= 0.
        assert read(OUT / 'april/replay.json')['passed']
        assert read(OUT / 'independent_april_audit.json')['passed']
    raw, x = load_data(plan['features']); month = FOLDS[fold]
    fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    use = pd.Series(False, index=raw.index)
    use.loc[fm] = np.isfinite(raw.loc[fm, TARGET].to_numpy(float))
    ids = raw.loc[vm, 'id'].to_numpy(); fit_ids = raw.loc[use, 'id'].to_numpy()
    assert set(fit_ids).isdisjoint(ids)
    np.testing.assert_array_equal(ids, np.load(baseline_paths(fold)['ids']))
    baseline = np.load(baseline_paths(fold)['baseline'])[:, 0].astype(float)
    aa, av = anchor(x.loc[use]), anchor(x.loc[vm])
    yy = raw.loc[use, TARGET].to_numpy(float); residual = yy - aa
    xf, xv = transform(x.loc[use], plan['features']), transform(x.loc[vm], plan['features'])
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fold': fold,
        'all_fit_ids_hash': ah(raw.loc[fm, 'id'].to_numpy()), 'finite_fit_ids_hash': ah(fit_ids),
        'finite_T_labels_hash': ah(yy), 'fit_anchor_hash': ah(aa), 'fit_residual_hash': ah(residual),
        'query_ids_hash': ah(ids), 'query_anchor_hash': ah(av),
        'fit_transformed_features': frame_hash(xf), 'query_transformed_features': frame_hash(xv),
        'baseline_hash': ah(baseline), 'features': plan['features'], 'categories': CATS,
        'parameters': PARAMETERS, 'fit_timestamp_max': raw.loc[use, 'timestamp'].max().isoformat(),
        'query_timestamp_min': raw.loc[vm, 'timestamp'].min().isoformat(),
        'query_pool_has_no_labels': True}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    modelpath, firstpath = d / 'model.cbm', d / 'first_residual.npy'
    query_pool = Pool(xv, cat_features=CATS); started = time.monotonic()
    if not replay:
        assert not any(p.exists() for p in [modelpath, firstpath, d / 'manifest.json'])
        print('FIT', fold, len(residual), '2000/depth8/CPU3', flush=True)
        train_pool = Pool(xf, residual, cat_features=CATS)
        model = CatBoostRegressor(**PARAMETERS); model.fit(train_pool, verbose=200)
        assert model.tree_count_ == PARAMETERS['iterations']
        first = model.predict(query_pool, thread_count=3); before = model.get_all_params()
        model.save_model(str(modelpath)); array(firstpath, first)
        save(d / 'manifest.json', {'contract': contract, 'model_sha256': sha(modelpath),
            'first_prediction_sha256': sha(firstpath), 'actual_parameters_before_reload': before,
            'actual_trees': model.tree_count_})
        del model, train_pool; gc.collect()
    manifest = read(d / 'manifest.json')
    assert manifest['contract'] == contract and manifest['model_sha256'] == sha(modelpath)
    assert manifest['first_prediction_sha256'] == sha(firstpath)
    model = CatBoostRegressor(); model.load_model(str(modelpath))
    assert model.tree_count_ == manifest['actual_trees'] == 2000
    assert model.feature_names_ == plan['features']
    assert model.get_cat_feature_indices() == [plan['features'].index(c) for c in CATS]
    metadata_equal(model.get_all_params(), manifest['actual_parameters_before_reload'])
    new_residual = model.predict(query_pool, thread_count=3)
    np.testing.assert_array_equal(new_residual, np.load(firstpath))
    component = new_residual + av; candidate = .75*baseline + .25*component
    assert np.isfinite(component).all() and np.isfinite(candidate).all()
    for name, value in [('ids', ids), ('finite_fit_ids', fit_ids), ('fit_T', yy),
                        ('fit_anchor', aa), ('fit_residual', residual), ('query_anchor', av),
                        ('baseline', baseline), ('new_residual', new_residual),
                        ('component', component), ('candidate', candidate)]:
        array(d / f'{name}.npy', value, replay)
    # Query targets first enter the calculation after predictions have been saved.
    y = raw.loc[vm, TARGET].to_numpy(float); observed = np.isfinite(y)
    b, c = [float(np.abs(y[observed]-z[observed]).mean()) for z in [baseline, candidate]]
    metric = {'baseline_indoor_mae': b, 'candidate_indoor_mae': c, 'indoor_delta': c-b,
        'weighted_delta': .4*(c-b), 'component_indoor_mae': float(np.abs(y[observed]-component[observed]).mean()),
        'observed_query_rows': int(observed.sum()), 'finite_fit_rows': len(yy)}
    save(d / 'metrics.json', metric); verify(plan)
    if replay:
        save(d / 'replay.json', {'passed': True, 'CatBoost_training_forbidden': True,
             'saved_model_all_arrays_metrics_exact': True})
    else:
        save(d / 'timing.json', {'fit_save_reload_predict_seconds': time.monotonic()-started})
    if c > b or fold == 'september':
        deltas = {f: read(OUT / f / 'metrics.json')['indoor_delta'] for f in FOLDS if (OUT / f / 'metrics.json').exists()}
        mean = .4*float(np.mean(list(deltas.values())))
        save(OUT / 'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
             'deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(metric), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    parser.add_argument('--fold', choices=FOLDS, default='april'); args = parser.parse_args()
    if args.mode == 'selfcheck':
        print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare':
        prepare()
    else:
        run(args.fold, args.mode == 'replay')
