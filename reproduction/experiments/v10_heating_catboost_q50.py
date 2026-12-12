"""One fixed CatBoost positive-heating median head; original hurdle unchanged.

No native LightGBM/Torch import, validation Pool, early stopping, parameter
search, fan-mechanism update, full-training fit or submission production.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
for name in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(name, '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_q50_extended as original

OUT = ROOT / 'experiments/results/optimization_v10/heating_catboost_q50'
FOLDS = {'april': 4, 'september': 9}
PARAMETERS = dict(iterations=1000, depth=6, learning_rate=.05, l2_leaf_reg=5,
    loss_function='Quantile:alpha=0.5', boosting_type='Plain', bootstrap_type='Bernoulli',
    subsample=.9, random_seed=20261015, thread_count=3, allow_writing_files=False,
    one_hot_max_size=2, nan_mode='Min', use_best_model=False)
sha, ah, save, array = original.sha, original.ah, original.save, original.array


def read(path): return json.loads(Path(path).read_text())


def versions(): return {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'catboost']}


def verify(plan):
    assert versions() == plan['versions'] and plan['parameters'] == PARAMETERS
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p


def transform(x, features, categories):
    assert list(x.columns) == features
    result = x.copy()
    for name in categories:
        result[name] = result[name].astype(object).map(lambda v: 'nan' if pd.isna(v) else str(v)).astype(object)
    assert not np.isinf(result.drop(columns=categories).to_numpy()).any()
    assert all(result[c].map(type).eq(str).all() for c in categories)
    return result


def frame_hash(x):
    return {'rows': len(x), 'columns': list(x.columns), 'dtypes': [str(t) for t in x.dtypes],
        'pandas_row_hash_sha256': ah(pd.util.hash_pandas_object(x, index=False).to_numpy())}


def control(fold, raw, plan):
    fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    use = fm & np.isfinite(raw.heating_energy.to_numpy()) & raw.heating_energy.gt(0)
    paths = plan['controls'][fold]; meta = read(ROOT / paths['manifest'])
    for k, a in [('fit_ids_sha256', raw.loc[fm, 'id'].to_numpy()),
                 ('fit_labels_sha256', raw.loc[fm, 'heating_energy'].to_numpy()),
                 ('valid_ids_sha256', raw.loc[vm, 'id'].to_numpy()),
                 ('positive_fit_ids_sha256', raw.loc[use, 'id'].to_numpy()),
                 ('positive_target_sha256', raw.loc[use, 'heating_energy'].to_numpy(float))]:
        assert ah(a) == meta[k], k
    ids = raw.loc[vm, 'id'].to_numpy(); np.testing.assert_array_equal(ids, np.load(ROOT / paths['ids']))
    p, q = [np.load(ROOT / paths[k]) for k in ['probability', 'quantiles']]
    assert p.shape == (len(ids),) and q.shape == (len(ids), 3) and np.isfinite(q).all()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    baseline = original.final(p, q)
    np.testing.assert_array_equal(baseline, np.load(ROOT / paths['baseline']))
    return fm, vm, use, ids, p, q, baseline


def selfcheck():
    result = original.selfcheck()
    x = pd.DataFrame({'household_id': pd.Categorical([1, 2, None]), 'value': [1., np.nan, 2.]})
    before = x.copy(deep=True); z = transform(x, list(x), ['household_id'])
    assert z.household_id.tolist() == ['1', '2', 'nan'] and np.isnan(z.value.iloc[1])
    pd.testing.assert_frame_equal(x, before)
    a = transform(pd.DataFrame({'household_id': [999], 'value': [np.nan]}), list(x), ['household_id'])
    assert a.household_id.tolist() == ['999'] and np.isnan(a.value.iloc[0])
    bad = x.copy(); bad.loc[0, 'value'] = np.inf
    try: transform(bad, list(x), ['household_id'])
    except AssertionError: pass
    else: raise AssertionError('Infinity must be rejected')
    p = np.array([0., .1, .5, .50001, 1.]); old = np.tile([2., 6., 10.], (5, 1)); new = old.copy(); new[:, 2] = [-50, 60, 5, 100, 1]
    np.testing.assert_array_equal(original.final(p, new)[p <= .5], original.final(p, old)[p <= .5])
    result.update(categorical_missing_fixed_token=True, numerical_nan_preserved=True,
        unknown_household_is_unmodified_string_no_target_lookup=True, transform_immutable=True,
        numerical_infinity_rejected=True, replacement_does_not_change_p_le_half_zeros=True)
    return result


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/q50.cbm'))
    recipe = read(ROOT / 'experiments/recipes/frozen_v4.json'); spec = recipe['components'][original.KEY]
    assert spec['rounds'] == {'classifier': 580, '0.1': 91, '0.3': 299, '0.5': 538}
    assert len(spec['features']) == 139 and not any(c.startswith('future_') or c in ['year_sin', 'year_cos'] for c in spec['features'])
    assert recipe['targets']['heating_energy'] == {'members': [{'component': original.KEY, 'weight': 1.}], 'local_weight': 0, 'zero_threshold': 0, 'cap': 60}
    assert recipe['neural']['weights'][2] == 0
    audit = read(original.OUT / 'independent_audit.json'); assert audit['passed'] and read(original.OUT / 'replay_audit.json')['passed']
    assert read(ROOT / 'optimized/conditional_confidence_candidate/independent_audit.json')['audit_passed']
    plan = {'features': spec['features'], 'categorical_features': spec['categorical_features'], 'controls': {f: original.controls(f) for f in FOLDS}}
    raw, x = original.load_data(plan); preflight = {}
    for fold in FOLDS:
        fm, vm, use, ids, p, q, baseline = control(fold, raw, plan)
        preflight[fold] = {'positive_rows': int(use.sum()), 'query_rows': len(ids), 'all_original_control_fit_cohorts_and_baseline_exact': True}
    files = [Path(__file__), Path(original.__file__), ROOT / 'experiments/recipes/frozen_v4.json',
        ROOT / 'experiments/v9_catboost_four_state.py', ROOT / 'experiments/global_search.py',
        original.OUT / 'plan.json', original.OUT / 'independent_audit.json', original.OUT / 'replay_audit.json',
        ROOT / 'optimized/conditional_confidence_candidate/production_plan.json',
        ROOT / 'optimized/conditional_confidence_candidate/independent_audit.json',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [original.CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold, paths in plan['controls'].items():
        files += [ROOT / p for p in paths.values()]
        folder = ROOT / ('experiments/results/hurdle/thermal_noannual/models/april' if fold == 'april' else 'experiments/results/optimization_v9/heating_normalized/september/models')
        files += [folder / (f'heating_energy_{k}.txt' if fold == 'april' else ('shared_classifier.txt' if k == 'classifier' else f'control_{k}.txt')) for k in ['classifier', 'q0.1', 'q0.3']]
    plan.update({'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'A symmetric-tree categorical CatBoost positive heating median can complement the frozen LightGBM occurrence and lower conditional quantiles.',
        'history': 'Earlier global direct CatBoost MAE included zeros, used base features/depth8/held early stopping; v9 CatBoost was fan four-state. Neither tested this positive-only 139-feature q.5 head. The existing LightGBM538->1076 q.5 branch was rejected for insufficient gain. Repeated folds are adaptive checks, not untouched holdouts.',
        'parameters': PARAMETERS, 'folds': FOLDS, 'baseline': 'S11 heating is unchanged original frozen-v4 heating, including original580/91/299/538 heads and nearest-quarter decoding.',
        'fit_scope': 'All finite strictly positive heating targets in months strictly before evaluation month. Other actual target columns never enter Pool/features. No eval_set, held labels, early stop, weights, category-prior preprocessing or grid.',
        'transform': 'Original ordered139 covariates; categorical household_id/schedule_code/schedule_kind -> object str(value), missing -> nan string; numerical NaN retained, infinity rejected. CatBoost handles categories inside training Pool; unknown eval identities get native fallback.',
        'replacement': 'Replace only raw q[:,2] with fixed CatBoost q.5. Keep original probability and raw q.1/q.3; original maximum(q,0), sort3, zero-mass median interpolation, clip60, nearest.25. Sorting can change the effective lower ranks when quantiles cross; no claim that decoded lower knots are unchanged.',
        'other_targets': 'S11 indoor/cooling/fan held exactly fixed. In particular the accepted fan mechanism keeps its ORIGINAL heating p/q distribution; do not feed this new heating q.5 into fan integration.',
        'model_contract': '1000 actual CatBoost trees, depth6 fixed. Save CBM, first raw predictions, all actual parameters, feature order/category indices; reload exact. Any runtime/model-count failure stops without parameter rescue.',
        'execution_order': list(FOLDS), 'gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'heating_weight': .2},
        'failure_policy': 'April necessary nonworse failure stops September. Complete two folds if April passes; no new blend, rounds, depth or objective after scores.',
        'confirmation_if_pass': {'separate_source_plan_review_required': True, 'winter_fit_months': [4,5,6,7,8,9], 'winter_month': 2, 'winter_delta_le': 0., 'forward_months': [3,5,7,8], 'forward_improved_ge': 3, 'forward_mean_delta_lt': 0., 'each_forward_delta_le': .01, 'same_winter_Q1_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
        'cost_estimate': 'Two sequential1000-tree scalar heads on39655/60828positive rows,3CPUthreads; roughly minutes per head, no GPU. Actual timing will be recorded.',
        'limitations': ['Positive q.5 replacement cannot fix p<=.5 false zeros.', 'Leaf quantiles and categorical priors do not guarantee cold extrapolation.', 'Different model architecture and its native category processing are tested together.'],
        'versions': versions(), 'preflight': preflight, 'selfcheck': selfcheck(), 'production_eligible': False,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}})
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = read(OUT / 'plan.json')['declared_utc']
    save(OUT / 'plan.json', plan); save(OUT / 'selfcheck.json', plan['selfcheck'])
    print('PREPARED_NO_FIT', sha(OUT / 'plan.json'), 'SOURCE', sha(__file__), preflight, flush=True)


def run(replay=False):
    plan = read(OUT / 'plan.json'); verify(plan)
    import catboost
    from catboost import CatBoostRegressor, Pool
    if replay:
        def forbidden(*a, **k): raise AssertionError('Replay forbids CatBoost training')
        CatBoostRegressor.fit = forbidden; catboost.train = forbidden
    raw, x = original.load_data(plan); reports = {}
    for fold in plan['execution_order']:
        fm, vm, use, ids, p, q, baseline = control(fold, raw, plan)
        labels = raw.loc[use, 'heating_energy'].to_numpy(float)
        fit = transform(x.loc[use], plan['features'], plan['categorical_features'])
        query = transform(x.loc[vm], plan['features'], plan['categorical_features'])
        contract = {'plan_sha256': sha(OUT / 'plan.json'), 'parameters': PARAMETERS,
            'all_fit_ids_sha256': ah(raw.loc[fm, 'id'].to_numpy()), 'all_fit_heating_labels_sha256': ah(raw.loc[fm, 'heating_energy'].to_numpy()),
            'positive_fit_ids_sha256': ah(raw.loc[use, 'id'].to_numpy()), 'positive_labels_sha256': ah(labels),
            'positive_rows': len(labels), 'query_ids_sha256': ah(ids), 'fit_transformed_features': frame_hash(fit), 'query_transformed_features': frame_hash(query),
            'features': plan['features'], 'categories': plan['categorical_features'], 'no_held_labels_in_training': True}
        d = OUT / fold; d.mkdir(parents=True, exist_ok=True); modelpath = d / 'q50.cbm'; predpath = d / 'first_q50.npy'; started = time.monotonic()
        query_pool = Pool(query, cat_features=plan['categorical_features'])
        if not replay:
            assert not any(p.exists() for p in [modelpath, predpath, d / 'manifest.json']), 'No overwrite or implicit resume'
            print('FIT', fold, 'positive heating q.5', len(labels), '1000/depth6/3threads', flush=True)
            train_pool = Pool(fit, labels, cat_features=plan['categorical_features'])
            model = CatBoostRegressor(**PARAMETERS); model.fit(train_pool, verbose=200)
            first = model.predict(query_pool, thread_count=3); model.save_model(str(modelpath))
            assert model.tree_count_ == 1000
            actual = model.get_all_params(); array(predpath, first, False); del model, train_pool; gc.collect()
            save(d / 'manifest.json', {'contract': contract, 'model_sha256': sha(modelpath), 'prediction_sha256': sha(predpath), 'actual_all_parameters': actual, 'actual_tree_count': 1000})
        meta = read(d / 'manifest.json'); assert meta['contract'] == contract and sha(modelpath) == meta['model_sha256'] and sha(predpath) == meta['prediction_sha256']
        model = CatBoostRegressor(); model.load_model(str(modelpath))
        assert model.tree_count_ == 1000 and model.feature_names_ == plan['features']
        assert model.get_cat_feature_indices() == [plan['features'].index(c) for c in plan['categorical_features']]
        assert model.get_all_params() == meta['actual_all_parameters']
        newq = model.predict(query_pool, thread_count=3); np.testing.assert_array_equal(newq, np.load(predpath)); assert np.isfinite(newq).all()
        candidate_q = q.copy(); candidate_q[:, 2] = newq
        candidate = original.final(p, candidate_q)
        np.testing.assert_array_equal(candidate_q[:, :2], q[:, :2]); np.testing.assert_array_equal(candidate[p <= .5], baseline[p <= .5])
        assert np.isfinite(candidate).all() and ((candidate >= 0) & (candidate <= 60)).all()
        for name, a in [('ids', ids), ('probability', p), ('original_quantiles', q), ('catboost_q50', newq), ('candidate_quantiles', candidate_q), ('baseline', baseline), ('candidate', candidate), ('positive_fit_ids', raw.loc[use, 'id'].to_numpy()), ('positive_fit_labels', labels)]: array(d / f'{name}.npy', a, replay)
        # Held labels are first accessed after the candidate is fully saved.
        y = raw.loc[vm, 'heating_energy'].to_numpy(float); observed = np.isfinite(y); temperature = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
        report = {}
        for name, mask in {'overall': observed, 'cold_lt50': observed & (temperature < 50), 'extreme_le30': observed & (temperature <= 30), 'truth_positive': observed & (y > 0)}.items():
            if not mask.any(): continue
            a, b = [float(np.abs(y[mask] - z[mask]).mean()) for z in [baseline, candidate]]
            report[name] = {'rows': int(mask.sum()), 'S11_heating_mae': a, 'candidate_mae': b, 'heating_delta': b-a, 'weighted_delta': .2*(b-a)}
        save(d / 'metrics.json', report); reports[fold] = report['overall']; verify(plan)
        if not replay: save(d / 'timing.json', {'fit_save_reload_predict_seconds': time.monotonic()-started})
        print(fold, json.dumps(report['overall']), flush=True); del model, fit, query, query_pool; gc.collect()
        if fold == 'april' and report['overall']['heating_delta'] > 0: break
    delta = {k: v['heating_delta'] for k, v in reports.items()}; mean = .2*float(np.mean(list(delta.values())))
    selection = {'passed': len(delta) == 2 and max(delta.values()) <= 0 and mean <= -.001,
        'completed_folds': list(delta), 'heating_deltas_vs_S11': delta, 'mean_weighted_delta': mean,
        'production_eligible': False, 'confirmation_not_run': True, 'plan_sha256': sha(OUT / 'plan.json')}
    save(OUT / 'selection.json', selection)
    if replay: save(OUT / 'replay_audit.json', {'passed': True, 'training_calls_forbidden': True, 'saved_models_predictions_arrays_metrics_exact': True, 'folds': list(delta)})
    print(json.dumps(selection), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay']); args = parser.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.mode == 'replay')
