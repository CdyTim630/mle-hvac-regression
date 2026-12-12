"""One fixed candidate: half-hour parity in the five interior fan heads.

S10 four-state classifier and legacy-base distribution are immutable controls.
Only original 141 -> 142 feature quantile models are fit, with the original
cohort, parameters and round counts. No confirmation or production here.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import os
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v10_fan_half_hour as m

OUT = ROOT / 'experiments/results/optimization_v10/fan_quantile_half_hour'
OLD = m.OLD
S10 = m.OUT
LEVELS = [.1, .3, .5, .7, .9]
FOLDS = {'april': 4, 'september': 9}
COUNTS = {'april': {'0.1': 449, '0.3': 1082, '0.5': 918, '0.7': 1559, '0.9': 515},
    'september': {'0.1': 448, '0.3': 1063, '0.5': 4140, '0.7': 2000, '0.9': 1599}}
sha, ahash, read, save, array = m.sha, m.ahash, m.read, m.save, m.array
TRAIN_CALLS = 0


def old_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def interior(y):
    y = np.asarray(y)
    return np.isfinite(y) & (y > 0) & (y < 30) & (y != 5)


def paths(fold):
    v = m.input_paths(fold)
    return {'ids': v['ids'], 'base_ids': v['base_ids'], 'q': v['quantiles'],
        'bp': v['base_probability'], 'bq': v['base_quantiles'],
        'p': S10 / 'development' / fold / 'probability.npy',
        'baseline': S10 / 'development' / fold / 'candidate.npy'}


def control(fold, ids):
    for p, digest in read(S10 / 'development' / fold / 'integrity.json')['files_sha256'].items(): assert sha(ROOT / p) == digest, p
    values = {k: np.load(p) for k, p in paths(fold).items()}
    for k in ['ids', 'base_ids']: np.testing.assert_array_equal(values[k], ids)
    np.testing.assert_array_equal(ids, np.load(S10 / 'development' / fold / 'ids.npy'))
    for k, shape in [('p', (len(ids), 4)), ('q', (len(ids), 5)), ('bp', (len(ids),)), ('bq', (len(ids), 3))]:
        assert values[k].shape == shape and np.isfinite(values[k]).all()
    assert (values['p'] >= 0).all() and ((values['bp'] >= 0) & (values['bp'] <= 1)).all()
    np.testing.assert_allclose(values['p'].sum(axis=1), 1., rtol=0, atol=1e-12)
    rebuilt = m.pool.processed(m.pool.pooled_median(values['bp'], values['bq'], values['p'], values['q']))
    np.testing.assert_array_equal(rebuilt, values['baseline'])
    return values


def old_contract(fold, alpha, fit, ids, old_features):
    folder = OLD / 'development' / fold / 'models'; head = f'q{alpha}'
    meta = read(folder / f'{head}.json'); c = meta['contract']; use = interior(fit.fan_energy.to_numpy())
    assert c['plan_sha256'] == sha(OLD / 'plan.json')
    assert c['features'] == old_features and m.NEW not in old_features
    assert c['rounds'] == COUNTS[fold][str(alpha)] and c['head_training_rows'] == int(use.sum())
    assert c['fit_ids_sha256'] == old_hash(fit.id.to_numpy()) and c['fit_labels_sha256'] == old_hash(fit.fan_energy.to_numpy())
    assert c['head_fit_ids_sha256'] == old_hash(fit.loc[use, 'id'].to_numpy())
    assert c['head_fit_labels_sha256'] == old_hash(fit.loc[use, 'fan_energy'].to_numpy())
    assert c['evaluation_ids_sha256'] == old_hash(ids) and c['no_validation_dataset']
    assert sha(folder / f'{head}.txt') == meta['model_sha256']
    assert sha(folder / f'{head}_first_prediction.npy') == meta['prediction_sha256']
    return c


def selfcheck():
    result = m.selfcheck()
    np.testing.assert_array_equal(interior([np.nan, -1, 0, .25, 5, 29.75, 30, 31, np.inf]), [False, False, False, True, False, True, False, False, False])
    result['finite_interior_excludes_0_5_30'] = True
    result['original_quantile_order'] = LEVELS
    return result


def prepare():
    assert not list(OUT.glob('development/*/models/*.txt'))
    old = read(OLD / 'plan.json'); s10 = read(S10 / 'plan.json'); checks = selfcheck()
    assert read(S10 / 'predict_only_audit.json')['passed']
    assert read(S10 / 'independent_development_audit.json')['audit_passed']
    assert read(S10 / 'confirmation/acceptance.json')['production_eligible']
    raw, x = m.load_features(); assert list(x.columns) == old['features'] + [m.NEW]
    pinned = [Path(__file__), Path(m.__file__), OLD / 'plan.json', S10 / 'plan.json',
        S10 / 'predict_only_audit.json', S10 / 'independent_development_audit.json', S10 / 'confirmation/acceptance.json',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    pinned += [ROOT / p for p in s10['source_sha256']]
    parameters, before = {}, {}
    for fold, month in FOLDS.items():
        fit = raw.loc[raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
        ids = raw.loc[raw.timestamp.dt.month.eq(month), 'id'].to_numpy()
        v = control(fold, ids); pinned += list(paths(fold).values())
        pinned += [S10 / 'development' / fold / f for f in ['ids.npy', 'integrity.json']]
        for alpha in LEVELS:
            c = old_contract(fold, alpha, fit, ids, old['features'])
            assert c['categorical_features'] == old['categorical_features'] and c['parameters']['alpha'] == alpha
            if str(alpha) in parameters: assert parameters[str(alpha)] == c['parameters']
            else: parameters[str(alpha)] = c['parameters']
            pinned += [OLD / 'development' / fold / 'models' / f'q{alpha}{suffix}' for suffix in ['.txt', '.json', '_first_prediction.npy']]
        before[fold] = {'rows': len(ids), 'interior_fit_rows': int(interior(fit.fan_energy.to_numpy()).sum()),
            'S10_CDF_reconstruction_exact': True, 'original_head_IDs_labels_contract_exact': True}
    assert list(parameters) == [str(k) for k in LEVELS]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Explicit timestamp parity can improve the conditional interior fan distribution, independently of the already accepted S10 classifier parity.',
        'features': list(x.columns), 'old_features': old['features'], 'categorical_features': old['categorical_features'],
        'added_feature': m.NEW, 'feature_definition': '(UTC timestamp.minute == 30).astype(float32)',
        'levels': LEVELS, 'parameters_by_level': parameters, 'rounds': COUNTS, 'development': FOLDS,
        'fit_scope': 'Strictly earlier months; finite 0 < fan < 30 and fan != 5 only, identical old five-head cohort.',
        'unchanged': 'S10 four-state probabilities, old legacy-base probability/3q and CDF mixing .25base+.75fourstate.',
        'decoder': 'Unsorted raw columns in .1/.3/.5/.7/.9 order; original CDF code clips and sorts knots, lower median then clip0..30 and nearest.25.',
        'no_validation_dataset_early_stopping_or_target_features': True, 'threads': 3, 'execution': 'Sequential heads, April then September.',
        'pre_fit_control': 'Reload all five old141 checkpoints on current evaluation features and require exact saved raw quantiles, before any new head fit for that fold.',
        'gates_vs_S10': {'each_fan_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001},
        'failure_policy': 'April fan delta >0 stops September. Otherwise complete fixed September and reject if either development gate fails; no weight/count/feature rescue.',
        'confirmation_policy': {'requires': 'Development gates plus forbidden-fit replay plus independent rawCSV/CDF audit.',
            'separate_source_plan_freeze': True, 'rounds': COUNTS['september'], 'order': ['winter', 'march', 'may', 'july', 'august', 'Q1'],
            'winter_fit': 'April through September', 'winter_fan_delta_le': 0., 'forward_fit': 'Strictly prior months',
            'each_forward_fan_delta_le': .01, 'forward_improved_ge': 3, 'mean_forward_weighted_delta_lt': 0.,
            'Q1': 'Same winter five checkpoints; aggregate fan delta<0, every month<=.01, February exact.'},
        'limitations': ['Hour already includes minute/60; no new exogenous information.',
            'Adding one column changes feature_fraction=.9 subsampling; changes cannot be attributed solely to parity.',
            'No exact prefix expectation for changed feature dimensionality; old141 checkpoints alone must reproduce old controls.',
            'Repeatedly used temporal folds are not untouched holdouts. Old conditional upper/lower tail assumptions persist.'],
        'versions': {'lightgbm': lgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
        'selfcheck': checks, 'baseline_preflight': before,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(pinned))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = read(OUT / 'plan.json')['declared_utc']
    save(OUT / 'plan.json', plan); save(OUT / 'selfcheck.json', checks)
    print('PREPARED', sha(OUT / 'plan.json'), sha(__file__), before, flush=True)


def original_replay(fold, fit, ids, xv, control_values, plan):
    for j, alpha in enumerate(LEVELS):
        c = old_contract(fold, alpha, fit, ids, plan['old_features'])
        assert c['parameters'] == plan['parameters_by_level'][str(alpha)]
        folder = OLD / 'development' / fold / 'models'
        booster = lgb.Booster(model_file=str(folder / f'q{alpha}.txt'))
        assert booster.feature_name() == plan['old_features'] and booster.num_trees() == COUNTS[fold][str(alpha)]
        predicted = booster.predict(xv[plan['old_features']], num_threads=3)
        np.testing.assert_array_equal(predicted, control_values['q'][:, j])
        np.testing.assert_array_equal(predicted, np.load(folder / f'q{alpha}_first_prediction.npy'))
    return {'all_five_original141_checkpoints_exact_raw_control_columns': True, 'before_new_fit': True}


def head(alpha, fold, fit, ids, x, xv, plan, replay):
    global TRAIN_CALLS
    use = interior(fit.fan_energy.to_numpy()); labels = fit.loc[use, 'fan_energy'].to_numpy()
    params = plan['parameters_by_level'][str(alpha)]; rounds = plan['rounds'][fold][str(alpha)]
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'features': plan['features'], 'categorical_features': plan['categorical_features'],
        'parameters': params, 'rounds': rounds, 'fit_ids_sha256': ahash(fit.id.to_numpy()),
        'fit_fan_labels_sha256': ahash(fit.fan_energy.to_numpy()), 'interior_mask_sha256': ahash(use),
        'head_fit_ids_sha256': ahash(fit.loc[use, 'id'].to_numpy()), 'head_labels_sha256': ahash(labels),
        'evaluation_ids_sha256': ahash(ids), 'fit_parity_sha256': ahash(x[m.NEW].to_numpy()),
        'evaluation_parity_sha256': ahash(xv[m.NEW].to_numpy()), 'rows': int(use.sum()), 'no_validation_dataset': True}
    folder = OUT / 'development' / fold / 'models'; folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'q{alpha}.txt'; meta_path = path.with_suffix('.json'); predpath = folder / f'q{alpha}_prediction.npy'
    if replay:
        meta = read(meta_path); assert meta['contract'] == contract and sha(path) == meta['model_sha256']
        assert sha(predpath) == meta['prediction_sha256']
    else:
        assert not any(p.exists() for p in [path, meta_path, predpath]), 'No overwrite/resume'
        start = time.monotonic(); print('FIT', fold, alpha, len(labels), rounds, flush=True)
        ds = lgb.Dataset(x.loc[use], label=labels, categorical_feature=plan['categorical_features'])
        TRAIN_CALLS += 1; booster = lgb.train(params, ds, num_boost_round=rounds)
        direct = booster.predict(xv, num_threads=3); booster.save_model(str(path)); del booster, ds
    booster = lgb.Booster(model_file=str(path))
    assert booster.feature_name() == plan['features'] and booster.num_trees() == rounds
    assert booster.params['objective'] == 'quantile' and float(booster.params['alpha']) == alpha
    prediction = booster.predict(xv, num_threads=3); assert prediction.shape == (len(ids),) and np.isfinite(prediction).all()
    if replay: np.testing.assert_array_equal(prediction, np.load(predpath))
    else:
        np.testing.assert_array_equal(prediction, direct); array(predpath, prediction)
        save(meta_path, {'contract': contract, 'model_sha256': sha(path), 'prediction_sha256': sha(predpath),
            'save_reload_exact': True, 'seconds': time.monotonic()-start})
    return prediction


def verify(plan):
    assert plan['versions'] == {'lightgbm': lgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p


def run(replay=False):
    plan = read(OUT / 'plan.json'); verify(plan)
    if replay:
        def forbidden(*a, **k): raise AssertionError('Quantile parity replay forbids fitting')
        lgb.train = forbidden
    raw, features = m.load_features(); assert list(features.columns) == plan['features']
    reports = {}
    for fold, month in FOLDS.items():
        fm = raw.timestamp.dt.month.lt(month); vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm].reset_index(drop=True); valid = raw.loc[vm].reset_index(drop=True); ids = valid.id.to_numpy()
        x, xv = [features.loc[take].reset_index(drop=True) for take in [fm, vm]]
        values = control(fold, ids); d = OUT / 'development' / fold
        if replay: assert all((d / f'{k}.npy').exists() for k in ['ids', 'quantiles', 'candidate', 'baseline', 'raw_candidate'])
        checks = original_replay(fold, fit, ids, xv, values, plan); save(d / 'original_control_replay.json', checks)
        q = np.column_stack([head(alpha, fold, fit, ids, x, xv, plan, replay) for alpha in LEVELS])
        pred = m.pool.pooled_median(values['bp'], values['bq'], values['p'], q); candidate = m.pool.processed(pred)
        assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 30)).all()
        for k, a in [('ids', ids), ('quantiles', q), ('raw_candidate', pred), ('candidate', candidate), ('baseline', values['baseline'])]: array(d / f'{k}.npy', a)
        report = m.score(valid, values['baseline'], candidate); reports[fold] = report; save(d / 'metrics.json', report)
        files = sorted(p for p in d.rglob('*') if p.is_file() and p.name != 'integrity.json')
        save(d / 'integrity.json', {'files_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files}})
        print(fold, report['overall'], flush=True)
        if fold == 'april' and report['overall']['fan_delta'] > 0: break
    delta = {f: r['overall']['fan_delta'] for f, r in reports.items()}
    mean = .2 * float(np.mean(list(delta.values())))
    passed = len(delta) == 2 and all(v <= 0 for v in delta.values()) and mean <= -.001
    save(OUT / 'development/selection.json', {'passed': passed, 'evaluated_folds': list(delta), 'fan_deltas_vs_S10': delta,
        'mean_weighted_delta': mean, 'April_failfast_triggered': len(delta) == 1, 'plan_sha256': sha(OUT / 'plan.json'),
        'confirmation_scored': False, 'production_eligible': False, 'next_action': 'Separate confirmation freeze after independent audit' if passed else 'REJECT; no rescue/fullfit/CSV'})
    verify(plan)
    if replay:
        assert TRAIN_CALLS == 0
        save(OUT / 'predict_only_audit.json', {'passed': True, 'training_calls': 0, 'models_arrays_metrics_selection_exact': True,
            'plan_sha256': sha(OUT / 'plan.json'), 'evaluated_folds': list(delta)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay']); a = p.parse_args()
    if a.mode == 'selfcheck': print(selfcheck())
    elif a.mode == 'prepare': prepare()
    else: run(a.mode == 'replay')
