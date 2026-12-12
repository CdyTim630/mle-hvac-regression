"""Three warm-only heating occurrence experts for OOF sigmoid confirmation.

Exact frozen winter heating binary recipe:139 noannual features,580 rounds.
No calibration, query-label reads, model selection, scores or submissions.
Independent of the rejected fan gate and its unrun component plan.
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
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_oof_sigmoid as m

OUT = m.OUT / 'confirmation/warm_components'
CACHE = ROOT / 'experiments/cache'
RECIPE = ROOT / 'experiments/recipes/frozen_v4.json'
WINTER = ROOT / 'experiments/results/hurdle/thermal_noannual_cold_transfer/models/cold_transfer/heating_energy_classifier.txt'
FORWARD = ROOT / 'optimized/frozen_v4/march/models/heating_energy/heating_energy__hurdle_thermal_noannual'
FOLDS = {'may': 5, 'july': 7, 'august': 8}
ROUNDS = 580
sha, ah, read, save = m.sha, m.ah, m.read, m.save


def recipe():
    original = read(RECIPE)['components'][m.KEY]
    spec = {k: original[k] for k in ['target', 'features', 'categorical_features', 'parameters']}
    assert original['rounds']['classifier'] == ROUNDS
    assert spec['target'] == 'heating_energy' and len(spec['features']) == 139
    assert not any(c in spec['features'] for c in ['year_sin', 'year_cos'])
    assert spec['parameters']['objective'] == 'binary' and spec['parameters']['num_threads'] == 3
    return spec


def recipe_proof():
    spec = recipe(); ref = read(FORWARD / 'manifest.json')
    for k in ['features', 'categorical_features', 'parameters']: assert spec[k] == ref['spec'][k]
    assert ref['lightgbm'] == importlib.metadata.version('lightgbm')
    a, b = [p.read_text() for p in [WINTER, FORWARD / 'classifier.txt']]
    pa, pb = [dict(re.findall(r'^\[([^:]+): (.*)\]$', text, re.M)) for text in [a, b]]
    assert pa == pb, 'All stored native parameters, including defaults/seeds/rounds, must match'
    for k, v in spec['parameters'].items():
        assert (pa[k] == v if isinstance(v, str) else float(pa[k]) == float(v)), k
    for text in [a, b]:
        assert re.search(r'^feature_names=(.*)$', text, re.M).group(1).split() == spec['features']
        assert len(re.findall(r'^Tree=\d+$', text, re.M)) == ROUNDS
    assert int(pa['num_iterations']) == ROUNDS
    assert pa['categorical_feature'] == ','.join(str(spec['features'].index(c)) for c in spec['categorical_features'])
    return {'all_native_parameters_including_defaults_and_rounds_exact': True,
        'features_category_indices_exact': True, 'winter_sha256': sha(WINTER),
        'frozen_v4_reference_sha256': sha(FORWARD / 'classifier.txt'), 'rounds': ROUNDS}


def load_features():
    raw = pd.read_pickle(CACHE / 'train.pkl')
    parts = [pd.read_pickle(CACHE / n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in parts)
    parts[1] = parts[1].loc[:, ~parts[1].columns.str.startswith('future_')]
    return raw, pd.concat(parts, axis=1)[recipe()['features']]


def scope(raw, fold):
    month = raw.timestamp.dt.month
    fm = month.ge(4) & month.lt(FOLDS[fold]); vm = month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', 'heating_energy']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp']].reset_index(drop=True)
    assert len(fit) and len(query) and fit.timestamp.max() < query.timestamp.min()
    assert fit.timestamp.dt.month.ge(4).all() and set(fit.id).isdisjoint(query.id)
    return fm, vm, fit, query


def design_contract(x):
    return {'features': list(x), 'dtypes': [str(x[c].dtype) for c in x], 'rows': len(x), 'sha256': ah(x.to_numpy())}


def selfcheck():
    raw = pd.DataFrame({'id': np.arange(9), 'timestamp': pd.to_datetime([f'2017-{j:02d}-01' for j in range(1, 10)], utc=True),
        'heating_energy': [np.nan, 0, 1, 0, np.nan, 10, 20, 0, 60]})
    for fold, month in FOLDS.items():
        fm, vm, fit, query = scope(raw, fold)
        np.testing.assert_array_equal(fit.timestamp.dt.month, np.arange(4, month))
        poison = raw.copy(); poison.loc[~fm, 'heating_energy'] = -1e30
        _, _, other, qq = scope(poison, fold)
        pd.testing.assert_frame_equal(fit, other); pd.testing.assert_frame_equal(query, qq)
        assert list(query) == ['id', 'timestamp']
    return {'passed': True, 'synthetic_warm_prefixes_and_held_target_poison_invariance': True,
        'winter_native_recipe_proof': recipe_proof(), 'real_training_or_scores': False}


def verify():
    assert 'torch' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['spec'] == recipe() and plan['rounds'] == ROUNDS
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h, p
    assert read(m.OUT / 'selection.json')['passed']
    assert read(OUT.parent / 'forward_selection.json')['passed']
    return plan


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.txt'))
    assert read(m.OUT / 'selection.json')['passed']
    assert read(OUT.parent / 'forward_selection.json')['passed']
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    files = [Path(__file__), Path(m.__file__), OUT / 'prefit_source_review.json', m.OUT / 'plan.json', m.OUT / 'selection.json',
        RECIPE, WINTER, FORWARD / 'classifier.txt', FORWARD / 'manifest.json',
        OUT.parent / 'plan.json', OUT.parent / 'forward_selection.json',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for f in m.FIT_MONTHS:
        a, b = m.OUT / f / 'replay.json', m.OUT / f'independent_{f}_audit.json'
        assert read(a)['passed'] and read(b)['passed']; files += [a, b]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'purpose': 'Warm-only inner occurrence probabilities for the unchanged winter/Q1 OOF sigmoid calibrator.',
        'folds': {f: {'fit_months': list(range(4, month)), 'query_month': month} for f, month in FOLDS.items()},
        'spec': recipe(), 'rounds': ROUNDS, 'native_experts': 3,
        'label': 'finite heating_energy>0 within prefix; no joint C/H/F finite filtering or positive-only filtering.',
        'fit_scope': 'Apr->May, AprJun->July, AprJul->August. Never Jan-Mar labels. Target-free causal caches only,139 noannual features.',
        'runtime': 'Fixed580 rounds,3CPUthreads, no validation/earlystop. Save/reload bitwise probability checks. Explicit replay forbids lightgbm.train. Single-class or missing cohort fails closed.',
        'query_target_interface': 'IDs and timestamp only; no query targets selected. No scores in this runner.',
        'no_fan_models_or_rejected_fan_gate_plan_dependency': True,
        'native_recipe_proof': recipe_proof(), 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('WARM_HEATING_FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    plan = verify()
    import lightgbm as lgb
    if replay:
        def forbidden(*args, **kwargs): raise AssertionError('Warm expert fitting forbidden on replay')
        lgb.train = forbidden
    raw, x = load_features(); fm, vm, fit, query = scope(raw, fold)
    xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
    observed = np.isfinite(fit.heating_energy.to_numpy(float))
    y = fit.loc[observed, 'heating_energy'].gt(0).to_numpy('int8')
    assert len(y) and len(np.unique(y)) == 2
    xx = xx.loc[observed].reset_index(drop=True); ids = fit.loc[observed, 'id'].to_numpy()
    query_ids = query.id.to_numpy(); spec = plan['spec']
    contract = {'warm_plan_sha256': sha(OUT / 'plan.json'), 'fold': fold,
        'fit_months': plan['folds'][fold]['fit_months'], 'query_month': FOLDS[fold],
        'fit_ids_sha256': ah(ids), 'fit_binary_labels_sha256': ah(y),
        'fit_raw_heating_sha256': ah(fit.loc[observed, 'heating_energy'].to_numpy()),
        'fit_design': design_contract(xx), 'query_design': design_contract(xv),
        'query_ids_sha256': ah(query_ids), 'parameters': spec['parameters'],
        'categorical_features': spec['categorical_features'], 'requested_rounds': ROUNDS,
        'query_targets_read': False}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    model_path, metadata = d / 'model.txt', d / 'manifest.json'
    if not replay:
        assert not model_path.exists() and not metadata.exists()
        start = time.monotonic()
        model = lgb.train(spec['parameters'], lgb.Dataset(xx, label=y, categorical_feature=spec['categorical_features']), num_boost_round=ROUNDS)
        assert model.current_iteration() == model.num_trees() == ROUNDS
        first = model.predict(xv, num_threads=3); model.save_model(str(model_path))
        save(metadata, {'contract': contract, 'model_sha256': sha(model_path), 'actual_trees': model.num_trees(),
            'first_probability_sha256': ah(first), 'seconds': time.monotonic() - start})
        del model
    meta = read(metadata); assert meta['contract'] == contract and sha(model_path) == meta['model_sha256']
    model = lgb.Booster(model_file=str(model_path))
    assert model.feature_name() == spec['features'] and model.current_iteration() == model.num_trees() == meta['actual_trees'] == ROUNDS
    p = model.predict(xv, num_threads=3)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and ah(p) == meta['first_probability_sha256']
    if not replay: np.testing.assert_array_equal(p, first)
    for name, value in [('fit_ids', ids), ('fit_binary_labels', y), ('ids', query_ids), ('probability', p)]:
        m.array(d / f'{name}.npy', value, replay)
    if replay: save(d / 'replay.json', {'passed': True, 'lightgbm_train_forbidden': True,
        'all_model_contracts_probabilities_ids_labels_exact': True, 'query_targets_read': False})
    print('WARM_HEATING_DONE', fold, 'replay', replay, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='may'); a = p.parse_args()
    if a.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif a.mode == 'prepare': prepare()
    else: run(a.fold, a.mode == 'replay')
