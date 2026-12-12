"""One fixed classifier feature: categorical 48-slot clock for fan states.

The conditional quantiles, legacy base and accepted S09 CDF pooling are reused.
This file runs development only; no confirmation, full fit or submission.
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
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v9_distribution_pool as pool
from experiments.v7_fan_four_mass import classes

OUT = ROOT / 'experiments/results/optimization_v10/fan_clock_category'
CACHE = ROOT / 'experiments/cache'
OLD = ROOT / 'experiments/results/optimization_v7/fan_four_mass'
FOLDS = {'april': 4, 'september': 9}
NEW = 'clock_slot_category'
TRAIN_CALLS = 0


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def ahash(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, f'Immutable file changed: {path}'
    else:
        path.write_text(text)


def array(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        np.testing.assert_array_equal(np.load(path), value)
    else:
        np.save(path, value)


def clock_slot(timestamps):
    """Only supplied timestamps are accepted; no labels, history or profiles."""
    ts = pd.Series(timestamps)
    assert ts.notna().all() and ts.dt.minute.isin([0, 30]).all()
    assert ts.dt.second.eq(0).all() and ts.dt.microsecond.eq(0).all()
    return (ts.dt.hour*2+ts.dt.minute.floordiv(30)).to_numpy(dtype='int32')


def load_features():
    raw = pd.read_pickle(CACHE / 'train.pkl')
    x = pd.read_pickle(CACHE / 'train_features.pkl')
    extra = pd.read_pickle(CACHE / 'extra_features_train.pkl')
    thermal = pd.read_pickle(CACHE / 'thermal_features_train.pkl')
    assert raw.index.equals(x.index) and x.index.equals(extra.index) and x.index.equals(thermal.index)
    x = pd.concat([x, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)
    assert list(x.columns) == read(OLD / 'plan.json')['features'] and NEW not in x
    x[NEW] = clock_slot(raw.timestamp)
    return raw, x


def input_paths(fold):
    original = OLD / 'development' / fold
    return {'ids': original / 'ids.npy', 'old_probability': original / 'probability.npy',
        'quantiles': original / 'quantiles.npy', 'base_ids': pool.BASE / f'{fold}_id.npy',
        'base_probability': pool.BASE / f'{fold}_fan_energy_probability.npy',
        'base_quantiles': pool.BASE / f'{fold}_fan_energy_quantiles.npy',
        'baseline': pool.OUT / 'development' / fold / 'cdf75.npy'}


def load_control(fold, ids):
    values = {name: np.load(path) for name, path in input_paths(fold).items()}
    np.testing.assert_array_equal(values['ids'], ids)
    np.testing.assert_array_equal(values['base_ids'], ids)
    assert values['old_probability'].shape == (len(ids), 4)
    assert values['quantiles'].shape == (len(ids), 5)
    assert values['base_probability'].shape == (len(ids),)
    assert values['base_quantiles'].shape == (len(ids), 3)
    np.testing.assert_array_equal(pool.processed(pool.pooled_median(
        values['base_probability'], values['base_quantiles'], values['old_probability'], values['quantiles'])),
        values['baseline'])
    return values


def selfcheck():
    ts = pd.Series(pd.date_range('2017-01-01', periods=8, freq='30min', tz='UTC'))
    expected = np.arange(8, dtype='int32')
    np.testing.assert_array_equal(clock_slot(ts), expected)
    np.testing.assert_array_equal(clock_slot(ts + pd.Timedelta(days=40)), expected)
    order = [7, 0, 2, 6, 3, 4, 5, 1]
    np.testing.assert_array_equal(clock_slot(ts.iloc[order]), expected[order])
    wrap = pd.Series(pd.date_range('2017-01-01 23:00', periods=4, freq='30min', tz='UTC'))
    np.testing.assert_array_equal(clock_slot(wrap), [46, 47, 0, 1])
    whole = pd.Series(pd.date_range('2017-01-01', periods=48, freq='30min', tz='UTC'))
    np.testing.assert_array_equal(clock_slot(whole), np.arange(48))
    try:
        clock_slot(ts + pd.Timedelta(minutes=1))
    except AssertionError:
        pass
    else:
        raise AssertionError('Off-grid timestamp accepted')
    # Independent closed-form CDF oracle for uniform conditional curves + atoms.
    rng = np.random.default_rng(20261015)
    bp = rng.uniform(0, 1, 256); p = rng.dirichlet(np.ones(4), 256)
    bq = np.tile(np.array([.1, .3, .5]) * 30, (len(p), 1))
    q = np.tile(np.array([.1, .3, .5, .7, .9]) * 30, (len(p), 1))
    got = pool.pooled_median(bp, bq, p, q)
    lo = np.zeros(len(p)); hi = np.full(len(p), 30.)
    for _ in range(70):
        mid = (lo + hi) / 2
        cdf = .25 * (1-bp + bp*mid/30) + .75 * (p[:, 0] + p[:, 1]*(mid >= 5) + p[:, 2]*mid/30)
        hi = np.where(cdf >= .5, mid, hi); lo = np.where(cdf >= .5, lo, mid)
    np.testing.assert_allclose(got, hi, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(classes([0, 5, .25, 29.75, 30]), [0, 1, 2, 2, 3])
    return {'timestamp_only_48_slots': True, 'day_shift_invariance': True, 'row_order_invariance': True,
        'off_grid_rejected': True, 'uniform_conditional_plus_atoms_independent_oracle': True,
        'oracle_max_absolute_difference': float(np.max(abs(got-hi))), 'class_order': True}


def prepare():
    original = read(OLD / 'plan.json'); checks = selfcheck()
    raw, x = load_features()
    paths = [Path(__file__), ROOT / 'experiments/v10_fan_half_hour.py', OLD / 'plan.json', ROOT / 'experiments/v9_distribution_pool.py',
        ROOT / 'experiments/results/optimization_v10/fan_half_hour/plan.json',
        ROOT / 'experiments/results/optimization_v10/fan_half_hour/development/selection.json',
        ROOT / 'experiments/results/optimization_v10/fan_half_hour/confirmation/acceptance.json',
        pool.OUT / 'plan.json', pool.OUT / 'selection.json', pool.OUT / 'confirmation/acceptance.json',
        ROOT / 'experiments/results/optimization_v10/fan_mechanism/diagnostic.json',
        ROOT / 'experiments/results/optimization_v10/fan_mechanism/phase_stability.json']
    paths += [ROOT / n for n in original['source_sha256'] if n.endswith('.py')]
    paths += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    controls = {}; rounds = {}; parameters = None
    for fold, month in FOLDS.items():
        ids = raw.loc[raw.timestamp.dt.month.eq(month), 'id'].to_numpy()
        v = load_control(fold, ids)
        old_meta = OLD / 'development' / fold / 'models/classifier.json'
        contract = read(old_meta)['contract']
        assert contract['features'] == original['features']
        assert contract['rounds'] == original['rounds'][fold]['classifier']
        if parameters is None:
            parameters = contract['parameters']
        else:
            assert parameters == contract['parameters']
        rounds[fold] = contract['rounds']
        paths += [old_meta, *input_paths(fold).values()]
        controls[fold] = {'rows': len(ids), 'ids_sha256': ahash(ids),
            'baseline_sha256': sha(input_paths(fold)['baseline']), 'S09_CDF_replay_exact': True}
    assert rounds == {'april': 196, 'september': 432}
    assert parameters['num_threads'] == 3 and parameters['feature_fraction'] == .9
    for filename in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']:
        key = f'experiments/cache/{filename}'
        assert sha(ROOT / key) == original['source_sha256'][key]
    assert read(pool.OUT / 'selection.json')['selected'] == 'cdf75'
    assert read(pool.OUT / 'confirmation/acceptance.json')['production_eligible']
    plan = {'hypothesis': 'Categorical half-hour clock lets a tree split arbitrary sets of daily operating slots, including recurring ventilation, without repeated numeric hour thresholds.',
        'candidate_count': 1, 'added_feature': NEW, 'feature_definition': '(UTC hour*2 + minute//30).astype(int32), declared categorical',
        'old_features': original['features'], 'features': list(x.columns), 'categorical_features': [*original['categorical_features'], NEW],
        'parameters': parameters, 'rounds': rounds, 'class_labels': original['class_labels'],
        'development': FOLDS, 'fit_scope': 'Only rows strictly before validation month, finite fan labels only.',
        'other_target_fit_inputs': False, 'early_stopping': False,
        'baseline': 'Accepted same-fold S09 cdf75 arrays; unchanged legacy base and five four-state quantile heads.',
        'decoder': 'Unmodified S09 pooled_median:25% baseCDF+75%new four-stateCDF, left median, clip0..30, nearest.25.',
        'gates': {'both_fan_deltas_le': 0., 'mean_equal_month_weighted_delta_le': -.001},
        'failure_policy': 'Complete both fixed development folds, then reject on any failed gate; no weight, round or feature rescue.',
        'confirmation_policy': {'requires': 'Development gates, no-fit replay and independent raw score audit pass.',
            'order': ['winter', 'march', 'may', 'july', 'august'], 'winter_fit_months': [4, 5, 6, 7, 8, 9],
            'winter_gate_before_forward': 'fan delta <=0; otherwise stop without forward folds.',
            'classifier_rounds': 432, 'forward_fit': 'Strictly prior months', 'each_forward_le': .01,
            'mean_forward_lt': 0., 'minimum_forward_improving': 3,
            'Q1': 'Only after all five pass: same winter checkpoint, aggregate delta<0 and each month<=.01.',
            'separate_source_and_control_freeze_required': True},
        'limitations': ['Hour already contains minute/60: representational hypothesis, not new information.',
            'Adding a feature changes feature_fraction sampling; do not attribute every change causally to clock grouping.',
            'Clock categories are supplied metadata, not target-derived schedules; changing category treatment changes tree split capacity.',
            'Inherited S09 upper-tail assumption and repeatedly used validation limitations remain.'],
        'versions': {'lightgbm': lgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
        'selfcheck': checks, 'baseline_preflight': controls,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}}
    destination = OUT / 'plan.json'
    plan['declared_utc'] = read(destination)['declared_utc'] if destination.exists() else datetime.now(timezone.utc).isoformat()
    save(destination, plan); save(OUT / 'selfcheck.json', checks)
    print(json.dumps({'prepared': True, 'plan_sha256': sha(destination), 'source_sha256': sha(__file__),
        'features': len(x.columns), 'baseline_preflight': controls}, indent=2), flush=True)


def fit_classifier(fit, evaluation_ids, x, xv, plan, rounds, folder, replay=False):
    global TRAIN_CALLS
    folder.mkdir(parents=True, exist_ok=True)
    assert list(x.columns) == list(xv.columns) == plan['features']
    yall = fit.fan_energy.to_numpy(dtype=float); observed = np.isfinite(yall); labels = classes(yall[observed])
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'parameters': plan['parameters'], 'rounds': rounds,
        'features': plan['features'], 'categorical_features': plan['categorical_features'],
        'fit_ids_sha256': ahash(fit.id.to_numpy()), 'fit_fan_labels_sha256': ahash(yall),
        'observed_mask_sha256': ahash(observed), 'head_fit_ids_sha256': ahash(fit.id.to_numpy()[observed]),
        'head_class_labels_sha256': ahash(labels), 'evaluation_ids_sha256': ahash(evaluation_ids),
        'fit_clock_sha256': ahash(x[NEW].to_numpy()), 'evaluation_clock_sha256': ahash(xv[NEW].to_numpy()),
        'observed_rows': int(observed.sum()), 'class_counts': np.bincount(labels, minlength=4).tolist(),
        'no_validation_dataset': True}
    model_path = folder / 'classifier.txt'; meta_path = folder / 'classifier.json'
    if replay:
        meta = read(meta_path); assert meta['contract'] == contract
        assert sha(model_path) == meta['model_sha256']
    else:
        assert not model_path.exists() and not meta_path.exists(), 'Refusing model overwrite or implicit resume'
        started = time.monotonic()
        dataset = lgb.Dataset(x.loc[observed], label=labels, categorical_feature=plan['categorical_features'])
        TRAIN_CALLS += 1
        model = lgb.train(plan['parameters'], dataset, num_boost_round=rounds)
        first = model.predict(xv, num_threads=3)
        model.save_model(str(model_path)); del model
    model = lgb.Booster(model_file=str(model_path))
    assert model.feature_name() == plan['features'] and model.num_trees() == 4 * rounds
    prediction = model.predict(xv, num_threads=3)
    assert prediction.shape == (len(xv), 4) and np.isfinite(prediction).all()
    assert ((prediction >= 0) & (prediction <= 1)).all()
    np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-12, rtol=0)
    if not replay:
        np.testing.assert_array_equal(prediction, first)
        save(meta_path, {'contract': contract, 'model_sha256': sha(model_path), 'num_trees': model.num_trees(),
            'prediction_sha256': ahash(prediction), 'save_reload_max_absolute_difference': 0.,
            'seconds': time.monotonic()-started})
    else:
        assert ahash(prediction) == meta['prediction_sha256']
    return prediction


def score(frame, baseline, candidate):
    y = frame.fan_energy.to_numpy(dtype=float); obs = np.isfinite(y)
    masks = {'overall': obs, 'cold_lt50': obs & frame.Outdoor_Temperature.lt(50).to_numpy(),
        'cold_le30': obs & frame.Outdoor_Temperature.le(30).to_numpy(),
        'truth_zero': y == 0, 'truth_five': y == 5, 'truth_thirty': y == 30,
        'truth_other_interior': (y > 0) & (y < 30) & (y != 5),
        'minute00': obs & frame.timestamp.dt.minute.eq(0).to_numpy(),
        'minute30': obs & frame.timestamp.dt.minute.eq(30).to_numpy(),
        'HVAC_idle_diagnostic_only': obs & frame.cooling_energy.eq(0).to_numpy() & frame.heating_energy.eq(0).to_numpy()}
    result = {}
    for name, use in masks.items():
        if not use.any():
            continue
        before, after = [float(abs(y[use] - p[use]).mean()) for p in [baseline, candidate]]
        result[name] = {'rows': int(use.sum()), 'baseline_mae': before, 'candidate_mae': after,
            'fan_delta': after-before, 'weighted_delta': .2*(after-before)}
    return result


def verify(plan):
    assert plan['versions'] == {'lightgbm': lgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    for filename, digest in plan['source_sha256'].items():
        assert sha(ROOT / filename) == digest, filename


def run(replay=False):
    plan = read(OUT / 'plan.json'); verify(plan)
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Clock-category replay forbids fitting')
        lgb.train = forbidden
    raw, x = load_features(); assert list(x.columns) == plan['features']
    reports = {}
    for fold, month in plan['development'].items():
        fm = raw.timestamp.dt.month.lt(month); vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm, ['id', 'fan_energy']].reset_index(drop=True)
        valid = raw.loc[vm].reset_index(drop=True); ids = valid.id.to_numpy()
        control = load_control(fold, ids); destination = OUT / 'development' / fold
        print('CLOCK_CATEGORY', fold, 'fit', len(fit), 'evaluation', len(valid), 'replay', replay, flush=True)
        p = fit_classifier(fit, ids, x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True),
            plan, plan['rounds'][fold], destination / 'models', replay)
        candidate = pool.processed(pool.pooled_median(control['base_probability'], control['base_quantiles'], p, control['quantiles']))
        assert np.isfinite(candidate).all() and ((candidate >= 0) & (candidate <= 30)).all()
        assert np.equal(candidate*4, np.rint(candidate*4)).all()
        report = score(valid, control['baseline'], candidate); reports[fold] = report
        for name, value in [('ids', ids), ('probability', p), ('candidate', candidate), ('baseline', control['baseline'])]:
            array(destination / f'{name}.npy', value)
        save(destination / 'metrics.json', report)
        files = sorted(p for p in destination.rglob('*') if p.is_file() and p.name != 'integrity.json')
        save(destination / 'integrity.json', {'files_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files}})
        print(fold, json.dumps(report['overall']), flush=True)
    ds = [reports[f]['overall']['fan_delta'] for f in FOLDS]
    gates = {'both_nonworse': all(v <= 0 for v in ds), 'mean_weighted_le_minus001': .2*float(np.mean(ds)) <= -.001}
    selection = {'passed': all(gates.values()), 'gates': gates, 'deltas': dict(zip(FOLDS, ds)),
        'mean_weighted_delta': .2*float(np.mean(ds)), 'plan_sha256': sha(OUT / 'plan.json'),
        'confirmation_scored': False, 'next_action': 'Freeze winter-first confirmation only after independent audit' if all(gates.values()) else 'REJECT; no rescue or CSV'}
    save(OUT / 'development/selection.json', selection); verify(plan)
    if replay:
        assert TRAIN_CALLS == 0
        save(OUT / 'predict_only_audit.json', {'passed': True, 'training_calls': TRAIN_CALLS,
            'all_models_arrays_metrics_selection_exact': True, 'plan_sha256': sha(OUT / 'plan.json'),
            'selection_sha256': sha(OUT / 'development/selection.json')})
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    args = parser.parse_args()
    if args.mode == 'selfcheck':
        print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare':
        prepare()
    else:
        run(args.mode == 'replay')
