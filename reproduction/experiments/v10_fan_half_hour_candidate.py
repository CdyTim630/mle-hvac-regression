"""Produce/replay the independently confirmed half-hour fan classifier.

One full-train 432-round classifier; unchanged S09 test q/base and non-fan CSV
field bytes. Prepare freezes inputs without fitting or creating a submission.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_fan_half_hour as m
import numpy as np
import pandas as pd

OUT = ROOT / 'optimized/half_hour_candidate'
SOURCE = ROOT / 'submission_v9_cdf_pool.csv'
OUTPUT = ROOT / 'submission_v10_half_hour.csv'
BASE = ROOT / 'optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base'
FOUR = ROOT / 'optimized/four_mass_candidate/test'
S09 = ROOT / 'optimized/cdf_pool_candidate'
CONFIRM = m.OUT / 'confirmation'


def sources():
    return {'base_ids': BASE / 'prediction_ids.npy', 'four_ids': FOUR / 'prediction_ids.npy',
        'base_probability': BASE / 'probability.npy', 'base_quantiles': BASE / 'quantiles.npy',
        'probability': FOUR / 'probability.npy', 'quantiles': FOUR / 'quantiles.npy',
        'baseline': S09 / 'fan.npy'}


def load_test_features(spec):
    raw = pd.read_pickle(m.CACHE / 'test.pkl')
    x = pd.read_pickle(m.CACHE / 'test_features.pkl')
    extra = pd.read_pickle(m.CACHE / 'extra_features_test.pkl')
    thermal = pd.read_pickle(m.CACHE / 'thermal_features_test.pkl')
    assert raw.index.equals(x.index) and x.index.equals(extra.index) and x.index.equals(thermal.index)
    assert not any(name in raw.columns for name in ['indoor_temperature', 'cooling_energy', 'heating_energy', 'fan_energy'])
    x = pd.concat([x, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)
    assert list(x.columns) == spec['old_features'] and m.NEW not in x
    x[m.NEW] = m.half_hour_slot(raw.timestamp)
    assert list(x.columns) == spec['features'] and len(x.columns) == 142
    ids = raw.id.to_numpy()
    assert len(ids) == 883200 and len(np.unique(ids)) == len(ids)
    assert set(raw.timestamp.dt.month.unique()) == {10, 11, 12}
    return raw, x


def controls(ids):
    values = {name: np.load(path) for name, path in sources().items()}
    for name in ['base_ids', 'four_ids']:
        np.testing.assert_array_equal(values[name], ids)
    n = len(ids)
    for name, shape in [('base_probability', (n,)), ('base_quantiles', (n, 3)),
                        ('probability', (n, 4)), ('quantiles', (n, 5)), ('baseline', (n,))]:
        assert values[name].shape == shape and np.isfinite(values[name]).all(), name
    bp, p = values['base_probability'], values['probability']
    assert ((bp >= 0) & (bp <= 1)).all() and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(values['baseline'], m.pool.processed(m.pool.pooled_median(
        bp, values['base_quantiles'], p, values['quantiles'])))
    frame = pd.read_csv(SOURCE, float_precision='round_trip')
    assert list(frame.columns) == ['id', 'indoor_temperature', 'cooling_energy', 'heating_energy', 'fan_energy']
    np.testing.assert_array_equal(frame.id.to_numpy(), ids)
    np.testing.assert_array_equal(frame.fan_energy.to_numpy(), values['baseline'])
    assert np.isfinite(frame.iloc[:, 1:].to_numpy()).all() and (frame.iloc[:, 2:].to_numpy() >= 0).all()
    return values, frame


def prepare():
    spec = m.read(m.OUT / 'plan.json'); m.verify(spec)
    assert m.read(m.OUT / 'development/selection.json')['passed']
    assert m.read(m.OUT / 'independent_development_audit.json')['audit_passed']
    accepted = m.read(CONFIRM / 'acceptance.json')
    replay = m.read(CONFIRM / 'predict_only_audit.json')
    independent = m.read(CONFIRM / 'independent_audit.json')
    assert accepted['production_eligible'] and replay['passed'] and replay['training_calls'] == 0
    assert independent['audit_passed'] and independent['production_eligible']
    assert m.read(S09 / 'replay_audit.json')['independent_process_csv_bytes_exact']
    test, xt = load_test_features(spec); values, frame = controls(test.id.to_numpy())
    files = [Path(__file__), Path(m.__file__), m.OUT / 'plan.json',
        m.OUT / 'development/selection.json', m.OUT / 'predict_only_audit.json',
        m.OUT / 'independent_development_audit.json', CONFIRM / 'plan.json',
        CONFIRM / 'acceptance.json', CONFIRM / 'predict_only_audit.json', CONFIRM / 'independent_audit.json',
        CONFIRM / 'Q1/metrics.json', SOURCE, m.CACHE / 'test.pkl',
        m.CACHE / 'test_features.pkl', m.CACHE / 'extra_features_test.pkl', m.CACHE / 'thermal_features_test.pkl',
        S09 / 'production_plan.json', S09 / 'production_audit.json', S09 / 'replay_audit.json',
        S09 / 'independent_production_audit.json',
        ROOT / 'optimized/four_mass_candidate/production_plan.json',
        ROOT / 'optimized/four_mass_candidate/independent_full_audit.json']
    files += list(sources().values())
    plan = {'candidate': 'Standalone confirmed half-hour feature; one full-train classifier.',
        'development_plan_sha256': m.sha(m.OUT / 'plan.json'),
        'confirmation_plan_sha256': m.sha(CONFIRM / 'plan.json'),
        'candidate_csv': str(OUTPUT.relative_to(ROOT)), 'baseline_csv': str(SOURCE.relative_to(ROOT)),
        'baseline_public_score': 1.62832, 'new_classifier_fits': 1, 'classifier_rounds': 432,
        'features': spec['features'], 'parameters': spec['parameters'], 'versions': spec['versions'],
        'training_scope': 'All supplied train rows, classifier uses finite fan labels only; no validation dataset.',
        'feature_scope': 'Original 141 features excluding future_ extras plus timestamp minute==30; test has no targets.',
        'decoder': 'Unmodified S09:25% legacy baseCDF +75% new4stateCDF; unchanged5conditionalq; lower median, nearest.25.',
        'other_targets': 'Source S09 ID and other 3 target field bytes preserved exactly.',
        'replay': 'Independent process, lgb.train forbidden; same saved classifier and exact probabilities/arrays/CSV bytes.',
        'preflight': {'rows': len(test), 'features': len(xt.columns), 'IDs_sha256': m.ahash(test.id.to_numpy()),
            'old_CDF_and_S09_csv_exact': True, 'test_half_hour_sha256': m.ahash(xt[m.NEW].to_numpy())},
        'source_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in sorted(set(files))},
        'limitations': ['Repeated temporal validation, not an independent holdout.',
            'Q1 retrospective only66households; January +0.00694286 and July +0.00517891 fan deltas within preset +0.01 gates.',
            'Winter improvement only0.00096265 fanMAE; no guarantee of Public or Private improvement.',
            'Original fixed quantile upper-tail interpolation retained.']}
    path = OUT / 'production_plan.json'
    plan['declared_utc'] = m.read(path)['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    m.save(path, plan)
    print('PRODUCTION_PREPARED_NO_FIT', m.sha(path), flush=True)


def verify(plan, spec):
    m.verify(spec)
    assert plan['development_plan_sha256'] == m.sha(m.OUT / 'plan.json')
    assert plan['confirmation_plan_sha256'] == m.sha(CONFIRM / 'plan.json')
    assert plan['features'] == spec['features'] and plan['parameters'] == spec['parameters']
    assert plan['versions'] == spec['versions'] and plan['classifier_rounds'] == 432
    for name, digest in plan['source_sha256'].items():
        assert m.sha(ROOT / name) == digest, name


def csv_write_or_verify(destination, ids, fan):
    existing = destination.exists()
    with SOURCE.open('rb') as source, destination.open('rb' if existing else 'wb') as output:
        header = source.readline()
        assert header.rstrip(b'\r\n') == b'id,indoor_temperature,cooling_energy,heating_energy,fan_energy'
        if existing:
            assert output.readline() == header
        else:
            output.write(header)
        rows = 0
        for rows, line in enumerate(source, 1):
            assert rows <= len(ids) and int(line.split(b',', 1)[0]) == ids[rows-1]
            text = line.rsplit(b',', 1)[0] + f',{fan[rows-1]:.2f}\n'.encode('ascii')
            if existing:
                assert output.readline() == text, rows
            else:
                output.write(text)
        assert rows == len(ids)
        if existing:
            assert output.read(1) == b''
    with SOURCE.open('rb') as source, destination.open('rb') as output:
        for left, right in zip_longest(source, output):
            assert left is not None and right is not None
            assert left.rsplit(b',', 1)[0] == right.rsplit(b',', 1)[0]


def run(replay=False):
    spec = m.read(m.OUT / 'plan.json'); plan = m.read(OUT / 'production_plan.json'); verify(plan, spec)
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Production replay forbids training')
        m.lgb.train = forbidden
    else:
        assert not OUTPUT.exists(), 'Refusing overwrite of production CSV'
    train, x = m.load_features(); test, xt = load_test_features(spec); ids = test.id.to_numpy()
    assert len(train) == 1315200 and set(train.timestamp.dt.month.unique()) == set(range(1, 10))
    assert train.id.is_unique and not np.isin(train.id.to_numpy(), ids).any()
    values, baseline_frame = controls(ids)
    print('PRODUCTION_HALF_HOUR', len(train), len(test), 'replay', replay, flush=True)
    probability = m.fit_classifier(train[['id', 'fan_energy']], ids, x, xt, spec,
        plan['classifier_rounds'], OUT / 'models', replay)
    assert m.TRAIN_CALLS == (0 if replay else 1)
    fan = m.pool.processed(m.pool.pooled_median(values['base_probability'], values['base_quantiles'], probability, values['quantiles']))
    assert np.isfinite(fan).all() and ((fan >= 0) & (fan <= 30)).all()
    assert np.equal(fan*4, np.rint(fan*4)).all()
    for name, value in [('ids', ids), ('probability', probability), ('fan', fan), ('baseline', values['baseline'])]:
        m.array(OUT / f'{name}.npy', value)
    destination = OUT / 'submission_replay.csv' if replay else OUTPUT
    csv_write_or_verify(destination, ids, fan)
    check = pd.read_csv(destination, float_precision='round_trip')
    np.testing.assert_array_equal(check.iloc[:, :4].to_numpy(), baseline_frame.iloc[:, :4].to_numpy())
    np.testing.assert_array_equal(check.fan_energy.to_numpy(), fan)
    assert np.isfinite(check.iloc[:, 1:].to_numpy()).all() and (check.iloc[:, 2:].to_numpy() >= 0).all()
    if replay:
        assert m.sha(destination) == m.sha(OUTPUT)
    files = [OUT / f'{name}.npy' for name in ['ids', 'probability', 'fan', 'baseline']]
    files += [OUT / 'models/classifier.txt', OUT / 'models/classifier.json', OUTPUT]
    m.save(OUT / 'integrity.json', {'files_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in files}})
    report = {'rows': len(ids), 'csv': str(destination.relative_to(ROOT)), 'csv_sha256': m.sha(destination),
        'production_plan_sha256': m.sha(OUT / 'production_plan.json'), 'training_calls': m.TRAIN_CALLS,
        'IDs_other3target_field_bytes_exact': True, 'all_targets_finite_HVAC_nonnegative': True,
        'fan_quarter_grid': True, 'fan_range': [float(fan.min()), float(fan.max())],
        'classifier_save_reload_probability_exact': True, 'prediction_change_is_not_accuracy': True,
        'changed_rows_vs_S09': int(np.count_nonzero(fan != values['baseline'])),
        'mean_absolute_prediction_change': float(np.mean(abs(fan-values['baseline']))),
        'monthly': {str(month): {'rows': int(test.timestamp.dt.month.eq(month).sum()),
            'changed_rows': int(np.count_nonzero(fan[test.timestamp.dt.month.eq(month)] != values['baseline'][test.timestamp.dt.month.eq(month)]))}
            for month in [10, 11, 12]}}
    if replay:
        report['replay_passed'] = True; report['CSV_bytes_equal_production'] = True
    verify(plan, spec)
    m.save(OUT / ('replay_audit.json' if replay else 'production_audit.json'), report)
    print(m.sha(destination), report['changed_rows_vs_S09'], 'replay', replay, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'replay'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.mode == 'replay')
