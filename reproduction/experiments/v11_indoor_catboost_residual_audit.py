"""Independent raw-label cohort, saved residual/blend and MAE verification."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v11/indoor_catboost_residual'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


def run(fold):
    assert not any(name in sys.modules for name in ['torch', 'lightgbm', 'catboost'])
    plan = read(OUT / 'plan.json'); d = OUT / fold
    assert plan['candidate_count'] == 1 and plan['parameters']['iterations'] == 2000
    assert plan['parameters']['depth'] == 8 and plan['parameters']['loss_function'] == 'MAE'
    assert plan['parameters']['thread_count'] == 3
    for p, h in plan['source_sha256'].items():
        assert sha(ROOT / p) == h, p
    raw = pd.read_csv(ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv',
                      usecols=['id', 'timestamp', 'household_id', 'indoor_temperature'],
                      dtype={'indoor_temperature': 'float32'})
    raw['timestamp'] = pd.to_datetime(raw.timestamp, utc=True)
    month = {'april': 4, 'september': 9}[fold]
    fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    use = fm & np.isfinite(raw.indoor_temperature.to_numpy(float))
    assert raw.loc[fm, 'timestamp'].max() < raw.loc[vm, 'timestamp'].min()
    def a(name):
        return np.load(d / f'{name}.npy')
    np.testing.assert_array_equal(a('finite_fit_ids'), raw.loc[use, 'id'].to_numpy())
    np.testing.assert_array_equal(a('fit_T'), raw.loc[use, 'indoor_temperature'].to_numpy(float))
    np.testing.assert_array_equal(a('ids'), raw.loc[vm, 'id'].to_numpy())
    assert set(a('finite_fit_ids')).isdisjoint(a('ids'))
    cache = ROOT / 'experiments/cache'
    parts = [pd.read_pickle(cache / p) for p in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    parts[1] = parts[1].loc[:, ~parts[1].columns.str.startswith('future_')]
    x = pd.concat(parts, axis=1)
    assert list(x) == plan['features'] and len(x.columns) == 141
    cache_raw = pd.read_pickle(cache / 'train.pkl')
    np.testing.assert_array_equal(cache_raw.id.to_numpy(), raw.id.to_numpy())
    for mask, name in [(use, 'fit_anchor'), (vm, 'query_anchor')]:
        xx = x.loc[mask]; z = xx['thermal_tau72_gain10_state'].to_numpy(float).copy()
        mid = ((xx.Indoor_CoolSetpoint + xx.Indoor_HeatSetpoint)/2).to_numpy(float)
        z[np.isnan(z)] = mid[np.isnan(z)]; z[np.isnan(z)] = 72.
        np.testing.assert_array_equal(a(name), z)
    np.testing.assert_array_equal(a('fit_residual'), a('fit_T') - a('fit_anchor'))
    np.testing.assert_array_equal(a('new_residual'), a('first_residual'))
    np.testing.assert_array_equal(a('component'), a('new_residual') + a('query_anchor'))
    old = ROOT / f'experiments/results/neural/{fold}_frozen_v3_development.npy'
    np.testing.assert_array_equal(a('baseline'), np.load(old)[:, 0])
    np.testing.assert_array_equal(a('candidate'), .75*a('baseline') + .25*a('component'))
    assert all(np.isfinite(a(n)).all() for n in ['fit_T', 'fit_anchor', 'fit_residual', 'query_anchor', 'new_residual', 'component', 'baseline', 'candidate'])
    meta = read(d / 'manifest.json'); contract = meta['contract']
    assert sha(d / 'model.cbm') == meta['model_sha256'] and sha(d / 'first_residual.npy') == meta['first_prediction_sha256']
    assert meta['actual_trees'] == 2000 and contract['plan_sha256'] == sha(OUT / 'plan.json')
    for key, value in [('all_fit_ids_hash', raw.loc[fm, 'id'].to_numpy()),
                       ('finite_fit_ids_hash', a('finite_fit_ids')), ('finite_T_labels_hash', a('fit_T')),
                       ('fit_anchor_hash', a('fit_anchor')), ('fit_residual_hash', a('fit_residual')),
                       ('query_ids_hash', a('ids')), ('query_anchor_hash', a('query_anchor')),
                       ('baseline_hash', a('baseline'))]:
        assert contract[key] == ah(value), key
    for mask, key in [(use, 'fit_transformed_features'), (vm, 'query_transformed_features')]:
        z = x.loc[mask].copy()
        for c in ['household_id', 'schedule_code', 'schedule_kind']:
            z[c] = z[c].astype(object).map(lambda v: 'nan' if pd.isna(v) else str(v)).astype(object)
        h = {'rows': len(z), 'columns': list(z), 'dtypes': [str(t) for t in z.dtypes],
             'row_hash_sha256': ah(pd.util.hash_pandas_object(z, index=False).to_numpy())}
        assert contract[key] == h
    assert read(d / 'replay.json')['passed']
    truth = raw.loc[vm, 'indoor_temperature'].to_numpy(float); obs = np.isfinite(truth)
    # The original pipeline explicitly parses target columns as float32.
    # Parse raw CSV the same way; require exact equality with cached labels.
    cached_truth = cache_raw.loc[vm, 'indoor_temperature'].to_numpy(float)
    assert str(cache_raw.indoor_temperature.dtype) == 'float32'
    np.testing.assert_array_equal(cached_truth, truth)
    np.testing.assert_array_equal(np.isfinite(cached_truth), obs)
    b, c, component = [float(np.abs(cached_truth[obs]-a(n)[obs]).mean()) for n in ['baseline', 'candidate', 'component']]
    metrics = {'baseline_indoor_mae': b, 'candidate_indoor_mae': c, 'indoor_delta': c-b,
        'weighted_delta': .4*(c-b), 'component_indoor_mae': component,
        'observed_query_rows': int(obs.sum()), 'finite_fit_rows': int(use.sum())}
    assert metrics == read(d / 'metrics.json')
    if (OUT / 'selection.json').exists():
        results = {f: read(OUT / f / 'metrics.json')['indoor_delta'] for f in ['april', 'september'] if (OUT / f / 'metrics.json').exists()}
        mean = .4*float(np.mean(list(results.values())))
        expected = {'passed': len(results) == 2 and max(results.values()) <= 0 and mean <= -.001,
                    'deltas': results, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False}
        assert expected == read(OUT / 'selection.json')
    record = {'passed': True, 'fold': fold, 'source_sha256': sha(__file__), 'plan_sha256': sha(OUT / 'plan.json'),
        'raw_CSV_fit_and_query_cohorts_exact': True, 'raw_CSV_T_float32_parse_matches_original_pipeline_exact': True,
        'all_transformed_feature_hashes_anchors_residuals_blends_metrics_exact': True,
        'native_model_reload_training_forbidden_replay_present': True,
        'finite_fit_rows': int(use.sum()), 'query_rows': int(vm.sum()), 'metric': metrics}
    save(OUT / f'independent_{fold}_audit.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=['april', 'september'], default='april')
    run(parser.parse_args().fold)
