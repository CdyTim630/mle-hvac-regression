"""Focused raw-cohort/native-contract/mode/CDF audit; no fitting libraries."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_fan_conditional_math as prior_math
OUT = ROOT/'experiments/results/optimization_v12/indoor_mode_distribution'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def read(path): return json.loads(Path(path).read_text())


def run(fold):
    assert not any(k in sys.modules for k in ['lightgbm', 'torch', 'catboost', 'xgboost'])
    plan = read(OUT/'plan.json'); d = OUT/fold
    for p, h in plan['source_sha256'].items(): assert sha(ROOT/p) == h, p
    assert read(d/'replay.json')['lightgbm_train_forbidden']
    raw = pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',
                      usecols=['id', 'timestamp', 'indoor_temperature', 'cooling_energy', 'heating_energy'],
                      dtype={k: 'float32' for k in ['indoor_temperature', 'cooling_energy', 'heating_energy']})
    raw['timestamp'] = pd.to_datetime(raw.timestamp, utc=True)
    month = {'april': 4, 'september': 9}[fold]
    prefix, query = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    selected = raw.loc[prefix, ['indoor_temperature', 'cooling_energy', 'heating_energy']]
    fit = selected.index[np.isfinite(selected.to_numpy()).all(axis=1)]
    assert raw.loc[prefix, 'timestamp'].max() < raw.loc[query, 'timestamp'].min()
    load = lambda name: np.load(d/f'{name}.npy')
    np.testing.assert_array_equal(load('fit_ids'), raw.loc[fit, 'id'].to_numpy())
    np.testing.assert_array_equal(load('ids'), raw.loc[query, 'id'].to_numpy())
    assert set(load('fit_ids')).isdisjoint(load('ids'))
    mode = (raw.loc[fit, 'cooling_energy'].to_numpy() > 0).astype(np.int8)
    mode += 2*(raw.loc[fit, 'heating_energy'].to_numpy() > 0).astype(np.int8)
    np.testing.assert_array_equal(load('fit_modes'), mode)
    cache = ROOT/'experiments/cache'
    parts = [pd.read_pickle(cache/n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(p.index.equals(raw.index) for p in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['original_spec']['features']]
    def anchor(part):
        a = part.thermal_tau72_gain10_state.to_numpy(copy=True)
        mid = ((part.Indoor_CoolSetpoint+part.Indoor_HeatSetpoint)/2).to_numpy()
        missing = np.isnan(a); a[missing] = mid[missing]; a[np.isnan(a)] = 72.
        return a
    labels = raw.loc[fit, 'indoor_temperature'].to_numpy()-anchor(x.loc[fit])
    np.testing.assert_array_equal(load('residual_labels'), labels)
    av = anchor(x.loc[query]); np.testing.assert_array_equal(load('query_anchor'), av)
    contract = read(d/'contract.json')
    lower, upper = float(labels.min()), float(labels.max())
    assert contract['residual_bounds'] == [lower, upper]
    xf = x.loc[fit].copy(); xf['fit_HVAC_mode'] = mode
    assert ah(xf.to_numpy()) == contract['fit_design_sha256']
    assert np.bincount(mode, minlength=4).tolist() == contract['fit_mode_counts']
    for m in range(4):
        xv = x.loc[query].copy(); xv['fit_HVAC_mode'] = np.int8(m)
        assert list(xv) == plan['features'] and ah(xv.to_numpy()) == contract['query_design_sha256_by_mode'][str(m)]
    expected_arrays = {'fit_ids_sha256': load('fit_ids'), 'query_ids_sha256': load('ids'),
                       'fit_modes_sha256': mode, 'fit_labels_sha256': labels, 'query_original_anchor_sha256': av,
                       'predicted_mode_weights_sha256': load('mode_weights'), 'old_component_sha256': load('old_component'),
                       'baseline_sha256': load('baseline'), 'coefficient_sha256': load('coefficient')}
    assert contract['plan_sha256'] == sha(OUT/'plan.json')
    for k, a in expected_arrays.items(): assert ah(a) == contract[k], k
    q = load('conditional_quantiles'); n = len(av)
    assert q.shape == (n, 4, 5) and np.isfinite(q).all()
    for j, alpha in enumerate([.1, .3, .5, .7, .9]):
        path = d/f'q{alpha}.txt'; meta = read(d/f'q{alpha}_manifest.json')
        assert meta['model_sha256'] == sha(path) and meta['first_prediction_sha256'] == ah(q[:, :, j])
        c = meta['contract']; assert c == dict(contract, alpha=alpha, parameters=dict(
            plan['original_spec']['parameters'], objective='quantile', metric='quantile', alpha=alpha, num_threads=3))
        assert c['rounds'] == 1800 and c['categorical_features'] == plan['original_spec']['categorical_features']+['fit_HVAC_mode']
        text = path.read_text(); assert text.count('\nTree=') == 1800
        names = next(line for line in text.splitlines() if line.startswith('feature_names='))
        assert names.removeprefix('feature_names=').split() == plan['features']
    # Independent earlier complete energy-curve segmentation, rather than the
    # candidate's new closed mode-mass formula.
    energy = {}
    for target, entries in plan['energy_sources'][fold].items():
        np.testing.assert_array_equal(load('ids'), np.load(ROOT/entries['ids']['path']))
        energy[target] = [np.load(ROOT/entries[k]['path']) for k in ['p', 'q']]
    expected_w = np.empty((n, 4))
    for first in range(0, n, 4096):
        sl = slice(first, min(first+4096, n)); count = len(av[sl])
        pieces = prior_math.segments(*[a[sl] for a in energy['cooling']],
                                    *[a[sl] for a in energy['heating']], np.zeros(count, int), np.zeros(count, int))
        position = pieces['table'] % 25
        modes = np.where(position < 15, position//5+1, 0)
        for m in range(4): expected_w[sl, m] = np.bincount(pieces['row'], weights=pieces['weight']*(modes == m), minlength=count)
    w = load('mode_weights')
    np.testing.assert_allclose(w, expected_w, atol=2e-15, rtol=0)
    # Reuse the independently structured Fraction event-sweep oracle already
    # checked synthetically before fitting, without importing the runner.
    source = ROOT/'experiments/v12_indoor_mode_distribution.py'
    tree = ast.parse(source.read_text())
    fn = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'scalar_inverse']
    assert len(fn) == 1
    scope = {'np': np}; exec(compile(ast.Module(body=fn, type_ignores=[]), str(source), 'exec'), scope)
    indices = np.unique(np.r_[np.linspace(0, n-1, min(n, 64), dtype=int),
                             [np.argmin(w[:, m]) for m in range(4)], [np.argmax(w[:, m]) for m in range(4)]])
    oracle = np.array([scope['scalar_inverse'](q[i], w[i], lower, upper) for i in indices])
    median = load('mixture_residual_median')
    np.testing.assert_allclose(median[indices], oracle, atol=2e-11, rtol=0)
    np.testing.assert_array_equal(load('new_component'), av+median)
    base = ROOT/'experiments/results'
    np.testing.assert_array_equal(load('old_component'), np.load(base/f'global/thermal_residual/{fold}_indoor_temperature.npy'))
    np.testing.assert_array_equal(load('baseline'), np.load(base/f'neural/{fold}_frozen_v3_development.npy')[:, 0])
    coefficient = .75*.75*(1-.1*np.load(base/f'per_household/fixed220/{fold}_available.npy')[:, 0])
    np.testing.assert_array_equal(load('coefficient'), coefficient)
    np.testing.assert_array_equal(load('candidate'), load('baseline')+coefficient*(load('new_component')-load('old_component')))
    assert np.isfinite(load('candidate')).all()
    truth = raw.loc[query, 'indoor_temperature'].to_numpy(float); finite = np.isfinite(truth)
    a, b = [float(np.abs(truth[finite]-load(k)[finite]).mean()) for k in ['baseline', 'candidate']]
    metrics = {'baseline_indoor_mae': a, 'candidate_indoor_mae': b, 'indoor_delta': b-a,
               'weighted_delta': .4*(b-a), 'observed_rows': int(finite.sum())}
    assert metrics == read(d/'metrics.json')
    if (OUT/'selection.json').exists():
        deltas = {f: read(OUT/f/'metrics.json')['indoor_delta'] for f in ['april', 'september'] if (OUT/f/'metrics.json').exists()}
        mean = .4*float(np.mean(list(deltas.values())))
        assert read(OUT/'selection.json') == {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
            'deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False}
    report = {'passed': True, 'fold': fold, 'source_sha256': sha(__file__), 'plan_sha256': sha(OUT/'plan.json'),
              'raw_joint_finite_prefix_cohort_modes_labels_and_anchors_exact': True,
              'all142column_fit_and4query_mode_designs_exact': True,
              'all5native1800head_hash_feature_and_saved_output_contracts_exact': True,
              'original_energy_full_segment_mode_mass_max_error': float(np.abs(expected_w-w).max()),
              'reused_independent_rational_scalar_CDF_oracle_cases': len(indices),
              'scalar_median_max_error': float(np.abs(median[indices]-oracle).max()),
              'fixed_ensemble_blend_and_rawCSV_metrics_exact': True,
              'fit_rows': len(fit), 'query_rows': n, 'metrics': metrics}
    path = OUT/f'independent_{fold}_audit.json'
    text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if path.exists(): assert path.read_text() == text
    else: path.write_text(text)
    print(text, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=['april', 'september'], default='april')
    run(parser.parse_args().fold)
