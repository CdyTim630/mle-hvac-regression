"""Independent saved-artifact checker for the fixed indoor XGBoost candidate.

Pure NumPy/pandas: no native learner, candidate runner or training import.
Raw-CSV target cohorts, cached feature provenance, manual encoding, residual
labels, stored predictions, blend, MAE and per-fold gates are reconstructed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/optimization_v11/indoor_xgboost'
CACHE = ROOT/'experiments/cache'
SOURCE_SHA = 'd259160ca94a52d202f80255df6f51148eddef971492032dbcc0792e60e879a8'
CATS = ['household_id', 'schedule_code', 'schedule_kind']
FOLDS = {'april': 4, 'september': 9}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def anchor(frame):
    a = frame.thermal_tau72_gain10_state.copy()
    midpoint = (frame.Indoor_CoolSetpoint+frame.Indoor_HeatSetpoint)/2
    a = a.where(a.notna(), midpoint).fillna(72.).to_numpy('float32')
    assert np.isfinite(a).all()
    return a


def encode(frame, vocab):
    """Scalar dictionary category mapping independent of candidate get_indexer."""
    a = frame.to_numpy(dtype='float32', copy=True)
    for name in CATS:
        lookup = {value: j for j, value in enumerate(vocab[name])}
        a[:, frame.columns.get_loc(name)] = frame[name].map(lookup).to_numpy(dtype='float32')
    assert not np.isinf(a).any()
    return a


def selfcheck():
    f = pd.DataFrame({'Indoor_CoolSetpoint': np.array([76., 76., np.nan, 70.], dtype='float32'),
        'Indoor_HeatSetpoint': np.array([64., 64., 65., 60.], dtype='float32'),
        'thermal_tau72_gain10_state': np.array([71., np.nan, np.nan, 68.], dtype='float32'),
        'household_id': [1, 4, 8, 4], 'schedule_code': [-1, 0, 3, 0], 'schedule_kind': [0, 1, 3, 1]})
    np.testing.assert_array_equal(anchor(f), np.array([71., 70., 72., 68.], dtype='float32'))
    vocab = {c: sorted(int(z) for z in f[c].unique()) for c in CATS}
    q = f.iloc[:2].copy(); q.loc[q.index[0], CATS] = 999
    encoded = encode(q, vocab)
    assert np.isnan(encoded[0, -3:]).all()
    np.testing.assert_array_equal(encoded[1, -3:], [1., 1., 1.])
    np.testing.assert_array_equal(encode(f.iloc[::-1], vocab)[::-1], encode(f, vocab))
    labels = np.array([73., np.nan, 74., 69.], dtype='float32'); finite = np.isfinite(labels)
    residual = labels[finite]-anchor(f)[finite]
    np.testing.assert_array_equal(residual, np.array([2., 2., 1.], dtype='float32'))
    baseline = np.array([70., 71., 72.]); expert = np.array([72., 71., 70.])
    np.testing.assert_array_equal(.75*baseline+.25*expert, np.array([70.5, 71., 71.5]))
    assert not any(name in sys.modules for name in ['xgboost', 'lightgbm', 'torch', 'catboost'])
    return {'passed': True, 'synthetic_only': True, 'anchor_fallback_order': True,
        'manual_category_unknown_nan_and_permutation': True, 'finite_residual_and_fixed_blend': True}


def audit(fold):
    assert not any(name in sys.modules for name in ['xgboost', 'lightgbm', 'torch', 'catboost'])
    plan = read(OUT/'plan.json'); plan_sha = sha(OUT/'plan.json')
    assert plan['source_sha256']['experiments/v11_indoor_xgboost.py'] == SOURCE_SHA
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT/name) == digest, name
    assert plan['candidate_count'] == 1 and plan['rounds'] == 1800
    assert plan['categorical_features'] == CATS
    features = read(ROOT/'experiments/recipes/neural_frozen_v1.json')['features']
    assert len(features) == 141 and plan['features'] == features
    assert not any(c.startswith('future_') for c in features)
    assert plan['gates'] == {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .4}
    replay = read(OUT/fold/'replay.json')
    assert replay == {'passed': True, 'xgboost_train_forbidden': True, 'all_predictions_metrics_exact': True}
    # Source reader uses float32 labels. Preserve those rounded values before
    # conversion to float64 for scoring and before computing float32 residuals.
    cols = ['id', 'timestamp', 'indoor_temperature']
    raw = pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv', usecols=cols,
                      dtype={'id': 'int64', 'indoor_temperature': 'float32'})
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    cache_raw = pd.read_pickle(CACHE/'train.pkl')
    pd.testing.assert_frame_equal(raw[cols], cache_raw[cols], check_exact=True)
    assert raw.id.is_unique
    parts = [pd.read_pickle(CACHE/name) for name in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[features]
    month = FOLDS[fold]; fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    fit, query = raw.loc[fm].reset_index(drop=True), raw.loc[vm].reset_index(drop=True)
    xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
    assert fit.timestamp.max() < query.timestamp.min() and not fit.id.isin(query.id).any()
    finite = np.isfinite(fit.indoor_temperature.to_numpy(float))
    vocab = {c: sorted(int(v) for v in xx[c].unique()) for c in CATS}
    xa, va = encode(xx.loc[finite], vocab), encode(xv, vocab)
    fa, qa = anchor(xx)[finite], anchor(xv)
    labels = fit.loc[finite, 'indoor_temperature'].to_numpy('float32')-fa
    ids, fit_ids = query.id.to_numpy(), fit.loc[finite, 'id'].to_numpy()
    baseline_dir = ROOT/'experiments/results/neural'
    np.testing.assert_array_equal(ids, np.load(baseline_dir/f'residual_mlp_long/{fold}_ids.npy'))
    baseline = np.load(baseline_dir/f'{fold}_frozen_v3_development.npy')[:, 0].astype('float64')
    d = OUT/fold; manifest = read(d/'manifest.json'); contract = manifest['contract']
    expected = {'plan_sha256': plan_sha, 'fold': fold, 'fit_ids_sha256': ah(fit_ids),
        'fit_residual_labels_sha256': ah(labels), 'fit_encoded_design_sha256': ah(xa), 'query_encoded_design_sha256': ah(va),
        'fit_anchor_sha256': ah(fa), 'query_anchor_sha256': ah(qa), 'query_ids_sha256': ah(ids),
        'vocabulary': vocab, 'features': features, 'parameters': plan['parameters'], 'rounds': 1800,
        'baseline_sha256': ah(baseline), 'query_targets_read_for_fit': False}
    assert contract == expected
    assert read(d/'vocabulary.json') == vocab
    assert manifest['actual_rounds'] == 1800 and manifest['model_sha256'] == sha(d/'model.ubj')
    config = read(d/'native_config.json')['learner']
    assert config['objective']['name'] == 'reg:absoluteerror'
    booster = config['gradient_booster']
    assert int(booster['gbtree_model_param']['num_trees']) == 1800
    assert booster['gbtree_train_param']['tree_method'] == 'hist'
    assert int(config['learner_model_param']['num_feature']) == 141
    assert int(config['generic_param']['nthread']) == 3 and config['generic_param']['device'] == 'cpu'
    assert int(config['generic_param']['seed']) == 20261008
    tree = booster['tree_train_param']; assert tree['grow_policy'] == 'depthwise'
    for name in ['eta', 'max_depth', 'min_child_weight', 'max_bin', 'subsample', 'colsample_bytree',
                 'lambda', 'max_cat_to_onehot', 'max_cat_threshold']:
        np.testing.assert_allclose(float(tree[name]), plan['parameters'][name], rtol=5e-8, atol=1e-10)
    residual = np.load(d/'raw_residual.npy')
    assert residual.shape == qa.shape and np.isfinite(residual).all()
    assert ah(residual) == manifest['first_raw_prediction_sha256']
    expert = residual.astype('float64')+qa; candidate = .75*baseline+.25*expert
    for name, arr in [('ids', ids), ('fit_ids', fit_ids), ('fit_residual_labels', labels),
        ('query_anchor', qa), ('baseline', baseline), ('raw_residual', residual), ('expert', expert), ('candidate', candidate)]:
        np.testing.assert_array_equal(np.load(d/f'{name}.npy'), arr)
    truth = query.indoor_temperature.to_numpy(float); observed = np.isfinite(truth)
    score = lambda arr: float(np.abs(truth[observed]-arr[observed]).mean())
    a, b = score(baseline), score(candidate)
    metrics = {'baseline_indoor_mae': a, 'candidate_indoor_mae': b, 'indoor_delta': b-a,
        'weighted_delta': .4*(b-a), 'expert_mae': score(expert), 'observed_rows': int(observed.sum())}
    assert read(d/'metrics.json') == metrics
    # Only this fold's immutable evidence enters its report. Later September
    # completion must not change the already verified April audit bytes.
    if b > a:
        decision = read(OUT/'selection.json')
        assert decision['passed'] is False and not decision['production_eligible']
        assert decision['indoor_deltas'][fold] == b-a
    if fold == 'september':
        deltas = {f: read(OUT/f/'metrics.json')['indoor_delta'] for f in FOLDS}
        weighted = .4*float(np.mean(list(deltas.values())))
        expected_selection = {'passed': max(deltas.values()) <= 0 and weighted <= -.001,
            'indoor_deltas': deltas, 'mean_equal_month_weighted_delta': weighted, 'production_eligible': False}
        assert read(OUT/'selection.json') == expected_selection
    report = {'passed': True, 'auditor_sha256': sha(__file__), 'plan_sha256': plan_sha,
        'fold': fold, 'raw_csv_float32_targets_and_strict_prefix_finite_labels': True,
        '141_cache_source_hashes_vocab_encoding_residual_anchor_contract_exact': True,
        'UBJ_hash_native_configuration_and_training_forbidden_reload_replay': True,
        'all_stored_arrays_blend_and_MAE_exact': True, 'necessary_this_fold_gate_passed': b <= a,
        'fit_rows': len(fit_ids), 'query_rows': len(ids), 'metrics': metrics}
    output = OUT/f'independent_{fold}_audit.json'; text = json.dumps(report, indent=2, allow_nan=False)+'\n'
    if output.exists(): assert output.read_text() == text
    else: output.write_text(text)
    print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=['selfcheck', 'audit'])
    parser.add_argument('--fold', choices=FOLDS, default='april'); args = parser.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    else: audit(args.fold)
