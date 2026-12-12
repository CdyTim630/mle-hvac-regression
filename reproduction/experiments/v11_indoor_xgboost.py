"""One fixed XGBoost MAE thermal-residual indoor expert, pure XGBoost process."""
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
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v11/indoor_xgboost'
CACHE = ROOT / 'experiments/cache'
RECIPE = ROOT / 'experiments/recipes/neural_frozen_v1.json'
CATS = ['household_id', 'schedule_code', 'schedule_kind']
ROUNDS = 1800
PARAMS = {'objective': 'reg:absoluteerror', 'tree_method': 'hist', 'device': 'cpu',
          'eta': .05, 'max_depth': 6, 'min_child_weight': 80., 'max_bin': 127,
          'subsample': .9, 'colsample_bytree': .9, 'lambda': 5.,
          'max_cat_to_onehot': 4, 'max_cat_threshold': 64,
          'seed': 20261008, 'nthread': 3, 'verbosity': 0, 'validate_parameters': True}
FOLDS = {'april': 4, 'september': 9}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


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


def array(path, value, replay):
    if replay:
        np.testing.assert_array_equal(np.load(path), value)
    else:
        assert not path.exists(), path
        np.save(path, value)


def baseline_paths(fold):
    p = ROOT / 'experiments/results/neural'
    return p / f'residual_mlp_long/{fold}_ids.npy', p / f'{fold}_frozen_v3_development.npy'


def anchor(frame):
    midpoint = (frame.Indoor_CoolSetpoint + frame.Indoor_HeatSetpoint) / 2
    a = frame.thermal_tau72_gain10_state.fillna(midpoint).fillna(72.).to_numpy(np.float32)
    assert np.isfinite(a).all()
    return a


def encoded(frame, vocab):
    a = frame.to_numpy(np.float32, copy=True)
    for c in CATS:
        codes = pd.Index(vocab[c]).get_indexer(frame[c]).astype(np.float32)
        codes[codes < 0] = np.nan
        a[:, frame.columns.get_loc(c)] = codes
    assert not np.isinf(a).any()
    return a


def matrix(a, columns, y=None):
    return xgb.DMatrix(a, label=y, feature_names=columns,
        feature_types=['c' if c in CATS else 'q' for c in columns], enable_categorical=True, nthread=3)


def selfcheck():
    f = pd.DataFrame({'v': np.arange(36, dtype=np.float32),
        'household_id': np.tile([1, 4, 8], 12),
        'schedule_code': np.tile([-1, 0, 3], 12), 'schedule_kind': np.tile([0, 1, 3], 12)})
    vocab = {c: sorted(int(v) for v in f[c].unique()) for c in CATS}
    q = f.iloc[:4].copy(); q.loc[0, CATS] = 999; q.loc[1, 'v'] = np.nan
    a, b = encoded(f, vocab), encoded(q, vocab)
    assert np.isnan(b[0, 1:]).all() and np.isnan(b[1, 0])
    d, v = matrix(a, list(f), (f.v % 7).to_numpy()), matrix(b, list(f))
    model = xgb.train(dict(PARAMS, min_child_weight=1, max_depth=2), d, num_boost_round=3)
    p = model.predict(v); loaded = xgb.Booster(); loaded.load_model(model.save_raw(raw_format='ubj'))
    np.testing.assert_array_equal(loaded.predict(v), p)
    assert np.isfinite(p).all() and loaded.num_boosted_rounds() == 3
    return {'passed': True, 'synthetic_only': True, 'manual_train_vocabulary_unknown_to_NaN': True,
        'categorical_and_numeric_missing_supported': True, 'native_UBJ_roundtrip_exact': True}


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.ubj'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    features = read(RECIPE)['features']; assert len(features) == 141
    files = [Path(__file__), RECIPE, OUT / 'prefit_source_review.json',
        ROOT / 'experiments/requirements-v11.txt', ROOT / 'train_hvac.py', ROOT / 'experiments/feature_search.py',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for f in FOLDS:
        files.extend(baseline_paths(f))
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'A depth-wise XGBoost MAE expert with full causal thermal features may complement the current LightGBM/neural indoor ensemble.',
        'features': features, 'categorical_features': CATS, 'parameters': PARAMS, 'rounds': ROUNDS,
        'labels': 'Finite indoor_temperature minus original thermal_tau72_gain10_state anchor ->setpoint midpoint->72. No energy targets used.',
        'encoding': 'Outer-fit-only categorical vocabularies, codes0..K-1; unknown becomesNaN. Original numeric values and NaNs, no imputation/scaling.',
        'fit': 'Strict prior-month labels only, fixed1800rounds, noevalset/earlystop. Causal supplied feature caches; no future_ covariates.',
        'decoder': '.75same-foldS11indoor+.25new(anchor+XGBresidual), no clipping or rounding. Other3targets unchanged.',
        'folds': FOLDS, 'gates': {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .4},
        'failure_policy': 'April worsening stopsSeptember; no architecture/round/weight rescue. Devpass requires separate seasonal confirmation before production.',
        'adaptive_history': 'Repeated devmonths known. Absolute58featureCatBoost and dedicatedMLP/TCN/RC/OOFenergy failed; contemporaneous CatBoost thermal residual study is separate.',
        'baseline_limitation': 'Original development ensembles use historical development budgets; no claim all constituents match full deployment roundcounts.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'xgboost']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('XGB_FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'lightgbm' not in sys.modules and 'torch' not in sys.modules and 'catboost' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['parameters'] == PARAMS and plan['rounds'] == ROUNDS
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'xgboost']}
    for p, h in plan['source_sha256'].items():
        assert sha(ROOT / p) == h, p
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['indoor_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed']
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Native fitting forbidden on replay')
        xgb.train = forbidden
    raw = pd.read_pickle(CACHE / 'train.pkl')
    parts = [pd.read_pickle(CACHE / n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(part.index.equals(raw.index) for part in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['features']]
    fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', 'indoor_temperature']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp']].reset_index(drop=True)
    xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
    assert fit.timestamp.max() < query.timestamp.min() and set(fit.id).isdisjoint(query.id)
    observed = np.isfinite(fit.indoor_temperature.to_numpy(float))
    vocab = {c: sorted(int(v) for v in xx[c].unique()) for c in CATS}
    xa, va = encoded(xx.loc[observed], vocab), encoded(xv, vocab)
    an = anchor(xx); av = anchor(xv); y = fit.loc[observed, 'indoor_temperature'].to_numpy(np.float32)-an[observed]
    fit_ids = fit.loc[observed, 'id'].to_numpy(); ids = query.id.to_numpy()
    ip, pp = baseline_paths(fold); np.testing.assert_array_equal(ids, np.load(ip))
    baseline = np.load(pp)[:, 0].astype(np.float64)
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fold': fold, 'fit_ids_sha256': ah(fit_ids),
        'fit_residual_labels_sha256': ah(y), 'fit_encoded_design_sha256': ah(xa), 'query_encoded_design_sha256': ah(va),
        'fit_anchor_sha256': ah(an[observed]), 'query_anchor_sha256': ah(av), 'query_ids_sha256': ah(ids),
        'vocabulary': vocab, 'features': plan['features'], 'parameters': PARAMS, 'rounds': ROUNDS,
        'baseline_sha256': ah(baseline), 'query_targets_read_for_fit': False}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    dv = matrix(va, plan['features']); path = d / 'model.ubj'
    if not replay:
        assert not path.exists() and not (d / 'manifest.json').exists()
        start = time.monotonic(); dt = matrix(xa, plan['features'], y)
        model = xgb.train(PARAMS, dt, num_boost_round=ROUNDS)
        assert model.num_boosted_rounds() == ROUNDS
        first = model.predict(dv); model.save_model(path)
        save(d / 'manifest.json', {'contract': contract, 'model_sha256': sha(path),
            'actual_rounds': model.num_boosted_rounds(), 'first_raw_prediction_sha256': ah(first), 'seconds': time.monotonic()-start})
        (d / 'native_config.json').write_text(model.save_config() + '\n')
        del model, dt; gc.collect()
    manifest = read(d / 'manifest.json'); assert manifest['contract'] == contract and manifest['model_sha256'] == sha(path)
    model = xgb.Booster(); model.load_model(path)
    assert model.num_boosted_rounds() == ROUNDS and model.feature_names == plan['features']
    residual = model.predict(dv); assert ah(residual) == manifest['first_raw_prediction_sha256']
    expert = residual.astype(np.float64)+av; candidate = .75*baseline+.25*expert
    assert np.isfinite(expert).all() and np.isfinite(candidate).all()
    for name, value in [('ids', ids), ('fit_ids', fit_ids), ('fit_residual_labels', y),
        ('query_anchor', av), ('baseline', baseline), ('raw_residual', residual), ('expert', expert), ('candidate', candidate)]:
        array(d / f'{name}.npy', value, replay)
    save(d / 'vocabulary.json', vocab)
    truth = raw.loc[vm, 'indoor_temperature'].to_numpy(float); observed = np.isfinite(truth)
    score = lambda a: float(np.abs(truth[observed]-a[observed]).mean())
    a, b = score(baseline), score(candidate)
    metrics = {'baseline_indoor_mae': a, 'candidate_indoor_mae': b, 'indoor_delta': b-a,
        'weighted_delta': .4*(b-a), 'expert_mae': score(expert), 'observed_rows': int(observed.sum())}
    save(d / 'metrics.json', metrics)
    if replay: save(d / 'replay.json', {'passed': True, 'xgboost_train_forbidden': True, 'all_predictions_metrics_exact': True})
    if b > a or fold == 'september':
        deltas = {f: read(OUT / f / 'metrics.json')['indoor_delta'] for f in FOLDS if (OUT / f / 'metrics.json').exists()}
        weighted = .4*float(np.mean(list(deltas.values())))
        save(OUT / 'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and weighted <= -.001,
            'indoor_deltas': deltas, 'mean_equal_month_weighted_delta': weighted, 'production_eligible': False})
    print(fold, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
