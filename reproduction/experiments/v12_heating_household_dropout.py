"""One fixed 20% household-category missing augmentation of H occurrence."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_oof_sigmoid as old
from experiments import v10_heating_warm_oof as warm
from experiments import v10_heating_domain_weighted as controls

OUT = ROOT / 'experiments/results/optimization_v12/heating_household_dropout'
FOLDS = {'april': 4, 'september': 9}
THRESHOLD, ROUNDS = 2**256 // 5, 580
sha, ah, read, save = old.sha, old.ah, old.read, old.save


def dropout_mask(ids):
    ids = np.asarray(ids)
    assert ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer)
    return np.fromiter((int.from_bytes(hashlib.sha256(str(int(v)).encode('ascii')).digest(), 'big') < THRESHOLD
                        for v in ids), dtype=bool, count=len(ids))


def augment(frame, ids):
    assert len(frame) == len(ids) and 'household_id' in frame
    mask = dropout_mask(ids)
    result = frame.copy()
    result.loc[mask, 'household_id'] = -1
    return result, mask


def scope(raw, month):
    fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    fit = raw.loc[fm, ['id', 'timestamp', 'heating_energy']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp']].reset_index(drop=True)
    assert len(fit) and len(query) and fit.timestamp.max() < query.timestamp.min()
    assert not fit.id.isin(query.id).any()
    return fm, vm, fit, query


def selfcheck():
    ids = np.arange(200, dtype=np.int64)
    x = pd.DataFrame({'household_id': np.repeat([1, 2, 3, 4], 50).astype('int16'),
                      'temperature': np.linspace(-10., 110., 200), 'schedule_code': np.arange(200) % 3})
    a, mask = augment(x, ids)
    pd.testing.assert_frame_equal(a.drop(columns='household_id'), x.drop(columns='household_id'))
    np.testing.assert_array_equal(a.household_id[mask], np.full(mask.sum(), -1))
    np.testing.assert_array_equal(a.household_id[~mask], x.household_id[~mask])
    b, reverse = augment(x.iloc[::-1], ids[::-1])
    pd.testing.assert_frame_equal(a, b.iloc[::-1]); np.testing.assert_array_equal(mask, reverse[::-1])
    for position, v in enumerate(ids):
        digest = hashlib.sha256(str(v).encode('ascii')).hexdigest()
        assert mask[position] == (int(digest, 16) < 2**256 // 5)
    raw = pd.DataFrame({'id': [1, 2, 3, 4], 'timestamp': pd.to_datetime(
        ['2017-01-01', '2017-03-01', '2017-04-01', '2017-09-01'], utc=True),
        'heating_energy': [0., 1., 3., 4.]})
    fm, vm, fit, query = scope(raw, 4)
    poisoned = raw.copy(); poisoned.loc[~fm, 'heating_energy'] = -1e30
    _, _, ff, qq = scope(poisoned, 4)
    pd.testing.assert_frame_equal(fit, ff); pd.testing.assert_frame_equal(query, qq)
    poison_x = x.assign(heating_energy=np.linspace(-1e30, 1e30, len(x)))
    c, other = augment(poison_x, ids); np.testing.assert_array_equal(mask, other)
    pd.testing.assert_frame_equal(c[x.columns], a)
    return {'passed': True, 'synthetic_only': True, 'row_order_equivariance': True,
            'mask_only_id_not_labels_or_covariates': True, 'only_household_field_modified': True,
            'held_target_poison_invariance': True, 'hash_threshold_probability': .2,
            'not_exact_per_fold_rank_fraction': True}


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.txt'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    spec = warm.recipe(); assert spec['parameters']['num_threads'] == 3
    files = [Path(__file__), Path(old.__file__), Path(warm.__file__), Path(controls.__file__), warm.RECIPE,
             ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv', OUT / 'prefit_source_review.json']
    files += [warm.CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS:
        files += [*old.paths(fold).values(), controls.MODELS[fold]]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Category missing augmentation regularizes HH-specific heating occurrence while retaining most household information and a shared missing/default branch.',
        'mask': "int.from_bytes(SHA256(str(int(id)).encode('ascii')).digest(),'big') < 2**256//5; same stable per-ID mask across folds; applied only to finite-H outer-fit rows",
        'mask_threshold_decimal': str(THRESHOLD), 'augmentation': 'Replace only household_id by int16 -1 on masked rows. LightGBM treats negative categorical values as missing. No replication, sample weights or class balancing.',
        'query': 'Original supplied household IDs always retained. No query support gate, target input, vocabulary fitting or ID masking.',
        'features': 'Same original 139 noannual H columns, categorical indexes and parameters; only classifier is refit.',
        'spec': spec, 'rounds': ROUNDS, 'folds': FOLDS, 'native_control_proof': controls.native_proof(),
        'fit': 'All finite heating labels in strict prior-month prefix; binary H>0; fixed580 rounds,3threads,noeval/earlystop.',
        'prediction': 'New classifier p completely replaces only final H occurrence p; raw original q.1/.3/.5,nonnegative-sort/hurdle median/cap60/quarter unchanged. Fan H inputs and other targets unchanged.',
        'gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'April worsening stops September. No mask-rate/seed/blend/rounds/unknown-query rescue. Dev pass requires separately reviewed seasonal confirmation before production.',
        'prior_history': 'Original139 H retained HH; old138 no-HH branch rejected. NN5%embedding dropout with different model/loss also rejected. No matching native20%categorical-missing H classifier found.',
        'limitations': 'Hash mask is label-independent but finite-H availability selects training rows. Negative categorical values route native missing/default branches. Query known IDs are retained, so improving unseen climate is a hypothesis; masking cannot create absent cold outcomes. Repeated dev months are adaptive.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('H_DROPOUT_FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'torch' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['spec'] == warm.recipe() and plan['rounds'] == ROUNDS
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT / name) == digest, name
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['heating_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed'] and read(OUT / 'independent_april_audit.json')['passed']
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Native training forbidden in replay')
        lgb.train = forbidden
    raw, x = warm.load_features(); fm, vm, fit, query = scope(raw, FOLDS[fold])
    observed = np.isfinite(fit.heating_energy.to_numpy(float))
    ids = fit.loc[observed, 'id'].to_numpy(); vi = query.id.to_numpy()
    y = fit.loc[observed, 'heating_energy'].gt(0).to_numpy('int8'); assert len(np.unique(y)) == 2
    xx = x.loc[fm].reset_index(drop=True).loc[observed].reset_index(drop=True)
    xv = x.loc[vm].reset_index(drop=True)
    augmented, mask = augment(xx, ids)
    src = old.paths(fold); np.testing.assert_array_equal(vi, np.load(src['ids']))
    p, q = np.load(src['p']), np.load(src['q']); baseline = old.final(p, q)
    np.testing.assert_array_equal(baseline, np.load(src['baseline']))
    original = read(src['manifest'])
    assert original['fit_ids_sha256'] == ah(fit.id.to_numpy()) and original['fit_labels_sha256'] == ah(fit.heating_energy.to_numpy())
    assert original['observed_fit_rows'] == len(ids)
    control = lgb.Booster(model_file=str(controls.MODELS[fold]))
    assert control.current_iteration() == control.num_trees() == ROUNDS
    assert control.feature_name() == plan['spec']['features']
    np.testing.assert_array_equal(control.predict(xv, num_threads=3), p); del control
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fit_ids_sha256': ah(ids), 'fit_binary_labels_sha256': ah(y),
        'fit_design': controls.design(xx), 'augmented_fit_design': controls.design(augmented), 'query_design': controls.design(xv),
        'query_ids_sha256': ah(vi), 'mask_sha256': ah(mask), 'masked_rows': int(mask.sum()),
        'original_p_sha256': ah(p), 'original_q_sha256': ah(q), 'control_model_sha256': sha(controls.MODELS[fold]),
        'control_probability_replay_exact_before_fit': True, 'query_targets_used': False}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True); model_path, metadata = d / 'model.txt', d / 'manifest.json'
    if not replay:
        assert not model_path.exists() and not metadata.exists(); started = time.monotonic()
        model = lgb.train(plan['spec']['parameters'], lgb.Dataset(augmented, label=y,
            categorical_feature=plan['spec']['categorical_features']), num_boost_round=ROUNDS)
        assert model.current_iteration() == model.num_trees() == ROUNDS
        first = model.predict(xv, num_threads=3); model.save_model(str(model_path))
        save(metadata, {'contract': contract, 'model_sha256': sha(model_path), 'actual_trees': model.num_trees(),
            'first_probability_sha256': ah(first), 'seconds': time.monotonic()-started}); del model
    meta = read(metadata); assert meta['contract'] == contract and sha(model_path) == meta['model_sha256']
    model = lgb.Booster(model_file=str(model_path))
    assert model.current_iteration() == model.num_trees() == ROUNDS and model.feature_name() == plan['spec']['features']
    newp = old.valid_probability(model.predict(xv, num_threads=3)); assert ah(newp) == meta['first_probability_sha256']
    if not replay: np.testing.assert_array_equal(newp, first)
    candidate = old.final(newp, q)
    for name, value in [('fit_ids', ids), ('fit_binary_labels', y), ('dropout_mask', mask), ('ids', vi),
        ('original_probability', p), ('original_quantiles', q), ('probability', newp), ('baseline', baseline), ('candidate', candidate)]:
        old.array(d / f'{name}.npy', value, replay)
    truth = raw.loc[vm, 'heating_energy'].to_numpy(float); valid = np.isfinite(truth)
    a, b = [float(abs(truth[valid]-v[valid]).mean()) for v in [baseline, candidate]]
    result = {'baseline_heating_mae': a, 'candidate_heating_mae': b, 'heating_delta': b-a,
              'weighted_delta': .2*(b-a), 'observed_rows': int(valid.sum()), 'changed': int((candidate != baseline).sum())}
    save(d / 'metrics.json', result)
    if replay: save(d / 'replay.json', {'passed': True, 'lightgbm_train_forbidden': True, 'arrays_and_metrics_exact': True})
    if b > a or fold == 'september':
        delta = {f: read(OUT/f/'metrics.json')['heating_delta'] for f in FOLDS if (OUT/f/'metrics.json').exists()}
        mean = .2*float(np.mean(list(delta.values())))
        save(OUT/'selection.json', {'passed': len(delta) == 2 and max(delta.values()) <= 0 and mean <= -.001,
             'heating_deltas': delta, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
