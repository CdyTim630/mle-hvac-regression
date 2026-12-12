"""One fixed, mode-conditioned mirrored cooling/heating occurrence experiment.

SOURCE ONLY until prefit reviews and prepare. This tests statistical sharing,
not thermal equivalence. It never changes the heating inputs consumed by fan.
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
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_oof_sigmoid as old
from experiments import v10_heating_warm_oof as warm

OUT = old.BASE / 'heating_mirrored_pool'
CACHE = ROOT / 'experiments/cache'
CSV = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
FEASIBILITY = old.BASE / 'mirrored_occurrence_feasibility'
TARGETS = ['indoor_temperature', 'cooling_energy', 'heating_energy', 'fan_energy']
NUMERIC = ['Indoor_CoolSetpoint', 'Indoor_HeatSetpoint', 'Outdoor_Temperature', 'Outdoor_Humidity']
MODE = 'occurrence_task'
FOLDS = {'april': 4, 'september': 9}
ROUNDS, COOLING_WEIGHT, MIX_WEIGHT = 580, .25, .5
sha, ah, read, save = old.sha, old.ah, old.read, old.save


def recipe():
    spec = warm.recipe()
    return {**spec, 'features': spec['features'] + [MODE],
            'categorical_features': spec['categorical_features'] + [MODE]}


def target_free(frame):
    x = frame.copy()
    for target in TARGETS:
        x[target] = np.full(len(x), np.nan, dtype=np.float32)
    return x


def mirror(frame):
    """Reflect supplied Fahrenheit covariates, swap setpoints; leave RH unchanged."""
    x = target_free(frame)
    x['Outdoor_Temperature'] = 144. - frame.Outdoor_Temperature
    x['Indoor_CoolSetpoint'] = 144. - frame.Indoor_HeatSetpoint
    x['Indoor_HeatSetpoint'] = 144. - frame.Indoor_CoolSetpoint
    return x


def build_features(frame):
    # Original and mirrored streams MUST be built separately: stacking raw rows
    # would duplicate household/timestamp and contaminate physical state history.
    from train_hvac import make_features
    from experiments.feature_search import extra_features, thermal_features
    clean = target_free(frame)
    empty_test = clean.iloc[:0].drop(columns=TARGETS)
    parts = []
    for builder in [make_features, extra_features, thermal_features]:
        a, b = builder(clean, empty_test)
        assert len(b) == 0
        parts.append(a.loc[:, ~a.columns.str.startswith('future_')])
    x = pd.concat(parts, axis=1)[warm.recipe()['features']]
    assert x.shape == (len(frame), 139) and not np.isinf(x.to_numpy()).any()
    return x


def design(x):
    return {'features': list(x), 'dtypes': [str(x[c].dtype) for c in x],
            'rows': len(x), 'sha256': ah(x.to_numpy())}


def raw_csv():
    dtype = {c: 'float32' for c in NUMERIC + TARGETS}
    dtype.update(id='int64', household_id='int16')
    raw = pd.read_csv(CSV, dtype=dtype)
    raw['timestamp'] = pd.to_datetime(raw.timestamp, utc=True)
    assert raw.id.is_unique and not raw.duplicated(['household_id', 'timestamp']).any()
    pd.testing.assert_frame_equal(raw, pd.read_pickle(CACHE / 'train.pkl'), check_exact=True)
    return raw


def scopes(raw, fold):
    fm = raw.timestamp.dt.month.lt(FOLDS[fold])
    vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', 'heating_energy', 'cooling_energy']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp', 'Outdoor_Temperature']].reset_index(drop=True)
    assert len(fit) and len(query) and fit.timestamp.max() < query.timestamp.min()
    assert set(fit.id).isdisjoint(query.id)
    return fm, vm, fit, query


def selfcheck():
    n = 20
    raw = pd.DataFrame({'id': np.arange(n), 'household_id': np.repeat([1, 2], n // 2),
        'timestamp': np.tile(pd.date_range('2017-03-31 22:00', periods=n // 2, freq='30min', tz='UTC'), 2),
        'Schedule': ['Home', 'Sleep', None, 'Away', 'custom_4'] * 4,
        'Indoor_CoolSetpoint': np.array([75, 76, 77, 78, 79] * 4, dtype=np.float32),
        'Indoor_HeatSetpoint': np.array([65, 66, 67, 68, 69] * 4, dtype=np.float32),
        'Outdoor_Temperature': np.arange(40, 60, dtype=np.float32),
        'Outdoor_Humidity': np.arange(30, 50, dtype=np.float32)})
    for t in TARGETS: raw[t] = np.arange(n, dtype=np.float32)
    reflected = mirror(raw)
    pd.testing.assert_frame_equal(mirror(reflected), target_free(raw))
    np.testing.assert_array_equal(reflected.Indoor_HeatSetpoint - reflected.Outdoor_Temperature,
                                  raw.Outdoor_Temperature - raw.Indoor_CoolSetpoint)
    np.testing.assert_array_equal(reflected.Outdoor_Temperature - reflected.Indoor_CoolSetpoint,
                                  raw.Indoor_HeatSetpoint - raw.Outdoor_Temperature)
    poison = raw.copy()
    poison.loc[poison.timestamp.dt.month.eq(4), TARGETS] = 1e10
    pd.testing.assert_frame_equal(build_features(raw), build_features(poison), check_exact=True)
    pd.testing.assert_frame_equal(build_features(reflected), build_features(mirror(poison)), check_exact=True)
    _, _, fit, query = scopes(raw, 'april')
    _, _, other_fit, other_query = scopes(poison, 'april')
    pd.testing.assert_frame_equal(fit, other_fit); pd.testing.assert_frame_equal(query, other_query)
    assert target_free(raw)[TARGETS].isna().all().all()
    return {'passed': True, 'synthetic_only': True, 'reflection_involution_quarter_grid': True,
        'signed_gap_swap': True, 'all_target_poison_original_and_mirrored_features_invariant': True,
        'held_target_poison_fit_scope_invariant': True, 'separate_stream_builds': True}


def verify():
    assert 'torch' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['spec'] == recipe() and plan['rounds'] == ROUNDS
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h, p
    return plan


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.txt'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    files = [Path(__file__), Path(old.__file__), Path(warm.__file__), ROOT / 'train_hvac.py',
        ROOT / 'experiments/feature_search.py', warm.RECIPE, warm.WINTER, warm.FORWARD / 'classifier.txt',
        warm.FORWARD / 'manifest.json', CSV, OUT / 'prefit_source_review.json',
        ROOT / 'experiments/v10_mirrored_occurrence_feasibility.py',
        FEASIBILITY / 'plan.json', FEASIBILITY / 'description.json', FEASIBILITY / 'README.md']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    # Original heating experts, not the sigmoid candidate or any fan inputs.
    for fold in FOLDS:
        files += list(old.paths(fold).values())
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Mode-conditioned statistical sharing from mirrored cooling occurrence into heating occurrence; not physical/thermodynamic equivalence.',
        'negative_feasibility': 'AprAug fixed signed-gap cells show pronounced H/C rate asymmetry and weak late-period correlation; mode indicator retained. Matching HH/gap omits humidity, schedule, thermal history and absolute setpoints. No center, gain, weight or capacity selected from these outcomes.',
        'adaptive_history': 'Repeatedly reused April/September and many rejected heating hypotheses are known; these are development folds, not untouched holdouts.',
        'spec': recipe(), 'rounds': ROUNDS, 'folds': FOLDS, 'native_recipe_proof': warm.recipe_proof(),
        'reflection': 'T=144-T; Cool=144-Heat; Heat=144-Cool; RH,Schedule,HH,time unchanged. Fully recompute original139 feature pipeline separately for each stream, no thermal gain edits.',
        'feature_scope': 'All targets replaced with NaN before original builders; empty test covariates; discard future_ features and year sin/cos. Full original rebuilt139 must exactly equal immutable cached139 before fit.',
        'fit_scope': 'All finite heating targets before query month (mode0,weight1) followed by all finite cooling targets before query month (mode1,weight.25). No count normalization/class balancing/joint finite filter. Query mode0 only.',
        'categorical_mode_values': {'original_heating': 0, 'mirrored_cooling': 1},
        'cooling_sample_weight': COOLING_WEIGHT, 'pooled_probability_weight': MIX_WEIGHT,
        'decoder': '.5 original H p + .5 pooled H p; original raw q.1/q.3/q.5 nonnegative sort, hurdle median, cap60 then nearest .25. Other targets and fan H inputs immutable.',
        'runtime': 'Native LightGBM only,580 fixed rounds,3threads,no validation/earlystop. Save/reload bitwise raw probability; explicit replay forbids lgb.train.',
        'development_gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'April worsening stopsSeptember. No altered transfer weight/center/mode feature/rounds rescue. Development success requires separately frozen seasonal confirmation; no production here.',
        'confirmation_required': {'winter_delta_le': 0., 'forward_improved_ge': 3, 'forward_mean_weighted_lt': 0., 'each_forward_delta_le': .01, 'Q1_overall_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('MIRROR_FROZEN', sha(OUT / 'plan.json'), flush=True)


def build():
    verify(); assert not (OUT / 'features/manifest.json').exists()
    raw = raw_csv(); clean = target_free(raw)
    original = build_features(clean)
    _, cached = warm.load_features()
    pd.testing.assert_frame_equal(original, cached, check_exact=True)
    del cached; gc.collect()
    reflected = build_features(mirror(clean))
    d = OUT / 'features'; d.mkdir(parents=True, exist_ok=True)
    original.to_pickle(d / 'original.pkl'); reflected.to_pickle(d / 'mirrored.pkl')
    np.save(d / 'ids.npy', raw.id.to_numpy())
    save(d / 'manifest.json', {'plan_sha256': sha(OUT / 'plan.json'), 'original': design(original),
        'mirrored': design(reflected), 'original_rebuild_exact_cached139': True,
        'targets_all_NaN_before_both_builders': True, 'test_covariates_empty': True,
        'artifact_sha256': {n: sha(d / n) for n in ['original.pkl', 'mirrored.pkl', 'ids.npy']}})
    print('MIRROR_FEATURES_BUILT', flush=True)


def load_features(raw):
    d = OUT / 'features'; info = read(d / 'manifest.json')
    assert info['plan_sha256'] == sha(OUT / 'plan.json')
    for n, h in info['artifact_sha256'].items(): assert sha(d / n) == h
    np.testing.assert_array_equal(np.load(d / 'ids.npy'), raw.id.to_numpy())
    a, b = pd.read_pickle(d / 'original.pkl'), pd.read_pickle(d / 'mirrored.pkl')
    assert design(a) == info['original'] and design(b) == info['mirrored']
    return a, b


def run(fold, replay=False):
    plan = verify()
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Pooled occurrence fitting forbidden in replay')
        lgb.train = forbidden
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['heating_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed'] and read(OUT / 'independent_april_audit.json')['passed']
    raw = raw_csv(); original, reflected = load_features(raw)
    fm, vm, fit, query = scopes(raw, fold)
    frames, ids, modes, labels, values, weights = [], [], [], [], [], []
    for mode, (target, matrix, weight) in enumerate([
            ('heating_energy', original, 1.), ('cooling_energy', reflected, COOLING_WEIGHT)]):
        observed = np.isfinite(fit[target].to_numpy(float))
        x = matrix.loc[fm].reset_index(drop=True).loc[observed].copy()
        x[MODE] = np.full(len(x), mode, dtype=np.int32)
        frames.append(x); ids.append(fit.loc[observed, 'id'].to_numpy())
        modes.append(np.full(len(x), mode, dtype=np.int8))
        values.append(fit.loc[observed, target].to_numpy())
        labels.append(fit.loc[observed, target].gt(0).to_numpy(np.int8))
        weights.append(np.full(len(x), weight, dtype=np.float64))
    xx = pd.concat(frames, ignore_index=True); fi, task, y, yy, w = [np.concatenate(v) for v in [ids, modes, labels, values, weights]]
    assert len(np.unique(y)) == 2 and len(set(zip(fi, task))) == len(fi)
    xv = original.loc[vm].reset_index(drop=True).copy(); xv[MODE] = np.zeros(len(xv), dtype=np.int32)
    src = old.paths(fold); vi = query.id.to_numpy()
    np.testing.assert_array_equal(vi, np.load(src['ids']))
    p = old.valid_probability(np.load(src['p'])); q = np.load(src['q'])
    baseline = old.final(p, q); np.testing.assert_array_equal(baseline, np.load(src['baseline']))
    assert set(fi).isdisjoint(vi) and list(xx) == list(xv) == plan['spec']['features']
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'features_manifest_sha256': sha(OUT / 'features/manifest.json'),
        'fold': fold, 'fit_months': list(range(1, FOLDS[fold])), 'fit_ids_sha256': ah(fi),
        'fit_task_sha256': ah(task), 'fit_labels_sha256': ah(y), 'fit_raw_target_sha256': ah(yy), 'fit_weights_sha256': ah(w),
        'fit_design': design(xx), 'query_design': design(xv), 'query_ids_sha256': ah(vi),
        'original_p_sha256': ah(p), 'original_q_sha256': ah(q), 'original_final_sha256': ah(baseline),
        'parameters': plan['spec']['parameters'], 'categorical_features': plan['spec']['categorical_features'],
        'requested_rounds': ROUNDS, 'held_targets_used_in_fit_or_features': False}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    model_path, manifest = d / 'model.txt', d / 'manifest.json'
    if not replay:
        assert not model_path.exists() and not manifest.exists()
        start = time.monotonic()
        model = lgb.train(plan['spec']['parameters'], lgb.Dataset(xx, label=y, weight=w,
            categorical_feature=plan['spec']['categorical_features']), num_boost_round=ROUNDS)
        assert model.current_iteration() == model.num_trees() == ROUNDS
        first = model.predict(xv, num_threads=3); model.save_model(str(model_path))
        save(manifest, {'contract': contract, 'model_sha256': sha(model_path), 'actual_trees': model.num_trees(),
            'first_probability_sha256': ah(first), 'seconds': time.monotonic() - start})
        del model
    meta = read(manifest); assert meta['contract'] == contract and sha(model_path) == meta['model_sha256']
    model = lgb.Booster(model_file=str(model_path))
    assert model.feature_name() == plan['spec']['features'] and model.current_iteration() == model.num_trees() == ROUNDS
    pooled = old.valid_probability(model.predict(xv, num_threads=3))
    assert ah(pooled) == meta['first_probability_sha256']
    if not replay: np.testing.assert_array_equal(pooled, first)
    mixed = (1 - MIX_WEIGHT) * p + MIX_WEIGHT * pooled
    prediction = old.final(mixed, q)
    for name, value in [('fit_ids', fi), ('fit_task', task), ('fit_binary_labels', y), ('fit_raw_target', yy),
        ('fit_weights', w), ('ids', vi), ('original_probability', p), ('original_quantiles', q),
        ('pooled_probability', pooled), ('mixed_probability', mixed), ('baseline', baseline), ('candidate', prediction)]:
        old.array(d / f'{name}.npy', value, replay)
    # Candidate and all fit evidence are persisted before any held heating labels.
    truth = raw.loc[vm, 'heating_energy'].to_numpy(float); observed = np.isfinite(truth)
    a = float(np.mean(np.abs(truth[observed] - baseline[observed])))
    b = float(np.mean(np.abs(truth[observed] - prediction[observed])))
    result = {'observed_rows': int(observed.sum()), 'baseline_heating_mae': a,
        'candidate_heating_mae': b, 'heating_delta': b - a, 'weighted_delta': .2 * (b - a),
        'changed': int(np.count_nonzero(prediction != baseline))}
    save(d / 'metrics.json', result)
    if replay: save(d / 'replay.json', {'passed': True, 'lightgbm_train_forbidden': True,
        'saved_model_raw_probabilities_all_arrays_metrics_exact': True, 'model_sha256': sha(model_path)})
    if b > a or fold == 'september':
        completed = {f: read(OUT / f / 'metrics.json')['heating_delta'] for f in FOLDS if (OUT / f / 'metrics.json').exists()}
        mean = float(np.mean(list(completed.values()))) * .2
        save(OUT / 'selection.json', {'passed': len(completed) == 2 and max(completed.values()) <= 0 and mean <= -.001,
            'completed_heating_deltas': completed, 'mean_equal_month_weighted_delta': mean,
            'confirmation_not_run': True, 'production_eligible': False})
    print(fold, json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['selfcheck', 'prepare', 'build', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); a = p.parse_args()
    if a.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif a.mode == 'prepare': prepare()
    elif a.mode == 'build': build()
    else: run(a.fold, a.mode == 'replay')
