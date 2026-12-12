"""Canonical thermostat-centered temperature coordinates for one indoor head.

Retains the full original indoor ensemble; replaces only its thermal residual
head, with original rounds/parameters/labels and deterministic input geometry.
"""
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
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_indoor_oof_energy as original

OUT = ROOT / 'experiments/results/optimization_v11/indoor_relative_temperature'
CACHE = ROOT / 'experiments/cache'
RECIPE = ROOT / 'experiments/recipes/frozen_v4.json'
FOLDS = {'april': 4, 'september': 9}
TEMP = ['Indoor_CoolSetpoint', 'Indoor_HeatSetpoint', 'Outdoor_Temperature']
SUFFIX = ['lag_1', 'lag_6', 'lag_48', 'mean_12', 'mean_48', 'ewm_6', 'ewm_24', 'ewm_96', 'lag_2', 'lag_3', 'lag_12']
ABSOLUTE = TEMP + ['setpoint_midpoint', 'Outdoor_Temperature_mean_336']
ABSOLUTE += [f'{t}_{s}' for t in TEMP for s in SUFFIX]
ABSOLUTE += [f'outdoor_{what}_{window}' for what in ['min', 'max'] for window in [12, 48]]
ABSOLUTE += [f'passive_setpoint_clip_{s}' for s in [6, 24, 96]]
ABSOLUTE += [f'thermal_tau{tau}_gain{gain}_{what}' for tau in [6, 24, 72] for gain in [0, 5, 10] for what in ['prior', 'state']]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)+'\n'
    if path.exists(): assert path.read_text() == text, path
    else: path.write_text(text)


def array(path, value, replay):
    if replay: np.testing.assert_array_equal(np.load(path), value)
    else:
        assert not path.exists(), path
        np.save(path, value)


def canonical(frame):
    assert len(set(ABSOLUTE)) == len(ABSOLUTE) and set(ABSOLUTE).issubset(frame)
    midpoint = ((frame.Indoor_CoolSetpoint+frame.Indoor_HeatSetpoint)/2).fillna(72.)
    shift = 72.-midpoint
    result = frame.copy()
    for c in ABSOLUTE: result[c] = (frame[c]+shift).astype(np.float32)
    result['temperature_humidity'] = (result.Outdoor_Temperature*result.Outdoor_Humidity/100).astype(np.float32)
    assert list(result) == list(frame) and not np.isinf(result.to_numpy()).any()
    return result


def selfcheck():
    features = read(RECIPE)['components'][original.KEY]['features']
    rng = np.random.default_rng(20261019)
    f = pd.DataFrame(rng.uniform(50, 80, (7, len(features))).astype(np.float32), columns=features)
    f['Indoor_HeatSetpoint'] = np.float32(66.); f['Indoor_CoolSetpoint'] = np.float32(76.)
    f['setpoint_midpoint'] = np.float32(71.)
    before = f.copy(); c = canonical(f)
    unchanged = [name for name in f if name not in [*ABSOLUTE, 'temperature_humidity']]
    pd.testing.assert_frame_equal(c[unchanged], f[unchanged]); pd.testing.assert_frame_equal(f, before)
    shifted = f.copy()
    for name in ABSOLUTE: shifted[name] += np.float32(5.)
    shifted['temperature_humidity'] = shifted.Outdoor_Temperature*shifted.Outdoor_Humidity/100
    a = canonical(shifted)
    np.testing.assert_allclose(a[ABSOLUTE].to_numpy(), c[ABSOLUTE].to_numpy(), atol=1e-5, rtol=0)
    f.loc[0, TEMP] = np.nan
    z = canonical(f); assert z.loc[0, TEMP].isna().all()
    f.loc[1, 'Outdoor_Temperature_lag_1'] = np.nan
    assert np.isnan(canonical(f).loc[1, 'Outdoor_Temperature_lag_1'])
    return {'passed': True, 'synthetic_only': True, 'absolute_temperature_columns': len(ABSOLUTE),
        'finite_setpoints_uniform_plus5F_canonical_coordinates_invariant_atol': 1e-5,
        'nonabsolute_features_and_categories_exact_unchanged': True, 'input_immutable': True,
        'missing_midpoint_fallback72_and_missing_histories_preserved': True}


def prepare():
    assert not (OUT/'plan.json').exists()
    review = read(OUT/'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    recipe = read(RECIPE); spec = recipe['components'][original.KEY]
    assert len(spec['features']) == 141 and spec['rounds'] == 1800 and spec['anchor'] == 'thermal'
    assert all(c in spec['features'] for c in ABSOLUTE)
    files = [Path(__file__), Path(original.__file__), RECIPE, OUT/'prefit_source_review.json',
             ROOT/'train_hvac.py', ROOT/'experiments/feature_search.py', ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [CACHE/n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS:
        controls = original.controls(fold)
        files += [ROOT/controls[n] for n in ['ids', 'old_component', 'old_model', 'old_metadata', 'baseline', 'baseline_ids', 'available', 'local_ids']]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Replacing absolute temperature coordinates with thermostat-centered coordinates can encourage sharing of thermal responses across climates without changing physical differences or the target anchor.',
        'spec': spec, 'absolute_columns': ABSOLUTE, 'canonical_center': 72., 'midpoint_fallback': 72.,
        'transform': 'For each row M=(currentCool+currentHeat)/2, fallback72; add72-M to explicit absolute-temperature current/history/thermal-state fields. Recompute temperature_humidity using canonicalOutdoor*originalRH/100. All differences/demands/age/range/fraction/calendar/HH unchanged.',
        'limitations': 'This is a changed inductive bias, not a physical equivalence claim. Setpoint fraction fields retain original resolution cues; missing-midpoint rows are unshifted. Does not fix unavailable occupancy/equipment states.',
        'label': 'Original finite indoorTemperature minus original (uncanonicalized) thermal anchor with midpoint/72fallback. No energy labels.',
        'ensemble': 'baseline+.75*.75*(1-.1*localAvailable)*(newThermal-oldThermal); original physical/local/NN members and all3other targets unchanged.',
        'training': 'Strict prior-month finiteT labels, original141columns/categories, originalparams exceptCPU3,1800fixedrounds,noevalset/earlystop. Original model query output must replay exact before newfit.',
        'folds': FOLDS, 'gates': {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .4},
        'failure_policy': 'Aprilworsening stopsSeptember. No variable/center/weight/roundrescue. Devpass requires separate seasonal confirmation.',
        'baseline_limit': 'SameS11 indoor development analogue; original otherhead/NN historical budgets differ from fullfrozenrecipe. Matchedthermalhead1800bothmonths.',
        'adaptive_history': 'Earlier temperature/GAM/RC/NN/CatBoost/XGB/OOFenergy results known; not pristine holdouts. No new outcomes used to choose canonical fields.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT/'plan.json', plan); print('RELATIVE_FROZEN', sha(OUT/'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'torch' not in sys.modules
    plan = read(OUT/'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT/p) == h, p
    if fold == 'september':
        assert read(OUT/'april/metrics.json')['indoor_delta'] <= 0 and read(OUT/'april/replay.json')['passed']
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Fitting forbidden on replay')
        lgb.train = forbidden
    raw = pd.read_pickle(CACHE/'train.pkl')
    parts = [pd.read_pickle(CACHE/n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(z.index.equals(raw.index) for z in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['spec']['features']]
    prefix = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    fm = pd.Series(False, index=raw.index); fm.loc[prefix] = np.isfinite(raw.loc[prefix, 'indoor_temperature'])
    fit_ids, ids = raw.loc[fm, 'id'].to_numpy(), raw.loc[vm, 'id'].to_numpy()
    assert raw.loc[prefix, 'timestamp'].max() < raw.loc[vm, 'timestamp'].min() and set(fit_ids).isdisjoint(ids)
    controls = {k: ROOT/v for k, v in original.controls(fold).items()}
    for k in ['ids', 'baseline_ids', 'local_ids']: np.testing.assert_array_equal(ids, np.load(controls[k]))
    aa, av = original.anchor(x.loc[fm]), original.anchor(x.loc[vm])
    y = raw.loc[fm, 'indoor_temperature'].to_numpy()-aa
    old_component = np.load(controls['old_component']); baseline = np.load(controls['baseline'])[:, 0].astype(float)
    available = np.load(controls['available'])[:, 0]; coefficient = .75*.75*(1-.1*available)
    control = lgb.Booster(model_file=str(controls['old_model']))
    assert control.feature_name() == plan['spec']['features'] and control.num_trees() == 1800
    np.testing.assert_array_equal(control.predict(x.loc[vm], num_threads=3)+av, old_component)
    del control
    xf, xv = canonical(x.loc[fm]), canonical(x.loc[vm])
    params = dict(plan['spec']['parameters'], num_threads=3)
    contract = {'plan_sha256': sha(OUT/'plan.json'), 'fold': fold, 'fit_ids_sha256': ah(fit_ids), 'ids_sha256': ah(ids),
        'residual_labels_sha256': ah(y), 'fit_design_sha256': ah(xf.to_numpy()), 'query_design_sha256': ah(xv.to_numpy()),
        'query_original_anchor_sha256': ah(av), 'old_component_sha256': ah(old_component),
        'baseline_sha256': ah(baseline), 'coefficient_sha256': ah(coefficient), 'parameters': params, 'rounds': 1800}
    d = OUT/fold; d.mkdir(parents=True, exist_ok=True); path = d/'model.txt'
    if not replay:
        assert not path.exists() and not (d/'manifest.json').exists(); start = time.monotonic()
        model = lgb.train(params, lgb.Dataset(xf, label=y, categorical_feature=plan['spec']['categorical_features']), num_boost_round=1800)
        first = model.predict(xv, num_threads=3); assert model.num_trees() == 1800
        model.save_model(str(path)); save(d/'manifest.json', {'contract': contract, 'model_sha256': sha(path),
            'first_raw_prediction_sha256': ah(first), 'seconds': time.monotonic()-start}); del model
    meta = read(d/'manifest.json'); assert meta['contract'] == contract and meta['model_sha256'] == sha(path)
    model = lgb.Booster(model_file=str(path)); assert model.num_trees() == 1800 and model.feature_name() == plan['spec']['features']
    residual = model.predict(xv, num_threads=3); assert ah(residual) == meta['first_raw_prediction_sha256']
    component = residual+av; candidate = baseline+coefficient*(component-old_component)
    assert np.isfinite(candidate).all()
    for name, v in [('fit_ids', fit_ids), ('ids', ids), ('residual_labels', y), ('query_anchor', av),
        ('old_component', old_component), ('baseline', baseline), ('coefficient', coefficient),
        ('new_component', component), ('candidate', candidate)]: array(d/f'{name}.npy', v, replay)
    truth = raw.loc[vm, 'indoor_temperature'].to_numpy(float); finite = np.isfinite(truth)
    a, b = [float(np.abs(truth[finite]-z[finite]).mean()) for z in [baseline, candidate]]
    metric = {'baseline_indoor_mae': a, 'candidate_indoor_mae': b, 'indoor_delta': b-a, 'weighted_delta': .4*(b-a), 'observed_rows': int(finite.sum())}
    save(d/'metrics.json', metric)
    if replay: save(d/'replay.json', {'passed': True, 'lightgbm_train_forbidden': True, 'all_predictions_metrics_exact': True})
    if b > a or fold == 'september':
        deltas = {f: read(OUT/f/'metrics.json')['indoor_delta'] for f in FOLDS if (OUT/f/'metrics.json').exists()}; mean = .4*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
            'deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(metric), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
