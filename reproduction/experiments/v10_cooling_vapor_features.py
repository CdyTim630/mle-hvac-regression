"""One fixed cooling hurdle with three causal vapor-pressure covariates.

Saturation-pressure equations follow PsychroLib's SI implementation of
ASHRAE2017eq5/6; see source URL in plan. No pressure/elevation assumed, no
new package installed. This branch does not update the fan mechanism.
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
from experiments import v10_heating_q50_extended as util

OUT = ROOT / 'experiments/results/optimization_v10/cooling_vapor_features'
CACHE = util.CACHE
CONTROL = ROOT / 'experiments/results/optimization_v9/cooling_four_mass'
KEY = 'cooling_energy__hurdle_thermal'
FOLDS = {'april': 4, 'september': 9}
ADDED = ['outdoor_vapor_pressure_kPa', 'outdoor_vapor_pressure_mean12_kPa', 'outdoor_vapor_pressure_mean48_kPa']
COVARIATES = ['id', 'timestamp', 'household_id', 'Outdoor_Temperature', 'Outdoor_Humidity']
REFERENCE = 'https://psychrometrics.github.io/psychrolib/_modules/psychrolib.html#GetSatVapPres'
sha, ah, save, array = util.sha, util.ah, util.save, util.array


def read(path): return json.loads(Path(path).read_text())


def saturation_kpa(fahrenheit):
    c = (np.asarray(fahrenheit, float) - 32) * (5 / 9)
    assert not np.isinf(c).any() and ((c[np.isfinite(c)] >= -100) & (c[np.isfinite(c)] <= 200)).all()
    k = c + 273.15
    ice = -5674.5359 / k + 6.3925247 - .009677843 * k + .00000062215701 * k**2 + 2.0747825e-9 * k**3 - 9.484024e-13 * k**4 + 4.1635019 * np.log(k)
    water = -5800.2206 / k + 1.3914993 - .048640239 * k + .000041764768 * k**2 - 1.4452093e-8 * k**3 + 6.5459673 * np.log(k)
    return np.exp(np.where(c <= .01, ice, water)) / 1000


def moisture(cov):
    assert list(cov.columns) == COVARIATES, 'Only supplied covariates permitted'
    assert cov.id.is_unique and not cov.duplicated(['household_id', 'timestamp']).any()
    rh = cov.Outdoor_Humidity.to_numpy(float)
    assert not np.isinf(rh).any() and ((rh[np.isfinite(rh)] >= 0) & (rh[np.isfinite(rh)] <= 100)).all()
    value = saturation_kpa(cov.Outdoor_Temperature) * rh / 100
    work = cov[['timestamp', 'household_id']].copy(); work['vapor'] = value
    result = pd.DataFrame(index=cov.index, columns=ADDED, dtype=float)
    result[ADDED[0]] = value
    for _, group in work.groupby('household_id', sort=False):
        group = group.sort_values('timestamp')
        grid = group.set_index('timestamp').vapor.asfreq('30min')
        for window, name in [(12, ADDED[1]), (48, ADDED[2])]:
            result.loc[group.index, name] = grid.rolling(window, min_periods=1).mean().loc[group.timestamp].to_numpy()
    assert not np.isinf(result.to_numpy()).any()
    return result.astype('float32')


def final(p, q, neural):
    tree = np.clip(util.median(p, q), 0, 60)
    return np.round(np.clip(.9 * tree + .1 * neural, 0, 60) * 4) / 4


def selfcheck():
    # Independent published physical scale checks; not fitted competition data.
    np.testing.assert_allclose(saturation_kpa([32, 68, 86]), [.61115357, 2.3388037, 4.2460302], rtol=2e-7, atol=0)
    assert np.all(np.diff(saturation_kpa(np.linspace(-100, 200, 200))) > 0)
    times = pd.date_range('2017-01-01', periods=72, freq='30min', tz='UTC')
    cov = pd.DataFrame({'id': np.arange(144), 'timestamp': np.tile(times, 2), 'household_id': np.repeat([1, 2], 72), 'Outdoor_Temperature': 68., 'Outdoor_Humidity': 50.})[COVARIATES]
    cov.loc[1, 'Outdoor_Humidity'] = 0.; cov.loc[2, 'Outdoor_Temperature'] = np.nan
    a = moisture(cov)
    assert a.iloc[1, 0] == 0 and np.isnan(a.iloc[2, 0]) and np.isfinite(a.iloc[2, 1:]).all()
    changed = cov.copy(); changed.loc[changed.timestamp >= times[50], ['Outdoor_Temperature', 'Outdoor_Humidity']] = [95., 99.]
    b = moisture(changed); use = cov.timestamp < times[50]
    pd.testing.assert_frame_equal(a.loc[use], b.loc[use])
    altered = cov.copy(); altered.loc[altered.household_id == 2, 'Outdoor_Humidity'] = 99
    pd.testing.assert_frame_equal(a.loc[cov.household_id == 1], moisture(altered).loc[cov.household_id == 1])
    shuffled = cov.sample(frac=1, random_state=43)
    pd.testing.assert_frame_equal(a, moisture(shuffled).sort_index())
    gap = cov.drop(index=1); z = moisture(gap)
    assert np.isclose(z.loc[2, ADDED[1]], a.loc[0, ADDED[0]])
    for rh in [-1, 101, np.inf]:
        bad = cov.copy(); bad.loc[0, 'Outdoor_Humidity'] = rh
        try: moisture(bad)
        except AssertionError: pass
        else: raise AssertionError('Invalid RH must fail closed')
    return {'passed': True, 'saturation_reference_values': True, 'future_poisoning_causal': True, 'household_isolation': True, 'time_grid_gap_and_missingness': True, 'row_order_invariance': True, 'invalid_RH_rejected': True, 'zero_RH_preserved': True}


def features(plan):
    raw = pd.read_pickle(CACHE / 'train.pkl')
    base, extra, thermal = [pd.read_pickle(CACHE / n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(v.index) for v in [base, extra, thermal])
    x = pd.concat([base, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)
    assert list(x) == plan['original_features']
    result = pd.concat([x, moisture(raw[COVARIATES])], axis=1)
    assert list(result) == plan['features']
    return raw, result


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/metrics.json'))
    recipe = read(ROOT / 'experiments/recipes/frozen_v4.json'); spec = recipe['components'][KEY]
    assert spec['rounds'] == {'classifier': 998, '0.1': 776, '0.3': 999, '0.5': 999} and len(spec['features']) == 141
    assert recipe['neural']['weights'][1] == .1 and recipe['targets']['cooling_energy']['local_weight'] == 0
    paths = {f: {name: str((CONTROL / f / file).relative_to(ROOT)) for name, file in [('ids', 'ids.npy'), ('p', 'baseline_probability.npy'), ('q', 'baseline_quantiles.npy'), ('neural', 'neural_predictions.npy'), ('baseline', 'baseline_final.npy'), ('nn_manifest', 'neural/manifest.json'), ('nn_identity', 'neural_prediction_identity.json')]} for f in FOLDS}
    files = [Path(__file__), Path(util.__file__), ROOT / 'experiments/recipes/frozen_v4.json', ROOT / 'train_optimized.py', ROOT / 'experiments/hurdle.py', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv', CONTROL / 'baseline_model_replay_audit.json', CONTROL / 'independent_saved_prediction_audit.json']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold, p in paths.items():
        files += [ROOT / v for v in p.values()]
        np.testing.assert_array_equal(final(np.load(ROOT / p['p']), np.load(ROOT / p['q']), np.load(ROOT / p['neural'])[:, 1]), np.load(ROOT / p['baseline']))
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1, 'hypothesis': 'Absolute moisture has nonlinear temperature dependence; explicit vapor pressure and causal6h/24h means may make cooling load more transferable than rawRH and T*RH. This is feature representation, not new measured information or established improvement.', 'source_reference': REFERENCE, 'source_checked_utc_date': '2026-10-15', 'original_features': spec['features'], 'features': spec['features'] + ADDED, 'categorical_features': spec['categorical_features'], 'parameters': dict(spec['parameters'], num_threads=3), 'rounds': spec['rounds'], 'controls': paths, 'folds': FOLDS, 'feature_contract': 'SI saturation equation with water triplepoint. p_v=RH/100*p_sat(T), kPa. Current plus exact30min-grid trailing12/48means includingcurrent, min_periods1. Numericmissing preserved forcurrent; rolling skipsmissing. No future/label fill, pressure/elevation assumption, target statistics, formula fit or dependency install. RHoutside0..100/infinity and T outsideformula range abort.', 'fit_scope': 'Strictly prior-month finite cooling labels forbinary; strictlypositive finite labels forq.1/.3/.5. Fixedroundcaps, noevalset/earlystop/search. All4heads retrained, sameparameters/seed.', 'tree_counts': 'Fixed requested caps, actual1..cap recorded. Native inability to split may shorten a head; no early stopping or modelbudget rescue.', 'final': 'Original median interpolation/sort/nonnegative; treeclip60, same.1NN blend, finalclip60 andnearest.25; no weight change.', 'other_targets': 'S11 indoor/heating/fan unchanged. Fan conditional mechanism retains ORIGINAL C/H p/q; this isolatedcooling experiment does not replace its inputs.', 'control_limit': 'Same S11 cooling recipe, saved v9 matchingfixed cooling baseline+NN, no use of rejectedfourmass candidate. September historical nativecohort provenance limitations retained fromexistingbaselineaudit.', 'gates': {'each_cooling_delta_le': 0., 'equal_month_mean_weighted_le': -.001, 'target_weight': .2}, 'failure_policy': 'April worsening stopsSeptember. No alternative window/formula/headsubset/weight rescue. Developmentpass requires replay/audit then separateconfirmationfreeze.', 'confirmation': {'winter_fit_months': [4,5,6,7,8,9], 'winter_month': 2, 'winter_delta_le': 0., 'forward_months': [3,5,7,8], 'forward_improved_ge': 3, 'forward_mean_lt': 0., 'each_forward_delta_le': .01, 'same_winter_Q1_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True}, 'limitations': 'Repeatedmonths adaptive, not untouchedholdouts. Newfeatures also change feature_fraction sampling. Atmosphericvaporpressure is a transform, not a direct latentheat/indoorhumidity measurement.', 'selfcheck': selfcheck(), 'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}, 'production_eligible': False}
    features(plan)
    save(OUT / 'plan.json', plan); print('PREPARED', sha(__file__), sha(OUT / 'plan.json'), flush=True)


def run(replay=False):
    import lightgbm as lgb
    assert 'torch' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h, p
    if replay:
        def forbidden(*a, **k): raise AssertionError('Fitting forbidden duringreplay')
        lgb.train = forbidden
    raw, x = features(plan); reports = {}
    for fold, month in FOLDS.items():
        fm = raw.timestamp.dt.month.lt(month); vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm, ['id', 'cooling_energy']]; xf, xv = x.loc[fm], x.loc[vm]
        yfit = fit.cooling_energy.to_numpy(); finite = np.isfinite(yfit); positive = finite & (yfit > 0)
        ids = raw.loc[vm, 'id'].to_numpy(); p = plan['controls'][fold]; d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
        np.testing.assert_array_equal(ids, np.load(ROOT / p['ids']))
        neural = np.load(ROOT / p['neural'])[:, 1]; baseline = np.load(ROOT / p['baseline'])
        np.testing.assert_array_equal(final(np.load(ROOT / p['p']), np.load(ROOT / p['q']), neural), baseline)
        outputs = {}; started = time.monotonic()
        for head, cap in plan['rounds'].items():
            mask = finite if head == 'classifier' else positive
            label = (yfit[mask] > 0).astype(np.int32) if head == 'classifier' else yfit[mask]
            params = dict(plan['parameters'], objective='binary' if head == 'classifier' else 'quantile')
            if head != 'classifier': params['alpha'] = float(head)
            contract = {'plan_sha256': sha(OUT / 'plan.json'), 'head': head, 'fit_ids_sha256': ah(fit.id.to_numpy()[mask]), 'fit_labels_sha256': ah(label), 'query_ids_sha256': ah(ids), 'fit_design_sha256': ah(xf.loc[mask].to_numpy()), 'query_design_sha256': ah(xv.to_numpy()), 'parameters': params, 'features': plan['features'], 'categorical_features': plan['categorical_features'], 'requested_round_cap': cap, 'rows': len(label), 'no_held_labels_or_early_stopping': True}
            path, meta = d / f'{head}.txt', d / f'{head}.json'
            if not replay:
                assert not path.exists() and not meta.exists()
                print('FIT', fold, head, len(label), cap, flush=True)
                ds = lgb.Dataset(xf.loc[mask], label=label, categorical_feature=plan['categorical_features'])
                model = lgb.train(params, ds, num_boost_round=cap)
                assert 1 <= model.num_trees() <= cap
                first = model.predict(xv, num_threads=3); model.save_model(str(path))
                save(meta, {'contract': contract, 'actual_trees': model.num_trees(), 'model_sha256': sha(path), 'prediction_sha256': ah(first)})
                del model, ds; gc.collect()
            proof = read(meta); assert proof['contract'] == contract and proof['model_sha256'] == sha(path)
            model = lgb.Booster(model_file=str(path)); assert model.feature_name() == plan['features'] and model.num_trees() == proof['actual_trees'] and 1 <= model.num_trees() <= cap
            pred = model.predict(xv, num_threads=3); assert ah(pred) == proof['prediction_sha256'] and np.isfinite(pred).all()
            if not replay: np.testing.assert_array_equal(first, pred)
            outputs[head] = pred; del model; gc.collect()
        pp = outputs['classifier']; qq = np.column_stack([outputs[str(a)] for a in [.1,.3,.5]])
        assert ((pp >= 0) & (pp <= 1)).all()
        candidate = final(pp, qq, neural)
        for name, a in [('ids', ids), ('probability', pp), ('quantiles', qq), ('baseline', baseline), ('candidate', candidate)]: array(d / f'{name}.npy', a, replay)
        truth = raw.loc[vm, 'cooling_energy'].to_numpy(float); observed = np.isfinite(truth)
        before, after = [float(np.abs(truth[observed] - v[observed]).mean()) for v in [baseline, candidate]]
        report = {'observed_rows': int(observed.sum()), 'S11_cooling_mae': before, 'candidate_mae': after, 'cooling_delta': after-before, 'weighted_delta': .2*(after-before)}
        save(d / 'metrics.json', report); reports[fold] = report; print(fold, json.dumps(report), flush=True)
        if not replay: save(d / 'timing.json', {'seconds': time.monotonic()-started})
        if after > before: break
    delta = {f: r['cooling_delta'] for f, r in reports.items()}; mean = .2 * float(np.mean(list(delta.values())))
    decision = {'passed': len(delta) == 2 and max(delta.values()) <= 0 and mean <= -.001, 'cooling_deltas': delta, 'mean_weighted_delta': mean, 'production_eligible': False, 'confirmation_not_run': True, 'plan_sha256': sha(OUT / 'plan.json')}
    save(OUT / 'selection.json', decision)
    if replay: save(OUT / 'replay_audit.json', {'passed': True, 'all_fit_calls_forbidden': True, 'all_models_arrays_contracts_metrics_exact': True, 'folds': list(delta)})
    print(json.dumps(decision), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay']); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck()))
    elif args.mode == 'prepare': prepare()
    else: run(args.mode == 'replay')
