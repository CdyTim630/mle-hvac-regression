"""One frozen monotone heating-occurrence GAM, retaining deployed positive heads.

Only the GAM is conditionally monotone in each gap coordinate. The 50/50 mixture
with an unconstrained legacy classifier is not claimed globally monotone.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
for _key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '3'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/heating_gam'
TARGET = 'heating_energy'
ROUNDS = {'classifier': 580, '0.1': 91, '0.3': 299, '0.5': 538}
LEVELS = [.1, .3, .5]
FOLDS = {'april': (4, 5), 'september': (9, 10), 'winter': (2, 3),
         'march': (3, 4), 'may': (5, 6), 'july': (7, 8), 'august': (8, 9)}
FORWARD = ['march', 'may', 'july', 'august']
SPEC = {'outdoor_gap_knots_F': [-30., -15., 0., 15., 30.], 'recovery_gap_knots_F': [-5., 0., 5., 10.],
    'global_ridge': 20., 'household_intercept_ridge': 100., 'global_intercept_penalty': 0.,
    'global_intercept_bounds': [-20., 20.], 'other_coefficient_absolute_bound': 8.,
    'gam_probability_weight': .5, 'cpu_threads': 3,
    'solver': {'method': 'L-BFGS-B', 'maxiter': 1000, 'maxls': 40, 'ftol': 1e-12, 'gtol': 1e-7},
    'no_class_weights': True, 'no_early_stopping': True, 'fixed_numeric_scales': True}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def ahash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists(): assert path.read_text() == text, f'Immutable artifact mismatch: {path}'
    else: path.write_text(text)


def array(path, a):
    if path.exists(): np.testing.assert_array_equal(np.load(path), a)
    else: np.save(path, a)


def ramps(gap, knots):
    """Adjacent capped ramps allow arbitrary nonnegative segment slopes.

    Below the first knot the response is flat; beyond the final knot the last
    column is an uncapped linear tail. This is monotone, not forced convex.
    """
    gap = np.asarray(gap, dtype=float); knots = np.asarray(knots, dtype=float)
    result = [np.clip((gap - a) / (b - a), 0., 1.) for a, b in zip(knots[:-1], knots[1:])]
    result.append(np.maximum((gap - knots[-1]) / (knots[-1] - knots[-2]), 0.))
    return np.column_stack(result)


def features(raw, extra, thermal):
    # Only named exogenous columns are touched; no actual indoor targets.
    heat = raw.Indoor_HeatSetpoint.fillna(extra.Indoor_HeatSetpoint_ewm_24).fillna(65.).to_numpy(float)
    outdoor = extra.Outdoor_Temperature_ewm_24.fillna(raw.Outdoor_Temperature).fillna(70.).to_numpy(float)
    cool = raw.Indoor_CoolSetpoint.fillna(75.).to_numpy(float)
    prior = thermal.thermal_tau72_gain10_prior.fillna(pd.Series((heat + cool) / 2, index=raw.index)).to_numpy(float)
    gap, recovery = heat - outdoor, heat - prior
    pieces = [np.ones((len(raw), 1)), ramps(gap, SPEC['outdoor_gap_knots_F']), ramps(recovery, SPEC['recovery_gap_knots_F'])]
    names = ['intercept'] + [f'outdoor_gap_segment_{i}' for i in range(5)] + [f'recovery_gap_segment_{i}' for i in range(4)]
    hour = raw.timestamp.dt.hour.to_numpy() + raw.timestamp.dt.minute.to_numpy() / 60.
    schedule = raw.Schedule.fillna('missing').astype(str)
    group = np.select([schedule.eq('Home'), schedule.eq('Sleep'), schedule.eq('Away'), schedule.str.startswith('custom_'), schedule.eq('missing')],
                      ['Home', 'Sleep', 'Away', 'custom', 'missing'], default='other')
    values = [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), raw.timestamp.dt.dayofweek.ge(5).to_numpy(float)]
    names += ['hour_sin', 'hour_cos', 'weekend']
    for name in ['Sleep', 'Away', 'custom', 'missing', 'other']:
        values.append((group == name).astype(float)); names.append('schedule_' + name)
    for name, mask in [('heat_current_missing', raw.Indoor_HeatSetpoint.isna()), ('outdoor_ewm_missing', extra.Outdoor_Temperature_ewm_24.isna()), ('thermal_prior_missing', thermal.thermal_tau72_gain10_prior.isna())]:
        values.append(mask.to_numpy(float)); names.append(name)
    pieces.append(np.column_stack(values)); x = np.ascontiguousarray(np.concatenate(pieces, axis=1))
    assert x.shape == (len(raw), len(names)) and np.isfinite(x).all()
    return x, names, {'outdoor_gap': gap, 'recovery_gap': recovery}


def objective(theta, x, y, homes, penalties):
    ng = x.shape[1]; z = x @ theta[:ng] + theta[ng:][homes]
    error = expit(z) - y
    loss = (np.logaddexp(0., z).sum() - np.dot(y, z) + .5 * np.dot(penalties, theta * theta)) / len(y)
    gradient = np.r_[x.T @ error, np.bincount(homes, weights=error, minlength=len(theta) - ng)]
    gradient = (gradient + penalties * theta) / len(y)
    return float(loss), gradient


def fit_model(x, y, household, names):
    vocabulary = np.unique(household); homes = np.searchsorted(vocabulary, household)
    ng, nh = x.shape[1], len(vocabulary)
    penalties = np.r_[0., np.full(ng - 1, SPEC['global_ridge']), np.full(nh, SPEC['household_intercept_ridge'])]
    bounds = [tuple(SPEC['global_intercept_bounds'])] + [(0., 8.)] * 9 + [(-8., 8.)] * (ng - 10 + nh)
    initial = np.zeros(ng + nh); prevalence = np.clip(float(y.mean()), 1e-8, 1 - 1e-8)
    initial[0] = np.log(prevalence / (1 - prevalence))
    options = dict(SPEC['solver']); method = options.pop('method')
    with threadpool_limits(limits=SPEC['cpu_threads']):
        result = minimize(objective, initial, args=(x, y, homes, penalties), jac=True, method=method, bounds=bounds, options=options)
    if not result.success: raise RuntimeError(f'Frozen solver did not converge; no retuning allowed: {result.message}')
    assert np.isfinite(result.x).all() and (result.x[1:10] >= 0).all()
    return {'feature_names': names, 'global_coefficients': result.x[:ng].tolist(), 'household_vocabulary': vocabulary.tolist(),
        'household_intercepts': result.x[ng:].tolist(), 'observed_fit_rows': len(y), 'positive_fit_rows': int(y.sum()),
        'solver': {'success': bool(result.success), 'status': int(result.status), 'iterations': int(result.nit), 'function_calls': int(result.nfev),
                   'message': str(result.message), 'penalized_fit_objective': float(result.fun)}}


def predict(model, x, household):
    lookup = {int(k): float(v) for k, v in zip(model['household_vocabulary'], model['household_intercepts'])}
    offset = np.array([lookup.get(int(h), 0.) for h in household])
    with threadpool_limits(limits=SPEC['cpu_threads']): p = expit(x @ np.asarray(model['global_coefficients']) + offset)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p


def median(p, quantiles):
    q = np.column_stack([np.zeros(len(p)), np.sort(np.maximum(quantiles, 0), axis=1)])
    levels = np.array([0., .1, .3, .5]); alpha = np.maximum(1 - .5 / np.maximum(p, 1e-12), 0)
    right = np.searchsorted(levels, alpha, side='right').clip(1, 3); left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left]); row = np.arange(len(p))
    return q[row, left] * (1 - fraction) + q[row, right] * fraction


def processed(p, q): return np.round(np.clip(median(p, q), 0., 60.) * 4) / 4


def control_sources(fold):
    if fold in ['april', 'september']:
        folder = ROOT / f'experiments/results/optimization_v9/heating_normalized/{fold}'
        return {'ids': folder / 'ids.npy', 'p': folder / 'probability.npy', 'q': folder / 'original_quantiles.npy', 'final': folder / 'baseline_prediction.npy'}
    if fold == 'winter':
        folder = ROOT / 'experiments/results/hurdle/thermal_noannual_cold_transfer'
        counts = json.loads((folder / 'metrics.json').read_text())['cold_transfer']['rounds'][TARGET]; assert counts == ROUNDS
        return {'ids': folder / 'cold_transfer_id.npy', 'p': folder / 'cold_transfer_heating_energy_probability.npy', 'q': folder / 'cold_transfer_heating_energy_quantiles.npy'}
    if fold in ['march', 'august']:
        folder = ROOT / f'optimized/frozen_v4/{fold}/models/heating_energy/heating_energy__hurdle_thermal_noannual'
        assert json.loads((folder / 'manifest.json').read_text())['spec']['rounds'] == ROUNDS
        return {'ids': folder / 'prediction_ids.npy', 'p': folder / 'probability.npy', 'q': folder / 'quantiles.npy'}
    return {}


def matched_control(fold, raw, fm, vm, spec, replay):
    sources = control_sources(fold)
    if sources:
        a = {k: np.load(v) for k, v in sources.items()}
        np.testing.assert_array_equal(a['ids'], raw.loc[vm, 'id'].to_numpy())
        if 'final' in a: np.testing.assert_array_equal(a['final'], processed(a['p'], a['q']))
        return a['p'], a['q'], {k: {'path': str(v.relative_to(ROOT)), 'sha256': sha(v)} for k, v in sources.items()}
    # Only May/July need new matching control heads, and only after all earlier gates.
    assert fold in ['may', 'july']; import lightgbm as lgb
    cache = ROOT / 'experiments/cache'; a = pd.read_pickle(cache / 'train_features.pkl')
    e = pd.read_pickle(cache / 'extra_features_train.pkl'); t = pd.read_pickle(cache / 'thermal_features_train.pkl')
    x = pd.concat([a, e.loc[:, ~e.columns.str.startswith('future_')], t], axis=1)[spec['features']]
    assert x.index.equals(raw.index)
    folder = OUT / fold / 'matched_v4_control'; folder.mkdir(parents=True, exist_ok=True)
    source = {'spec': spec, 'fit_ids_hash': ahash(raw.loc[fm, 'id'].to_numpy()), 'fit_target_hash': ahash(raw.loc[fm, TARGET].to_numpy()), 'valid_ids_hash': ahash(raw.loc[vm, 'id'].to_numpy())}
    save(folder / 'manifest.json', source)
    pp = []; observed = fm & raw[TARGET].notna(); positive = observed & raw[TARGET].gt(0)
    for head, count in ROUNDS.items():
        path = folder / ('classifier.txt' if head == 'classifier' else f'q{head}.txt')
        if path.exists(): booster = lgb.Booster(model_file=str(path))
        else:
            assert not replay
            use = observed if head == 'classifier' else positive
            label = raw.loc[use, TARGET].gt(0).to_numpy(int) if head == 'classifier' else raw.loc[use, TARGET].to_numpy(float)
            params = dict(spec['parameters'], num_threads=3, objective='binary' if head == 'classifier' else 'quantile')
            if head != 'classifier': params['alpha'] = float(head)
            ds = lgb.Dataset(x.loc[use], label=label, categorical_feature=spec['categorical_features'])
            booster = lgb.train(params, ds, num_boost_round=count); booster.save_model(str(path))
        assert booster.num_trees() == count and booster.feature_name() == spec['features']
        pp.append(booster.predict(x.loc[vm], num_threads=3))
    p, q = pp[0], np.column_stack(pp[1:])
    for name, value in [('ids', raw.loc[vm, 'id'].to_numpy()), ('p', p), ('q', q)]: array(folder / f'{name}.npy', value)
    return p, q, {'new_fixed_matching_control': True, 'manifest_sha256': sha(folder / 'manifest.json')}


def summarize(frame, prediction, fit):
    y = frame[TARGET].to_numpy(float); observed = np.isfinite(y)
    cold = fit.assign(cold=fit.Outdoor_Temperature.lt(50) & fit[TARGET].notna()).groupby('household_id').cold.sum()
    known = frame.household_id.isin(fit.household_id).to_numpy(); support = frame.household_id.map(cold).fillna(0).to_numpy()
    masks = {'overall': observed, 'cold_below30': observed & frame.Outdoor_Temperature.lt(30).to_numpy(),
        'known_cold_ge336': observed & known & (support >= 336), 'known_cold_lt336': observed & known & (support < 336),
        'new_household': observed & ~known, 'truth_zero': observed & (y == 0), 'truth_positive': observed & (y > 0),
        'false_zero': observed & (prediction == 0) & (y > 0), 'false_positive': observed & (prediction > 0) & (y == 0)}
    return {k: {'rows': int(m.sum()), 'mae': float(np.mean(abs(prediction[m] - y[m]))) if m.any() else None,
                 'contribution_to_overall_mae': float(np.sum(abs(prediction[m] - y[m])) / observed.sum())} for k, m in masks.items()}


def checks():
    rng = np.random.default_rng(1015)
    for knots in [SPEC['outdoor_gap_knots_F'], SPEC['recovery_gap_knots_F']]:
        grid = np.r_[-1e6, np.linspace(-100, 100, 1001), 1e6]
        basis = ramps(grid, knots); assert np.isfinite(basis).all() and (np.diff(basis, axis=0) >= 0).all()
        beta = rng.uniform(0, 8, len(knots)); p = expit(-20 + basis @ beta)
        assert np.isfinite(p).all() and (np.diff(p) >= 0).all()
        assert basis[-1, -1] > basis[-2, -1]  # Tail is not clipped.
    n = 12; raw = pd.DataFrame({'timestamp': pd.date_range('2017-01-01', periods=n, freq='30min', tz='UTC'),
        'household_id': [1] * n, 'Indoor_HeatSetpoint': np.nan, 'Indoor_CoolSetpoint': np.nan,
        'Outdoor_Temperature': np.nan, 'Schedule': [None, 'Home', 'Away', 'Sleep', 'custom_x', 'unseen'] * 2,
        'indoor_temperature': 1e15, 'heating_energy': -1e15})
    extra = pd.DataFrame({'Indoor_HeatSetpoint_ewm_24': [np.nan] * n, 'Outdoor_Temperature_ewm_24': [np.nan] * n})
    thermal = pd.DataFrame({'thermal_tau72_gain10_prior': [np.nan] * n})
    x, names, _ = features(raw, extra, thermal)
    changed = raw.copy(); changed['indoor_temperature'] = -1e20; changed['heating_energy'] = 1e20
    np.testing.assert_array_equal(x, features(changed, extra, thermal)[0])
    np.testing.assert_array_equal(x[:5], features(raw.iloc[:5], extra.iloc[:5], thermal.iloc[:5])[0])
    theta = rng.normal(0, .1, len(names) + 2); homes = np.arange(n) % 2; y = rng.integers(0, 2, n).astype(float)
    penalties = np.r_[0., np.full(len(names) - 1, 20.), 100., 100.]
    _, gradient = objective(theta, x, y, homes, penalties)
    error = 0.
    for j in range(len(theta)):
        a, b = theta.copy(), theta.copy(); a[j] += 1e-6; b[j] -= 1e-6
        numeric = (objective(a, x, y, homes, penalties)[0] - objective(b, x, y, homes, penalties)[0]) / 2e-6
        error = max(error, abs(numeric - gradient[j]))
    assert error < 1e-7
    model = {'global_coefficients': np.zeros(len(names)).tolist(), 'household_vocabulary': [1], 'household_intercepts': [1.]}
    np.testing.assert_array_equal(predict(model, x, np.full(n, 999)), np.full(n, .5))
    return {'basis_and_component_probability_monotone': True, 'uncapped_extreme_tail_finite_probability': True,
        'missing_and_unknown_schedule_finite': True, 'unknown_household_offset_zero': True,
        'actual_indoor_and_energy_target_invariance': True, 'feature_prefix_invariance': True,
        'analytic_objective_gradient_numeric_check_max_difference': error,
        'no_claim_final_legacy_probability_mix_monotone': True}


def prepare():
    recipe = json.loads((ROOT / 'experiments/recipes/frozen_v4.json').read_text()); spec = recipe['components']['heating_energy__hurdle_thermal_noannual']
    assert spec['rounds'] == ROUNDS and recipe['neural']['weights'][2] == 0 and recipe['energy_quantum'] == .25
    assert recipe['targets'][TARGET] == {'members': [{'component': 'heating_energy__hurdle_thermal_noannual', 'weight': 1.}], 'local_weight': 0, 'zero_threshold': 0, 'cap': 60}
    paths = [Path(__file__), ROOT / 'experiments/recipes/frozen_v4.json', OUT / 'historical_diagnostics.json']
    paths += [ROOT / 'experiments/cache' / s for s in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    controls = {fold: {k: {'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for k, p in control_sources(fold).items()} for fold in FOLDS}
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'hypothesis': 'Heating false-zero errors under cold covariate shift may improve through shared monotone gap-response extrapolation plus ridge-shrunk household intercepts.',
        'spec': SPEC, 'candidate_count': 1, 'loss': 'Mean unweighted binomial negative log likelihood plus ridge penalties divided by observed fit N; intercept unpenalized. Ridge is not asserted to equal pseudo-observations.',
        'training': 'Only finite heating fit labels converted to Y>0. All forward fit timestamps strictly before cutoff; winter fit Apr-Sep. Fit-only household vocabulary. No actual indoor targets and no validation inputs in optimization/scaler/vocabulary.',
        'features': 'Capped adjacent ramps plus uncapped tail of HeatSetpoint-OutdoorEW24 and HeatSetpoint-target-free thermal prior; hour sin/cos, weekend, fixed schedule groups and missing flags. No annual coordinates.',
        'missing': 'Heat current -> causal HeatEW24 ->65; outdoor EW24->current outdoor->70; cooling setpoint->75; thermal prior->current imputed heat/cool midpoint. Missing schedule fixed group; unknown HH intercept0.',
        'monotonicity_scope': 'Each GAM gap partial dependence is monotone conditional on the other coordinate and covariates. Whole 50/50 legacy probability mixture need not be monotone. Capped ramps do not impose convexity.',
        'candidate': '.5 original v4 occurrence probability +.5 GAM probability; unchanged original positive quantiles, zero/positive CDF median, clip[0,60], nearest.25. Other3targets unchanged.',
        'control_rounds_all_folds': ROUNDS, 'control_spec': spec, 'controls': controls,
        'control_missing_policy': 'Only May/July lack saved matching heads; after development and winter pass, fit exactly580/91/299/538 under this v10 directory, no earlystop. Every other fold reuses pinned arrays.',
        'development': ['april', 'september'], 'development_gates': {'each_target_delta_le': 0., 'mean_weighted_delta_le': -.001},
        'confirmation_order': ['winter', *FORWARD], 'confirmation_gates': {'winter_delta_le': 0., 'forward_improve_count_ge': 3, 'forward_mean_weighted_delta_lt': 0., 'each_forward_delta_le': .01},
        'failure_policy': 'Run both development folds. If rejected no confirmation; if winter fails stop forward. No new weight, ridge, knots, threshold or feature rescue after scores.',
        'historical_validation_exposure': 'Existing errors were inspected to form this hypothesis; these folds are not claimed pristine holdouts. Frozen settings precede all new GAM scores.',
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths}, 'selfchecks': checks()}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print(json.dumps({'prepared': True, 'plan_sha256': sha(OUT / 'plan.json'), 'selfchecks': plan['selfchecks']}), flush=True)


def run(fold, replay=False):
    plan = json.loads((OUT / 'plan.json').read_text())
    for name, value in plan['source_sha256'].items(): assert sha(ROOT / name) == value, name
    for entries in plan['controls'].values():
        for item in entries.values(): assert sha(ROOT / item['path']) == item['sha256'], item['path']
    if fold not in plan['development']:
        assert json.loads((OUT / 'development_selection.json').read_text())['accepted']
        if fold != 'winter': assert json.loads((OUT / 'winter/metrics.json').read_text())['delta'] <= 0
    cache = ROOT / 'experiments/cache'; raw = pd.read_pickle(cache / 'train.pkl')
    # No actual indoor/cooling/fan labels are retained by this new learner.
    raw = raw[['id', 'timestamp', 'household_id', 'Schedule', 'Indoor_HeatSetpoint', 'Indoor_CoolSetpoint', 'Outdoor_Temperature', TARGET]]
    extra = pd.read_pickle(cache / 'extra_features_train.pkl')[['Indoor_HeatSetpoint_ewm_24', 'Outdoor_Temperature_ewm_24']]
    thermal = pd.read_pickle(cache / 'thermal_features_train.pkl')[['thermal_tau72_gain10_prior']]
    assert raw.index.equals(extra.index) and raw.index.equals(thermal.index)
    x, names, gaps = features(raw, extra, thermal); del extra, thermal
    first, last = FOLDS[fold]
    fm = raw.timestamp.dt.month.lt(first) if fold != 'winter' else raw.timestamp.dt.month.ge(4)
    vm = raw.timestamp.dt.month.ge(first) & raw.timestamp.dt.month.lt(last)
    assert not (fm & vm).any()
    observed = fm & np.isfinite(raw[TARGET]); fit = raw.loc[fm].reset_index(drop=True)
    xv = x[vm]; ids = raw.loc[vm, 'id'].to_numpy(); hvalid = raw.loc[vm, 'household_id'].to_numpy()
    folder = OUT / fold; folder.mkdir(exist_ok=True, parents=True)
    pold, qold, control_provenance = matched_control(fold, raw, fm, vm, plan['control_spec'], replay)
    started = time.monotonic()
    if replay: model = json.loads((folder / 'model.json').read_text())
    else:
        assert not (folder / 'model.json').exists(), 'Use predict-only for saved model'
        model = fit_model(x[observed], raw.loc[observed, TARGET].gt(0).to_numpy(float), raw.loc[observed, 'household_id'].to_numpy(), names)
        save(folder / 'model.json', model); save(folder / 'timing.json', {'seconds': time.monotonic() - started, 'cpu_threads': 3})
    assert model['feature_names'] == names
    pgam = predict(model, xv, hvalid); pmix = .5 * pold + .5 * pgam
    base, candidate = processed(pold, qold), processed(pmix, qold)
    for name, values in [('ids', ids), ('observed_fit_ids', raw.loc[observed, 'id'].to_numpy()), ('observed_fit_positive_labels', raw.loc[observed, TARGET].gt(0).to_numpy('uint8')),
                         ('old_probability', pold), ('gam_probability', pgam), ('mixed_probability', pmix), ('unchanged_quantiles', qold), ('baseline', base), ('candidate', candidate)]:
        array(folder / f'{name}.npy', values)
    # Evaluation labels first enter any scoring here, after complete predictions.
    valid = raw.loc[vm].reset_index(drop=True); reports = {k: summarize(valid, value, fit) for k, value in [('baseline', base), ('candidate', candidate)]}
    delta = reports['candidate']['overall']['mae'] - reports['baseline']['overall']['mae']
    reports.update({'fold': fold, 'delta': delta, 'weighted_delta': .2 * delta, 'control_provenance': control_provenance,
        'plan_sha256': sha(OUT / 'plan.json'), 'other_targets_unchanged': True,
        'probability_diagnostics': {'gam_min': float(pgam.min()), 'gam_max': float(pgam.max()), 'old_mean': float(pold.mean()), 'gam_mean': float(pgam.mean()),
            'zero_to_positive_rows': int(((base == 0) & (candidate > 0)).sum()), 'positive_to_zero_rows': int(((base > 0) & (candidate == 0)).sum())}})
    save(folder / 'manifest.json', {'plan_sha256': sha(OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(raw.loc[observed, 'id'].to_numpy()),
        'observed_fit_original_target_hash': ahash(raw.loc[observed, TARGET].to_numpy()), 'fit_design_hash': ahash(x[observed]),
        'validation_design_hash': ahash(xv), 'validation_ids_hash': ahash(ids), 'fit_household_vocabulary': model['household_vocabulary'],
        'fixed_scaling_no_fitted_scaler': True, 'feature_names': names, 'model_sha256': sha(folder / 'model.json'), 'validation_targets_used_in_fitting': False})
    save(folder / 'metrics.json', reports); print(json.dumps(reports), flush=True)
    if all((OUT / f / 'metrics.json').exists() for f in plan['development']):
        deltas = [json.loads((OUT / f / 'metrics.json').read_text())['delta'] for f in plan['development']]
        mean = .2 * float(np.mean(deltas))
        save(OUT / 'development_selection.json', {'accepted': all(d <= 0 for d in deltas) and mean <= -.001,
            'target_deltas': dict(zip(plan['development'], deltas)), 'mean_weighted_delta': mean, 'plan_sha256': sha(OUT / 'plan.json')})
    if fold == 'winter' and delta > 0:
        save(OUT / 'confirmation_selection.json', {'accepted': False, 'reason': 'Winter necessary gate failed', 'forward_scored': [], 'winter_delta': delta})
    if all((OUT / f / 'metrics.json').exists() for f in plan['confirmation_order']):
        winter = json.loads((OUT / 'winter/metrics.json').read_text())['delta']
        dd = {f: json.loads((OUT / f / 'metrics.json').read_text())['delta'] for f in FORWARD}; mean = .2 * float(np.mean(list(dd.values())))
        save(OUT / 'confirmation_selection.json', {'accepted': winter <= 0 and sum(d < 0 for d in dd.values()) >= 3 and mean < 0 and max(dd.values()) <= .01,
            'winter_delta': winter, 'forward_deltas': dd, 'forward_mean_weighted_delta': mean})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run', 'checks'])
    parser.add_argument('--fold', choices=list(FOLDS), default='april'); parser.add_argument('--predict-only', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare': prepare()
    elif args.mode == 'checks': print(json.dumps(checks()))
    else:
        if args.predict_only:
            def forbidden(*a, **k): raise AssertionError('Fit forbidden in saved-model replay')
            fit_model = forbidden; minimize = forbidden
        run(args.fold, replay=args.predict_only)
