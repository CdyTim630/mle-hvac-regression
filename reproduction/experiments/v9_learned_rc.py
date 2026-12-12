"""One frozen learned thermal-state hypothesis; pure NumPy/SciPy, one CPU thread.

These constrained recurrence coefficients are predictive parameters, not identified
physical resistances/capacitances. Validation temperatures never enter rollout.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_name] = '1'
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v9/learned_rc'
META = ['id', 'timestamp', 'household_id']
EXOG = ['Outdoor_Temperature', 'Indoor_HeatSetpoint', 'Indoor_CoolSetpoint', 'Schedule']
TARGET = 'indoor_temperature'
FOLDS = {'april': ('2017-04-01', '2017-05-01'), 'september': ('2017-09-01', '2017-10-01'),
         'march': ('2017-03-01', '2017-04-01'), 'august': ('2017-08-01', '2017-09-01'),
         'winter': ('2017-02-01', '2017-03-01')}
NAMES = ['outdoor_minus_previous', 'heat_positive_gap', 'negative_cool_positive_gap',
         'intercept', 'hour_sin', 'hour_cos', 'Home', 'Sleep', 'Away']
LOWER = np.array([0., 0., 0., -1., -1., -1., -1., -1., -1.])
UPPER = np.array([.2, .4, .4, 1., 1., 1., 1., 1., 1.])
PRIOR = np.array([.02, .2, .2, 0., 0., 0., 0., 0., 0.])
SPEC = {'coefficients': NAMES, 'lower_bounds': LOWER.tolist(), 'upper_bounds': UPPER.tolist(),
        'global_ridge_prior': PRIOR.tolist(), 'ridge_penalty': 1., 'local_minimum_pairs': 672,
        'local_shrinkage_pseudocount': 1344., 'blend_rc_weight': .1,
        'numeric_ffill_grid_steps': 4, 'numeric_fallback_outdoor_heat_cool': [70., 65., 75.],
        'solver': {'method': 'bvls', 'tol': 1e-10, 'max_iter': 100}, 'cpu_threads': 1}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def ahash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode() + str(value.shape).encode() + value.tobytes()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, f'Immutable artifact differs: {path}'
    else: path.write_text(text)


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): np.testing.assert_array_equal(np.load(path), value)
    else: np.save(path, value)


def baseline(fold):
    if fold in ['april', 'september']:
        ip = ROOT / f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy'
        pp = ROOT / f'experiments/results/neural/{fold}_frozen_v3_development.npy'; column = 0
    elif fold == 'winter':
        ip = ROOT / 'optimized/winter_indoor/ids.npy'
        pp = ROOT / 'optimized/winter_indoor/blend_25pct_neural.npy'; column = None
    else:
        ip = ROOT / f'optimized/frozen_v4/{fold}/ids.npy'
        pp = ROOT / f'optimized/frozen_v4/{fold}/predictions.npy'; column = 0
    p = np.load(pp)
    return np.load(ip), p if column is None else p[:, column], {
        'ids': {'path': str(ip.relative_to(ROOT)), 'sha256': sha(ip)},
        'predictions': {'path': str(pp.relative_to(ROOT)), 'sha256': sha(pp)}}


def covariates(frame):
    """Causal exogenous preprocessing only, independently for each household."""
    f = frame[META + EXOG].copy().reset_index(drop=True)
    assert not f.duplicated(['household_id', 'timestamp']).any()
    row_values = np.empty((len(f), 9)); grids = {}
    for hh, part in f.groupby('household_id', sort=True):
        part = part.sort_values('timestamp')
        grid = pd.date_range(part.timestamp.min(), part.timestamp.max(), freq='30min')
        supplied = part.set_index('timestamp')[EXOG].reindex(grid)
        numeric = supplied[EXOG[:3]].ffill(limit=SPEC['numeric_ffill_grid_steps']).to_numpy(float)
        reset = ~np.isfinite(numeric).all(axis=1)
        numeric = np.where(np.isfinite(numeric), numeric, np.array(SPEC['numeric_fallback_outdoor_heat_cool']))
        hour = grid.hour.to_numpy() + grid.minute.to_numpy() / 60.
        schedule = supplied.Schedule.fillna('missing')
        x = np.column_stack([numeric, np.ones(len(grid)), np.sin(2 * np.pi * hour / 24),
                             np.cos(2 * np.pi * hour / 24), *(schedule.eq(s).to_numpy(float) for s in ['Home', 'Sleep', 'Away'])])
        where = grid.get_indexer(part.timestamp)
        assert (where >= 0).all()
        row_values[part.index] = x[where]
        grids[int(hh)] = {'time': grid, 'x': x, 'reset': reset}
    assert np.isfinite(row_values).all()
    return row_values, grids


def design(previous, current):
    previous = np.asarray(previous)
    return np.column_stack([current[:, 0] - previous, np.maximum(current[:, 1] - previous, 0.),
                            -np.maximum(previous - current[:, 2], 0.), current[:, 3:]])


def check_beta(beta):
    beta = np.asarray(beta)
    assert beta.shape == (9,) and np.isfinite(beta).all()
    assert (beta >= LOWER - 1e-10).all() and (beta <= UPPER + 1e-10).all()
    assert beta[:3].sum() <= 1 + 1e-10


def advance(state, current, beta):
    # Same current-interval covariates and previous-temperature design as fitting.
    value = state + (current[0] - state) * beta[0]
    value += max(current[1] - state, 0.) * beta[1] - max(state - current[2], 0.) * beta[2]
    value += current[3:] @ beta[3:]
    if not np.isfinite(value): raise FloatingPointError('Non-finite free-running state')
    return float(value)


def training_pairs(fit, current):
    """Both temperature endpoints and both row IDs belong to fit, exactly 30min."""
    f = fit[META + [TARGET]].copy().reset_index(drop=True)
    f['_position'] = np.arange(len(f)); f = f.sort_values(['household_id', 'timestamp'])
    previous = f.shift(1)
    use = (f.household_id.eq(previous.household_id) &
           f.timestamp.sub(previous.timestamp).eq(pd.Timedelta(minutes=30)) &
           np.isfinite(f[TARGET]) & np.isfinite(previous[TARGET])).to_numpy()
    pos = f.loc[use, '_position'].to_numpy(int)
    before = previous.loc[use, TARGET].to_numpy(float); after = f.loc[use, TARGET].to_numpy(float)
    return {'x': design(before, current[pos]), 'delta': after - before,
            'household': f.loc[use, 'household_id'].to_numpy(int),
            'pair_ids': np.column_stack([previous.loc[use, 'id'].to_numpy(np.int64), f.loc[use, 'id'].to_numpy(np.int64)]),
            'pair_labels': np.column_stack([before, after])}


def bounded_fit(x, y, center):
    penalty = np.sqrt(SPEC['ridge_penalty'])
    result = lsq_linear(np.vstack([x, penalty * np.eye(9)]), np.r_[y, penalty * center],
                        bounds=(LOWER, UPPER), **SPEC['solver'])
    assert result.success, result.message
    check_beta(result.x)
    return result.x, {'status': int(result.status), 'iterations': int(result.nit), 'optimality': float(result.optimality)}


def fit_model(pairs):
    global_beta, global_solver = bounded_fit(pairs['x'], pairs['delta'], PRIOR)
    models = {}; info = {}
    for hh in np.unique(pairs['household']):
        use = pairs['household'] == hh; n = int(use.sum())
        if n >= SPEC['local_minimum_pairs']:
            local, solver = bounded_fit(pairs['x'][use], pairs['delta'][use], global_beta)
            weight = n / (n + SPEC['local_shrinkage_pseudocount'])
            beta = (1 - weight) * global_beta + weight * local
        else: beta = global_beta.copy(); weight = 0.; solver = None; local = None
        check_beta(beta); models[str(int(hh))] = beta.tolist()
        info[str(int(hh))] = {'pairs': n, 'local_weight': weight, 'solver': solver,
                              'unshrunk_local': None if local is None else local.tolist()}
    return {'global': global_beta.tolist(), 'households': models, 'global_solver': global_solver,
            'household_summary': info}


def rollout(cov, fit_temperatures, requested, model, start, end):
    """Only fit temperatures strictly before start can initialize the state."""
    cov = cov.loc[cov.timestamp.lt(end), META + EXOG].copy().reset_index(drop=True)
    _, grids = covariates(cov)
    prior = fit_temperatures.loc[fit_temperatures.timestamp.lt(start), META + [TARGET]].copy()
    prior = prior.loc[np.isfinite(prior[TARGET])].sort_values('timestamp')
    answer = np.empty(len(requested)); diagnostics = {'training_label_initializations': 0,
        'feature_only_initializations': 0, 'external_missing_state_resets': 0, 'simulated_steps': 0, 'households': {}}
    requested = requested[META].copy().reset_index(drop=True)
    for hh, rows in requested.groupby('household_id', sort=True):
        grid = grids[int(hh)]; times, x = grid['time'], grid['x']
        beta = np.asarray(model['households'].get(str(int(hh)), model['global'])); check_beta(beta)
        history = prior.loc[prior.household_id.eq(hh)]
        if len(history):
            last = history.iloc[-1]; previous_time = last.timestamp
            initial_pos = int(times.get_indexer([previous_time])[0]); assert initial_pos >= 0
            state = float(last[TARGET]); begin = initial_pos + 1
            initial_id = int(last.id); diagnostics['training_label_initializations'] += 1
        else:
            begin = 0; state = float((x[begin, 1] + x[begin, 2]) / 2)
            previous_time = None; initial_id = None; diagnostics['feature_only_initializations'] += 1
        requested_pos = times.get_indexer(rows.timestamp)
        assert (requested_pos >= begin).all()
        wanted = dict(zip(requested_pos, rows.index.to_numpy(int))); resets = 0
        for k in range(begin, int(requested_pos.max()) + 1):
            if grid['reset'][k]:
                state = float((x[k, 1] + x[k, 2]) / 2); resets += 1
            state = advance(state, x[k], beta)
            if k in wanted: answer[wanted[k]] = state
        diagnostics['external_missing_state_resets'] += resets
        diagnostics['simulated_steps'] += int(requested_pos.max()) + 1 - begin
        diagnostics['households'][str(int(hh))] = {'initial_fit_id': initial_id,
            'initial_fit_timestamp': None if previous_time is None else str(previous_time),
            'external_missing_resets': resets}
    assert np.isfinite(answer).all()
    return answer, diagnostics


def checks():
    rng = np.random.default_rng(61015)
    # Algebraic identity and non-expansive scalar-state update, including inverted setpoints.
    for _ in range(500):
        beta = rng.uniform(LOWER, UPPER); check_beta(beta)
        current = np.r_[rng.uniform(0, 100, 3), 1., rng.uniform(-1, 1, 2), rng.integers(0, 2, 3)]
        state = rng.uniform(0, 100)
        np.testing.assert_allclose(advance(state, current, beta), state + design([state], current[None])[0] @ beta, atol=1e-12)
        d = (advance(state + 1e-5, current, beta) - advance(state, current, beta)) / 1e-5
        assert -1e-7 <= d <= 1 + 1e-7
    times = pd.date_range('2017-03-31 20:00', periods=20, freq='30min', tz='UTC')
    frame = pd.DataFrame({'id': np.arange(40), 'timestamp': list(times) * 2, 'household_id': [1] * 20 + [2] * 20,
        'Outdoor_Temperature': 50., 'Indoor_HeatSetpoint': 65., 'Indoor_CoolSetpoint': 75., 'Schedule': 'Home', TARGET: 70.})
    start = times[8]; end = times[-1] + pd.Timedelta(minutes=30)
    fit = frame.loc[frame.timestamp.lt(start)]; req = frame.loc[frame.timestamp.ge(start)].reset_index(drop=True)
    model = {'global': PRIOR.tolist(), 'households': {}}
    p, d = rollout(frame, fit, req, model, start, end)
    changed = frame.copy(); changed.loc[changed.timestamp.ge(start), TARGET] = 1e20
    np.testing.assert_array_equal(p, rollout(changed, fit, req, model, start, end)[0])
    prefix = req.timestamp.lt(times[14]); changed.loc[changed.timestamp.ge(times[14]), 'Outdoor_Temperature'] = 1e10
    np.testing.assert_array_equal(p[prefix], rollout(changed, fit, req.loc[prefix], model, start, times[14])[0])
    changed.loc[changed.household_id.eq(2), 'Outdoor_Temperature'] = -1000.
    q = rollout(changed, fit, req, model, start, end)[0]
    np.testing.assert_array_equal(p[(req.household_id.eq(1) & prefix)], q[(req.household_id.eq(1) & prefix)])
    permutation = rng.permutation(len(req))
    np.testing.assert_array_equal(p[permutation], rollout(frame, fit, req.iloc[permutation], model, start, end)[0])
    future_fit = fit.copy(); future_fit.timestamp += pd.Timedelta(days=90)
    _, future_d = rollout(frame, future_fit, req, model, start, end)
    assert future_d['training_label_initializations'] == 0
    broken = frame.drop(index=[2, 3, 4, 5, 6, 7])
    _, gap_d = rollout(broken, broken.loc[broken.timestamp.lt(start)], req, model, start, end)
    assert gap_d['external_missing_state_resets'] > 0
    fit_x, _ = covariates(fit); pairs = training_pairs(fit, fit_x)
    assert len(pairs['delta']) == 14
    assert d['training_label_initializations'] == 2
    return {'step_design_identity': True, 'coefficient_sum_le1': True, 'state_nonexpansive': True,
            'held_target_invariance': True, 'future_covariate_prefix_invariance': True,
            'household_isolation': True, 'arbitrary_requested_order': True, 'future_fit_label_initialization_forbidden': True,
            'long_external_gap_feature_only_reset': True, 'training_pair_exact30min': True}


def prepare():
    guard = checks()
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'hypothesis': 'Learned stable household thermal recurrence adds an extrapolating inductive bias to current indoor predictions; fitted coefficients are not identified physical RC parameters.',
        'spec': SPEC, 'equation': 'T[k]=T[k-1]+alpha*(O[k]-T[k-1])+bh*max(H[k]-T[k-1],0)-bc*max(T[k-1]-C[k],0)+signed current hour/schedule terms',
        'training': 'Same-household exactly30min pairs; both finite T endpoints and IDs in fit mask. Current-interval exogenous preprocessing is identical to rollout. No validation target, one-step score or early stopping used to select model.',
        'initialization': 'Last finite fit T strictly before horizon start; simulate all intervening30min grid steps. If absent, initialize from first supplied feature-only setpoint midpoint. Never use future fit labels in winter.',
        'gap_policy': 'Numeric outdoor/heat/cool forward-fill at most4 grid steps, then fallback70/65/75. Any unresolved required exogenous at a step triggers midpoint state reset before the update. Missing schedule is all-zero dummy. No validation-label resets.',
        'fit_scope': 'Forward: every row strictly before horizon; retrospective winter: Apr-Sep only and validation February, same-household subset matching winter control.',
        'development': ['april', 'september'], 'blend': '.9 current indoor + .1 learned RC; other three targets unchanged',
        'baseline_scope': 'Existing full v4-indoor recipe development analogues used by TCN; April legacy heads retain original development counts, not asserted to be final September-count refits.',
        'baselines': {f: baseline(f)[2] for f in ['april', 'september']},
        'gates': {'each_indoor_delta_le': 0., 'mean_weighted_delta_le': -.001},
        'failure_policy': 'April necessary gate fail-fast; no September if worse. One candidate, no coefficient/penalty/blend/gap/grid rescue.',
        'confirmation': 'Only if development passes, freeze fixed March/August forward and Apr-Sep-to-Feb winter, same model rules; forward meanweighted<0, each forward indoor delta<=.01, winter<=0. No test CSV before confirmation.',
        'source_sha256': sha(__file__), 'input_sha256': {'experiments/cache/train.pkl': sha(ROOT / 'experiments/cache/train.pkl')},
        'guards': guard}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan)
    print(json.dumps({'prepared': True, 'plan_sha256': sha(OUT / 'plan.json'), 'guards': guard}), flush=True)


def run(fold, replay=False):
    plan = json.loads((OUT / 'plan.json').read_text()); assert plan['source_sha256'] == sha(__file__)
    for name, value in plan['input_sha256'].items(): assert sha(ROOT / name) == value
    if fold != 'april':
        first = json.loads((OUT / 'april/metrics.json').read_text()); assert first['indoor_delta'] <= 0
    if fold not in plan['development']:
        assert json.loads((OUT / 'selection.json').read_text())['accepted']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    start, end = (pd.Timestamp(s, tz='UTC') for s in FOLDS[fold])
    fm = raw.timestamp.lt(start) if fold != 'winter' else raw.timestamp.ge(pd.Timestamp('2017-04-01', tz='UTC')) & raw.timestamp.lt(pd.Timestamp('2017-10-01', tz='UTC'))
    vm = raw.timestamp.ge(start) & raw.timestamp.lt(end)
    if fold == 'winter': vm &= raw.household_id.isin(raw.loc[fm, 'household_id'].unique())
    fit = raw.loc[fm, META + EXOG + [TARGET]].reset_index(drop=True)
    valid = raw.loc[vm, META].reset_index(drop=True)
    bid, base, provenance = baseline(fold); np.testing.assert_array_equal(bid, valid.id.to_numpy())
    if fold in plan['baselines']: assert provenance == plan['baselines'][fold]
    # Drop all target columns before any exogenous preprocessing or simulation.
    cov = raw[META + EXOG].copy()
    cov_fit = cov.loc[fm].reset_index(drop=True); current, _ = covariates(cov_fit)
    pairs = training_pairs(fit, current); directory = OUT / fold; directory.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    if replay: model = json.loads((directory / 'model.json').read_text())
    else:
        assert not (directory / 'model.json').exists(), 'Use --predict-only for saved models'
        with threadpool_limits(limits=1): model = fit_model(pairs)
        save(directory / 'model.json', model)
        save(directory / 'fit_runtime.json', {'seconds': time.monotonic() - started, 'cpu_threads': 1})
    prediction, rollout_info = rollout(cov, fit[META + [TARGET]], valid, model, start, end)
    candidate = (1 - SPEC['blend_rc_weight']) * base + SPEC['blend_rc_weight'] * prediction
    # First access to held temperatures occurs only after all rollout is complete.
    y = raw.loc[vm, TARGET].to_numpy(float); observed = np.isfinite(y)
    before, after, standalone = [float(np.mean(abs(y[observed] - p[observed]))) for p in [base, candidate, prediction]]
    report = {'fold': fold, 'baseline_mae': before, 'candidate_mae': after, 'standalone_rc_mae': standalone,
        'indoor_delta': after - before, 'weighted_delta': .4 * (after - before), 'observed_rows': int(observed.sum()),
        'training_pairs': len(pairs['delta']), 'trained_households': len(model['households']),
        'local_models': sum(v['local_weight'] > 0 for v in model['household_summary'].values()),
        'baseline_sources': provenance, 'plan_sha256': sha(OUT / 'plan.json'), 'other_targets_unchanged': True}
    for name, value in [('ids', valid.id.to_numpy()), ('baseline', base), ('rc', prediction), ('candidate', candidate),
                        ('fit_ids', fit.id.to_numpy()), ('pair_ids', pairs['pair_ids']), ('pair_labels', pairs['pair_labels'])]:
        save_array(directory / f'{name}.npy', value)
    save(directory / 'rollout.json', rollout_info)
    save(directory / 'manifest.json', {'plan_sha256': sha(OUT / 'plan.json'), 'source_sha256': sha(__file__),
        'fit_ids_hash': ahash(fit.id.to_numpy()), 'fit_label_hash': ahash(fit[TARGET].to_numpy()),
        'pair_ids_hash': ahash(pairs['pair_ids']), 'pair_labels_hash': ahash(pairs['pair_labels']),
        'design_hash': ahash(pairs['x']), 'validation_ids_hash': ahash(valid.id.to_numpy()),
        'coefficient_constraints_passed': True, 'held_temperatures_passed_to_fit_or_rollout': False})
    save(directory / 'metrics.json', report); print(json.dumps(report), flush=True)
    if fold == 'april' and after > before:
        save(OUT / 'selection.json', {'accepted': False, 'reason': 'April necessary non-worse gate failed', 'september_scored': False, 'plan_sha256': sha(OUT / 'plan.json')})
    elif fold == 'september':
        deltas = [json.loads((OUT / f'{f}/metrics.json').read_text())['indoor_delta'] for f in plan['development']]
        mean = .4 * float(np.mean(deltas))
        save(OUT / 'selection.json', {'accepted': all(d <= 0 for d in deltas) and mean <= -.001,
            'indoor_deltas': deltas, 'mean_weighted_delta': mean, 'plan_sha256': sha(OUT / 'plan.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run', 'checks'])
    parser.add_argument('--fold', choices=list(FOLDS), default='april'); parser.add_argument('--predict-only', action='store_true')
    args = parser.parse_args()
    if args.mode == 'prepare': prepare()
    elif args.mode == 'checks': print(json.dumps(checks()))
    elif args.predict_only:
        def forbidden(*a, **k): raise AssertionError('Fitting forbidden during saved-checkpoint replay')
        bounded_fit = forbidden; fit_model = forbidden; lsq_linear = forbidden
        run(args.fold, replay=True)
    else: run(args.fold)
