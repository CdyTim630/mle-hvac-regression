"""One monotone, identity-shrunk heating occurrence calibrator from earlier OOF.

No native model fitting here. Real-data prepare/fit require a source-only review.
Only heating output is decoded anew; saved fan inputs remain untouched.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
for _name in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(_name, '1')
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/results/optimization_v10'
OUT = BASE / 'heating_oof_sigmoid'
KEY = 'heating_energy__hurdle_thermal_noannual'
MONTHS = {'march': 3, 'april': 4, 'may': 5, 'july': 7, 'august': 8, 'september': 9}
FIT_MONTHS = {'april': ['march'], 'september': ['march', 'may', 'july', 'august']}
EPSILON = 1e-12
RIDGE = 64.
INITIAL = np.array([1., 0.])
OPTIONS = {'maxiter': 1000, 'maxls': 40, 'ftol': 1e-12, 'gtol': 1e-9}
KKT_TOLERANCE = 2e-7


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def valid_probability(p):
    p = np.asarray(p, dtype=np.float64)
    assert p.ndim == 1 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return p


def logits(p):
    p = np.clip(valid_probability(p), EPSILON, 1 - EPSILON)
    return np.log(p) - np.log1p(-p)


def month_weights(months):
    months = np.asarray(months)
    values, counts = np.unique(months, return_counts=True)
    assert months.ndim == 1 and len(months) and len(values)
    w = np.empty(len(months), dtype=np.float64)
    for month, n in zip(values, counts):
        w[months == month] = len(months) / (len(values) * int(n))
    np.testing.assert_allclose(w.sum(), len(months), rtol=1e-14)
    return w


def objective(theta, x, y, w):
    """Sum weighted NLL +64 distance-to-identity squared, divided by N."""
    a, b = np.asarray(theta, dtype=np.float64)
    z = a * x + b
    error = w * (expit(z) - y)
    penalty = np.array([a - 1, b])
    value = (np.dot(w, np.logaddexp(0, z) - y * z) + RIDGE * np.dot(penalty, penalty)) / len(y)
    gradient = (np.array([np.dot(error, x), error.sum()]) + 2 * RIDGE * penalty) / len(y)
    return float(value), gradient


def projected_gradient(theta, gradient):
    # At the lower bound a=0, a positive derivative satisfies the KKT condition.
    pg = np.asarray(gradient, dtype=np.float64).copy()
    if theta[0] == 0 and pg[0] > 0:
        pg[0] = 0
    return float(np.max(np.abs(pg)))


def fit_calibrator(p, binary, months):
    from scipy.optimize import minimize
    p = valid_probability(p)
    binary = np.asarray(binary, dtype=np.float64)
    months = np.asarray(months)
    assert len(p) > 0 and binary.shape == p.shape == months.shape
    assert np.isfinite(binary).all() and np.isin(binary, [0., 1.]).all()
    x, w = logits(p), month_weights(months)
    result = minimize(objective, INITIAL.copy(), args=(x, binary, w), method='L-BFGS-B',
                      jac=True, bounds=[(0., None), (None, None)], options=OPTIONS)
    value, gradient = objective(result.x, x, binary, w)
    pg = projected_gradient(result.x, gradient)
    assert result.success and np.isfinite(result.x).all() and result.x[0] >= 0, result.message
    assert pg <= KKT_TOLERANCE, (result.message, pg)
    assert value <= objective(INITIAL, x, binary, w)[0] + 1e-12
    return result.x, {'success': bool(result.success), 'message': str(result.message),
                      'iterations': int(result.nit), 'normalized_objective': value,
                      'normalized_gradient': gradient.tolist(), 'projected_gradient_inf': pg}


def calibrate(p, theta):
    """No labels, IDs, calendar, household or other covariates in this interface."""
    p = valid_probability(p)
    theta = np.asarray(theta, dtype=np.float64)
    assert theta.shape == (2,) and np.isfinite(theta).all() and theta[0] >= 0
    # Exact identity avoids changing a quarter-rounding tie through exp/log error.
    # Other parameters use the declared clipped-logit sigmoid, including endpoints.
    if np.array_equal(theta, INITIAL):
        return p.copy()
    return expit(theta[0] * logits(p) + theta[1])


def median(p, quantiles):
    p = valid_probability(p)
    quantiles = np.asarray(quantiles, dtype=np.float64)
    assert quantiles.shape == (len(p), 3) and np.isfinite(quantiles).all()
    q = np.sort(np.maximum(quantiles, 0), axis=1)
    alpha = np.maximum(1 - .5 / np.maximum(p, 1e-12), 0)
    levels = np.array([0., .1, .3, .5])
    knots = np.column_stack([np.zeros(len(p)), q])
    right = np.searchsorted(levels, alpha, side='right').clip(1, 3)
    left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left])
    rows = np.arange(len(p))
    return knots[rows, left] * (1 - fraction) + knots[rows, right] * fraction


def final(p, quantiles):
    # Original lower heads are not clipped to60 before the interpolation.
    return np.round(np.clip(median(p, quantiles), 0, 60) * 4) / 4


def paths(fold):
    if fold in FIT_MONTHS:
        d = ROOT / 'experiments/results/optimization_v9/heating_normalized' / fold
        return {'ids': d/'ids.npy', 'p': d/'probability.npy', 'q': d/'original_quantiles.npy',
                'manifest': d/'manifest.json', 'baseline': d/'baseline_prediction.npy'}
    if fold in ['march', 'august']:
        d = ROOT / 'optimized/frozen_v4' / fold / 'models/heating_energy' / KEY
        return {'ids': d/'prediction_ids.npy', 'p': d/'probability.npy', 'q': d/'quantiles.npy',
                'manifest': d/'manifest.json'}
    assert fold in ['may', 'july']
    d = BASE / 'conditional_confidence/confirmation' / fold
    return {'ids': d/'ids.npy', 'p': d/'heating_p.npy', 'q': d/'heating_q.npy',
            'manifest': d/'energy_models/heating/classifier.json'}


def load_month(raw, fold):
    sub = raw.loc[raw.timestamp.dt.month.eq(MONTHS[fold])]
    src = paths(fold)
    ids = sub.id.to_numpy()
    np.testing.assert_array_equal(ids, np.load(src['ids']))
    p, q = valid_probability(np.load(src['p'])), np.load(src['q'])
    assert len(p) == len(sub) and q.shape == (len(sub), 3) and np.isfinite(q).all()
    baseline = final(p, q)
    if 'baseline' in src:
        np.testing.assert_array_equal(baseline, np.load(src['baseline']))
    return sub, p, q, baseline


def selfcheck():
    # These synthetic-only optimizations never read project labels or arrays.
    p = np.array([0., 1e-15, .01, .1, .4, .5, .8, .99, 1 - 1e-15, 1.])
    np.testing.assert_array_equal(calibrate(p, INITIAL), p)
    for theta in [[0., -2.], [.2, 3.], [1., -.1], [10., 2.]]:
        value = calibrate(p, theta)
        assert np.isfinite(value).all() and (np.diff(value) >= 0).all()
    x = logits(p); y = np.arange(len(p)) % 2; months = np.array([3] * 3 + [5] * 7)
    w = month_weights(months)
    np.testing.assert_allclose([w[:3].sum(), w[3:].sum()], [5., 5.])
    theta = np.array([.73, -.19]); value, gradient = objective(theta, x, y, w)
    step = 1e-6; numeric = np.empty(2)
    for j in range(2):
        shift = np.eye(2)[j] * step
        numeric[j] = (objective(theta + shift, x, y, w)[0] - objective(theta - shift, x, y, w)[0]) / (2 * step)
    np.testing.assert_allclose(gradient, numeric, atol=2e-8, rtol=1e-8)
    # Independent scalar objective and positive Hessian verify penalty scaling.
    scalar = sum(float(wi) * (float(np.logaddexp(0, theta[0] * xi + theta[1])) - yi * (theta[0] * xi + theta[1]))
                 for xi, yi, wi in zip(x, y, w)) + 64 * ((theta[0] - 1) ** 2 + theta[1] ** 2)
    np.testing.assert_allclose(value * len(y), scalar, rtol=1e-14)
    z = expit(theta[0] * x + theta[1]); design = np.column_stack([x, np.ones(len(x))])
    hessian = (design.T @ ((w * z * (1 - z))[:, None] * design) + 128 * np.eye(2)) / len(y)
    assert np.linalg.eigvalsh(hessian).min() > 0
    synthetic = []
    for prob, binary in [(p, y), (p, np.zeros(len(p))), (p, np.ones(len(p))),
                         (np.full(20, .5), np.arange(20) % 2),
                         (np.tile([.01, .99], 2000), np.tile([1, 0], 2000))]:
        months = np.full(len(prob), 3)
        fitted, info = fit_calibrator(prob, binary, months)
        reverse, _ = fit_calibrator(prob[::-1], binary[::-1], months[::-1])
        np.testing.assert_allclose(fitted, reverse, atol=2e-8, rtol=1e-8)
        assert np.isfinite(calibrate(prob, fitted)).all()
        synthetic.append({'theta': fitted.tolist(), 'projected_gradient_inf': info['projected_gradient_inf']})
    assert synthetic[-1]['theta'][0] == 0, 'Check real active inequality constraint on synthetic inverted labels'
    pp = np.array([0., .5, 5/9, 5/7, 1.]); q = np.tile([2., 6., 10.], (5, 1))
    np.testing.assert_allclose(median(pp, q), [0, 0, 2, 6, 10], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(final(pp, q), final(calibrate(pp, INITIAL), q))
    np.testing.assert_array_equal(final(np.array([0., .5, 1.]), np.tile([-2., 80., 100.], (3, 1))), [0, 0, 60])
    return {'passed': True, 'synthetic_only_no_project_data': True,
            'gradient_max_abs_error': float(abs(gradient - numeric).max()),
            'independent_scalar_objective_and_strictly_positive_Hessian': True,
            'monotonic_and_finite_including_endpoints': True, 'exact_identity': True,
            'equal_month_weight_total_N': True, 'single_class_constant_probability_and_a0_KKT': synthetic,
            'permutation_stability': True, 'original_zero_atom_q_interpolation_cap60_quarter': True}


def prepare():
    assert not (OUT/'plan.json').exists()
    review = read(OUT/'prefit_source_review.json'); assert review['passed']
    inventory = read(OUT/'source_inventory.json'); assert inventory['passed']
    for path, digest in inventory['artifact_sha256'].items():
        assert sha(ROOT/path) == digest, path
    files = [Path(__file__), OUT/'prefit_source_review.json', OUT/'source_inventory.json',
             OUT/'inventory_sources.py', ROOT/'experiments/recipes/frozen_v4.json',
             ROOT/'experiments/cache/train.pkl', ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    sources = dict(inventory['artifact_sha256'])
    sources.update({str(p.relative_to(ROOT)): sha(p) for p in files})
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
            'hypothesis': 'Monotone affine-logit occurrence calibration fit only on earlier prefix OOF heating binary outcomes.',
            'adaptive_history': 'Old fixed-bias probe and unrelated GAM outcomes known. Same months repeatedly checked; not untouched validation. Old rejected branches remain rejected.',
            'fit_months': FIT_MONTHS, 'features': ['logit(original_heating_probability)'],
            'bounds': {'a': [0, None], 'b': [None, None]}, 'initial': INITIAL.tolist(),
            'clip_probability_epsilon': EPSILON, 'identity_exact_shortcut': True,
            'objective': 'sum_i N/(M*N_month_i) * binary_NLL(a*logit(clip(p_i))+b,y_i) +64*((a-1)^2+b^2); solver divides entire objective and gradient by N',
            'ridge': RIDGE, 'solver': 'L-BFGS-B', 'solver_options': OPTIONS,
            'normalized_KKT_inf_tolerance': KKT_TOLERANCE,
            'label': 'finite heating_energy > 0; no class balancing or positive-only filtering',
            'decoder': 'Original raw q.1/q.3/q.5, nonnegative sort, zero-mass median, cap60 then nearest0.25. Only final heating target p changes; fan heating inputs immutable.',
            'development_gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
            'confirmation_required': {'winter_delta_le': 0., 'forward_months': [3, 5, 7, 8], 'forward_improved_ge': 3,
                                      'forward_mean_weighted_lt': 0., 'each_forward_delta_le': .01,
                                      'Q1_overall_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
            'confirmation_protocol': 'Separate review/freeze required. March no earlier OOF exactidentity; May usesMarch; July usesMarchMay; Aug usesMarchMayJuly. Winter/Q1 uses only NEW warm-only heating580 classifiers Apr->May,AprJun->July,AprJul->Aug, then same calibrator and winter q/p for Feb and Q1. Existing Jan-prefix OOF forbidden in winter.',
            'failure_policy': 'April worsening stopsSeptember. No regularization, slope bound, objective, threshold, or weight rescue after outcomes. Dev pass alone never authorizes production.',
            'no_native_expert_fit': True, 'production_eligible': False,
            'versions': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy']},
            'selfcheck': selfcheck(), 'source_sha256': sources}
    save(OUT/'plan.json', plan)
    print('FROZEN', sha(OUT/'plan.json'), sha(__file__), flush=True)


def run(fold, replay=False):
    import scipy.optimize
    plan = read(OUT/'plan.json')
    assert plan['versions'] == {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy']}
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT/path) == digest, path
    assert plan['fit_months'] == FIT_MONTHS and plan['ridge'] == RIDGE and plan['solver_options'] == OPTIONS
    if fold == 'september':
        assert read(OUT/'april/metrics.json')['heating_delta'] <= 0
        assert read(OUT/'april/replay.json')['passed'] and read(OUT/'independent_april_audit.json')['passed']
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Optimizer fitting forbidden in replay')
        scipy.optimize.minimize = forbidden
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    ids, probabilities, labels, months, scopes = [], [], [], [], []
    for earlier in FIT_MONTHS[fold]:
        assert MONTHS[earlier] < MONTHS[fold]
        sub, p, _, _ = load_month(raw, earlier)
        observed = np.isfinite(sub.heating_energy.to_numpy(float))
        ids.append(sub.loc[observed, 'id'].to_numpy())
        probabilities.append(p[observed]); labels.append(sub.loc[observed, 'heating_energy'].gt(0).to_numpy(np.int8))
        months.append(np.full(int(observed.sum()), MONTHS[earlier], dtype=np.int32))
        scopes.append({'query_month': earlier, 'original_classifier_fit_months': list(range(1, MONTHS[earlier])), 'rows': int(observed.sum())})
    fi, fp, fy, fm = [np.concatenate(a) for a in [ids, probabilities, labels, months]]
    weights = month_weights(fm)
    sub, original_p, q, baseline = load_month(raw, fold); vi = sub.id.to_numpy()
    assert len(np.unique(fi)) == len(fi) and not np.isin(fi, vi).any()
    contract = {'plan_sha256': sha(OUT/'plan.json'), 'fit_scopes': scopes,
                'fit_ids_sha256': ah(fi), 'fit_probability_sha256': ah(fp), 'fit_binary_labels_sha256': ah(fy),
                'fit_months_sha256': ah(fm), 'fit_weights_sha256': ah(weights), 'query_ids_sha256': ah(vi),
                'query_original_probability_sha256': ah(original_p), 'query_original_quantiles_sha256': ah(q),
                'baseline_sha256': ah(baseline), 'query_labels_used_in_fit': False}
    directory = OUT/fold; directory.mkdir(parents=True, exist_ok=True)
    model_path = directory/'calibrator.json'; start = time.monotonic()
    if not replay:
        assert not model_path.exists()
        theta, diagnostics = fit_calibrator(fp, fy, fm)
        direct = calibrate(original_p, theta)
        save(model_path, {'contract': contract, 'theta': theta.tolist(), 'solver': diagnostics,
                          'query_probability_sha256': ah(direct)})
    saved = read(model_path); assert saved['contract'] == contract
    theta = np.array(saved['theta'], dtype=np.float64)
    value, gradient = objective(theta, logits(fp), fy, weights)
    assert projected_gradient(theta, gradient) <= KKT_TOLERANCE
    assert value == saved['solver']['normalized_objective']
    calibrated_p = calibrate(original_p, theta)
    assert ah(calibrated_p) == saved['query_probability_sha256']
    if not replay:
        np.testing.assert_array_equal(calibrated_p, direct)
    candidate = final(calibrated_p, q)
    for name, values in [('fit_ids', fi), ('fit_probability', fp), ('fit_binary_labels', fy), ('fit_months', fm),
                         ('fit_weights', weights), ('ids', vi), ('original_probability', original_p),
                         ('original_quantiles', q), ('calibrated_probability', calibrated_p),
                         ('baseline', baseline), ('candidate', candidate)]:
        array(directory/f'{name}.npy', values, replay)
    # Held labels first enter a computation after model and predictions are saved.
    y = sub.heating_energy.to_numpy(float); finite = np.isfinite(y)
    a, b = [float(np.abs(y[finite] - pred[finite]).mean()) for pred in [baseline, candidate]]
    report = {'observed_rows': int(finite.sum()), 'baseline_heating_mae': a, 'candidate_heating_mae': b,
              'heating_delta': b-a, 'weighted_delta': .2*(b-a), 'theta': theta.tolist(),
              'changed_query_rows': int(np.count_nonzero(candidate != baseline)),
              'other_targets_and_fan_heating_inputs_untouched': True}
    save(directory/'metrics.json', report)
    if replay:
        save(directory/'replay.json', {'passed': True, 'all_optimizer_calls_forbidden': True,
                                      'all_saved_model_contracts_probabilities_decoded_arrays_metrics_exact': True})
    else:
        save(directory/'timing.json', {'fit_save_reload_decode_seconds': time.monotonic()-start})
    if b > a or fold == 'september':
        deltas = {name: read(OUT/name/'metrics.json')['heating_delta'] for name in FIT_MONTHS if (OUT/name/'metrics.json').exists()}
        mean = .2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
                                    'deltas': deltas, 'mean_weighted_delta': mean,
                                    'production_eligible': False, 'confirmation_not_run': True})
    print(fold, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    parser.add_argument('--fold', choices=list(FIT_MONTHS), default='april')
    args = parser.parse_args()
    if args.mode == 'selfcheck':
        print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare':
        prepare()
    else:
        run(args.fold, args.mode == 'replay')
