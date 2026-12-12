"""A single household heating-only fan-zero propensity hypothesis.

Fit-only empirical weak global prior, not equipment identification. Keep other
modes, nonzero histogram proportions and accepted confidence integration.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_conditional_confidence as confidence
parent, math = confidence.parent, confidence.math
sha, ahash, save, array = parent.sha, parent.ahash, parent.save, parent.array
OUT = ROOT / 'experiments/results/optimization_v10/heating_fan_zero'
FOLDS = ['april', 'september']
PRIOR_STRENGTH = 2.


def fit_zero(fit, original):
    assert np.isfinite(fit[parent.TARGETS].to_numpy(float)).all()
    vocab = original['households']; size = len(vocab) + 1
    hi = math.household_index(vocab, fit.household_id.to_numpy()); assert (hi > 0).all()
    c, h, f = [fit[t].to_numpy(float) for t in parent.TARGETS]
    use = (c == 0) & (h > 0)
    n = np.bincount(hi[use], minlength=size)
    z = np.bincount(hi[use & (f == 0)], minlength=size)
    model = {k: v.copy() for k, v in original.items()}
    if not use.any():
        return model, {'n': n, 'zero_count': z, 'global_rate': np.array([0.]), 'posterior': np.zeros(size)}
    global_rate = float(np.mean(f[use] == 0))
    posterior = (z + PRIOR_STRENGTH * global_rate) / (n + PRIOR_STRENGTH)
    table = model['pmf'].reshape(size, 25, 244)
    old = original['pmf'].reshape(size, 25, 244)
    # Rare all-zero old distributions have no nonzero proportions to rescale.
    # Fixed fallback is same-fit nonzero heating-only categories, or R=0 when
    # absent. It has zero weight when the new zero propensity is exactly one.
    _, _, category = math.label_categories(c, h, f)
    fallback = np.bincount(category[use & (f > 0)], minlength=244)[1:].astype(float)
    if fallback.sum(): fallback /= fallback.sum()
    else: fallback[122] = 1.  # Original residual category123 is R=0.
    for i in np.flatnonzero(n):
        for b in range(5, 10):
            other = old[i, b, 1:].copy(); total = other.sum()
            other = other / total if total > 0 else fallback
            table[i, b, 0] = posterior[i]
            table[i, b, 1:] = (1 - posterior[i]) * other
    np.testing.assert_array_equal(table[n == 0], old[n == 0])
    np.testing.assert_array_equal(table[:, :5], old[:, :5])
    np.testing.assert_array_equal(table[:, 10:], old[:, 10:])
    assert np.isfinite(model['pmf']).all() and (model['pmf'] >= 0).all()
    np.testing.assert_allclose(model['pmf'].sum(axis=1), 1., atol=3e-15, rtol=0)
    return model, {'n': n, 'zero_count': z, 'global_rate': np.array([global_rate]), 'posterior': posterior}


def selfcheck():
    n = 40
    frame = pd.DataFrame({'id': np.arange(n), 'household_id': np.repeat([7, 9], n // 2),
        'Schedule': ['Home'] * n, 'timestamp': pd.date_range('2017-04-01', periods=n, freq='30min', tz='UTC'),
        'cooling_energy': np.zeros(n), 'heating_energy': np.full(n, 5.),
        'fan_energy': np.r_[np.zeros(n // 2), np.full(n // 2, 5.75)]})
    old = math.fit_tables(frame.household_id, parent.contexts(frame[parent.COVARIATES]), *[frame[t] for t in parent.TARGETS])
    new, profile = fit_zero(frame, old)
    assert profile['global_rate'][0] == .5
    np.testing.assert_allclose(profile['posterior'][1:], [21 / 22, 1 / 22], atol=0, rtol=0)
    np.testing.assert_array_equal(new['pmf'].reshape(3, 25, 244)[1:, 5:10, 0], np.repeat(profile['posterior'][1:, None], 5, axis=1))
    for value in [0., 5.75]:
        x = frame.copy(); x.fan_energy = value
        old = math.fit_tables(x.household_id, parent.contexts(x[parent.COVARIATES]), *[x[t] for t in parent.TARGETS])
        new, profile = fit_zero(x, old)
        assert (new['pmf'].reshape(3, 25, 244)[1:, 5:10, 0] == (value == 0)).all()
    x = frame.copy(); x.heating_energy = 0.
    old = math.fit_tables(x.household_id, parent.contexts(x[parent.COVARIATES]), *[x[t] for t in parent.TARGETS])
    new, profile = fit_zero(x, old); np.testing.assert_array_equal(new['pmf'], old['pmf'])
    return {'passed': True, 'synthetic_only': True, 'unknown_no_heat_and_other_modes_exact': True,
        'weak_global_prior_formula_exact': True, 'all_zero_and_nonzero_heat_edges_finite_normalized': True}


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/tables.npz'))
    files = [Path(__file__), Path(confidence.__file__), Path(parent.__file__), Path(math.__file__),
        ROOT / 'experiments/v9_distribution_pool.py', ROOT / 'experiments/cache/train.pkl',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv', ROOT / 'experiments/v10_heating_fan_zero_feasibility.py',
        ROOT / 'experiments/results/optimization_v10/heating_fan_zero_feasibility/description.json']
    for fold in FOLDS:
        files += confidence.paths(fold); d = confidence.OUT / fold; audit = confidence.OUT / f'independent_{fold}_audit.json'
        assert json.loads(audit.read_text())['passed'] and json.loads((d / 'replay.json').read_text())['passed']
        files += [audit, d / 'replay.json', d / 'input_manifest.json', d / 'segments.json']
        files += [d / f'{k}.npy' for k in ['ids', 'query_support', 'query_weight', 'candidate', 'raw_candidate', 'baseline']]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Heating-only fan zero propensity is often nearly household-specific in Apr-Sep fitting observations; allow a weak shared prior rather than strong bin-level smoothing of this atom.',
        'formula': 'For seen HH with n>0 finite heating-only observations and z fan-zero observations, pi=(z+2*global_fit_heating_only_zero_rate)/(n+2). Set atomic F0 mass of all5 HH heating-only bins to pi; rescale remaining243 probabilities proportionally. Other modes/idle/unknown/n0 stay exactly original.',
        'prior_strength': PRIOR_STRENGTH, 'fallback': 'If old nonzero mass is0, same-fit pooled nonzero heating-only244categories excludingF0; if none, residualR0. No fit heating-only leaves wholemodel exact.',
        'unchanged': 'Original C/H p/q, countermonotonic coupling, runtime bins, S10CDF, confidence w=.5*nJoint/(nJoint+672), rounding and other3targets.',
        'interpretation': 'This changes the explicit F0 atom, not necessarily total predicted P(F=0), because clipped residual distributions can also contribute zero. No claim that equipment type is known. The same observations also inform oldPMFs.',
        'fit_scope': 'Only strict Jan-before-query-month jointly finite C/H/F. Same global-rate scope. Query has only exogenous context. No per-household exceptions, minimum-count threshold, hyperparameter scan or changes after scores.',
        'primary_control': 'Accepted confidence S11; Public1.61065 already known. Adaptive hypothesis motivated by fit-only summaries, not a fresh untouched holdout.',
        'folds': FOLDS, 'gates': {'each_fan_delta_vs_confidence_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'Aprilworsening stopsSeptember; failure stopsallconfirmation. No alternative strength or atom scope rescue.',
        'confirmation_if_pass': {'separate_source_required': True, 'winter_delta_vs_confidence_le': 0., 'forward_months': [3, 5, 7, 8],
            'forward_improved_ge': 3, 'forward_mean_lt': 0., 'each_forward_delta_le': .01, 'samewinter_Q1_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
        'production_eligible': False, 'no_native_model_training_or_test_prediction': True,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__}, 'selfcheck': selfcheck(),
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text()); assert plan['versions'] == {'numpy': np.__version__, 'pandas': pd.__version__}
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    if fold == 'september': assert json.loads((OUT / 'april/metrics.json').read_text())['overall']['fan_delta_vs_confidence'] <= 0
    d = OUT / fold; source = parent.OUT / fold; control = confidence.OUT / fold
    if replay: assert (d / 'metrics.json').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl'); fit = confidence.fit_rows(raw, fold)
    vm = raw.timestamp.dt.month.eq(parent.FOLDS[fold]); cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    np.testing.assert_array_equal(fit.id.to_numpy(), np.load(source / 'observed_fit_ids.npy'))
    np.testing.assert_array_equal(fit[parent.TARGETS].to_numpy(), np.load(source / 'observed_fit_C_H_F.npy'))
    _, support, weight = confidence.support_weights(fit, cov)
    for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight)]:
        np.testing.assert_array_equal(values, np.load(control / f'{name}.npy')); array(d / f'{name}.npy', values)
    with np.load(source / 'tables.npz') as z: original = {k: z[k] for k in z.files}
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fit_ids_sha256': ahash(fit.id.to_numpy()),
        'fit_labels_sha256': ahash(fit[parent.TARGETS].to_numpy()), 'fit_households_sha256': ahash(fit.household_id.to_numpy()),
        'original_tables_sha256': sha(source / 'tables.npz')}
    if replay:
        def forbidden(*a, **k): raise AssertionError('Replay cannot fit')
        globals()['fit_zero'] = forbidden; math.fit_tables = forbidden
        meta = json.loads((d / 'tables_manifest.json').read_text()); assert meta['contract'] == contract
        for name, digest in meta['artifacts'].items(): assert sha(d / name) == digest
        with np.load(d / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    else:
        assert not (d / 'tables.npz').exists()
        model, profile = fit_zero(fit, original); np.savez(d / 'tables.npz', **model); np.savez(d / 'zero_profile.npz', **profile)
        save(d / 'tables_manifest.json', {'contract': contract, 'artifacts': {name: sha(d / name) for name in ['tables.npz', 'zero_profile.npz']}})
    energy = {t: tuple(np.load(source / f'{t}_{k}.npy') for k in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(p) for k, p in parent.fan_sources()[fold].items()}; fan['p'] = np.load(confidence.parity_dir(fold) / 'probability.npy')
    for name in ['ids', 'base_ids']:
        if name in fan: np.testing.assert_array_equal(ids, fan[name])
    oldraw, oldpieces = confidence.predict(cov, energy, fan, original, weight)
    np.testing.assert_array_equal(oldraw, np.load(control / 'raw_candidate.npy')); assert oldpieces == json.loads((control / 'segments.json').read_text())
    previous = np.rint(oldraw * 4) / 4; np.testing.assert_array_equal(previous, np.load(control / 'candidate.npy'))
    prediction, pieces = confidence.predict(cov, energy, fan, model, weight); candidate = np.rint(prediction * 4) / 4
    assert pieces == oldpieces; np.testing.assert_array_equal(prediction[support == 0], oldraw[support == 0])
    for name, values in [('raw_candidate', prediction), ('candidate', candidate), ('confidence', previous)]: array(d / f'{name}.npy', values)
    save(d / 'segments.json', pieces)
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); temperature = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float); observed = np.isfinite(y)
    baseline = np.load(control / 'baseline.npy'); report = {}
    for name, use in {'overall': observed, 'cold_lt50': observed & (temperature < 50), 'extreme_le30': observed & (temperature <= 30), 'unseen': observed & (support == 0)}.items():
        if not use.any(): continue
        a, b, c = [float(np.abs(y[use] - v[use]).mean()) for v in [baseline, previous, candidate]]
        report[name] = {'rows': int(use.sum()), 'S10_mae': a, 'confidence_mae': b, 'candidate_mae': c, 'fan_delta_vs_confidence': c - b, 'fan_delta_vs_S10': c - a}
    save(d / 'metrics.json', report)
    complete = [f for f in FOLDS if (OUT / f / 'metrics.json').exists()]
    delta = {f: json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_confidence'] for f in complete}
    if max(delta.values()) > 0 or len(complete) == 2:
        mean = .2 * float(np.mean(list(delta.values())))
        save(OUT / 'selection.json', {'passed': len(complete) == 2 and max(delta.values()) <= 0 and mean <= -.001,
            'completed_folds': complete, 'fan_deltas_vs_confidence': delta, 'mean_weighted_delta': mean, 'production_eligible': False})
    if replay: save(d / 'replay.json', {'passed': True, 'histogram_fit_forbidden': True, 'all_arrays_metrics_exact': True})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run', 'selfcheck'])
    p.add_argument('--fold', choices=FOLDS, default='april'); p.add_argument('--replay', action='store_true'); a = p.parse_args()
    if a.mode == 'prepare': prepare()
    elif a.mode == 'selfcheck': print(json.dumps(selfcheck()), flush=True)
    else: run(a.fold, a.replay)
