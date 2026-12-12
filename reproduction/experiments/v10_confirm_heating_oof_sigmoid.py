"""Fixed OOF heating sigmoid: cheap forward gates, warm-only winter, same Q1.

The two-parameter estimator, prior64, month weighting and decoder are unchanged.
This runner never trains an energy expert or changes fan-input probabilities.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import re
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_heating_oof_sigmoid as m
from experiments import v10_heating_warm_oof as warm
import numpy as np
import pandas as pd

OUT = m.OUT / 'confirmation'
FORWARD = ['march', 'may', 'july', 'august']
ORDER = [*FORWARD, 'winter', 'Q1']
TRAIN = {'march': [], 'may': ['march'], 'july': ['march', 'may'], 'august': ['march', 'may', 'july'],
    'winter': ['may', 'july', 'august'], 'Q1': ['may', 'july', 'august']}
COLD = {'winter': m.BASE / 'fan_conditional/winter', 'Q1': m.BASE / 'conditional_confidence/confirmation/Q1'}
COLD_AUDIT = {'winter': m.BASE / 'fan_conditional/independent_winter_audit.json',
    'Q1': m.BASE / 'conditional_confidence/confirmation/independent_Q1_audit.json'}
sha, ah, read, save, array = m.sha, m.ah, m.read, m.save, m.array


def query_paths(fold):
    if fold in FORWARD: return m.paths(fold)
    d = COLD[fold]
    return {'ids': d / 'ids.npy', 'p': d / 'heating_p.npy', 'q': d / 'heating_q.npy'}


def query(raw, fold):
    month = raw.timestamp.dt.month
    mask = month.le(3) if fold == 'Q1' else month.eq(2 if fold == 'winter' else m.MONTHS[fold])
    cov = raw.loc[mask, ['id', 'timestamp', 'Outdoor_Temperature']].reset_index(drop=True)
    paths = query_paths(fold); ids = cov.id.to_numpy()
    np.testing.assert_array_equal(ids, np.load(paths['ids']))
    p, q = m.valid_probability(np.load(paths['p'])), np.load(paths['q'])
    assert p.shape == (len(ids),) and q.shape == (len(ids), 3) and np.isfinite(q).all()
    base = m.final(p, q)
    if 'baseline' in paths: np.testing.assert_array_equal(base, np.load(paths['baseline']))
    return mask, cov, p, q, base


def fit_data(raw, fold):
    ids, p, y, months, scopes = [], [], [], [], []
    for f in TRAIN[fold]:
        if fold in FORWARD:
            assert m.MONTHS[f] < m.MONTHS[fold]
            paths = m.paths(f); fit_months = list(range(1, m.MONTHS[f]))
        else:
            paths = {'ids': warm.OUT / f / 'ids.npy', 'p': warm.OUT / f / 'probability.npy'}
            fit_months = list(range(4, m.MONTHS[f]))
        rows = raw.loc[raw.timestamp.dt.month.eq(m.MONTHS[f]), ['id', 'heating_energy']]
        np.testing.assert_array_equal(rows.id.to_numpy(), np.load(paths['ids']))
        probability = m.valid_probability(np.load(paths['p'])); assert len(probability) == len(rows)
        observed = np.isfinite(rows.heating_energy.to_numpy(float))
        ids.append(rows.loc[observed, 'id'].to_numpy()); p.append(probability[observed])
        y.append(rows.loc[observed, 'heating_energy'].gt(0).to_numpy('int8'))
        months.append(np.full(int(observed.sum()), m.MONTHS[f], dtype='int32'))
        scopes.append({'OOF_month': f, 'expert_fit_months': fit_months, 'rows': int(observed.sum()),
            'source_probability_sha256': sha(paths['p'])})
    if not ids:
        return np.array([], dtype=raw.id.dtype), np.empty(0), np.empty(0, dtype='int8'), np.empty(0, dtype='int32'), np.empty(0), scopes
    fi, fp, fy, fm = [np.concatenate(a) for a in [ids, p, y, months]]
    assert len(np.unique(fi)) == len(fi)
    return fi, fp, fy, fm, m.month_weights(fm), scopes


def cold_proof(raw):
    catalogs = [read(COLD[f] / 'energy_models.json')['heating'] for f in ['winter', 'Q1']]
    assert catalogs[0] == catalogs[1]
    spec = read(warm.RECIPE)['components'][m.KEY]
    for head, rounds in spec['rounds'].items():
        item = catalogs[0][head]; path = ROOT / item['path']; assert sha(path) == item['sha256']
        text = path.read_text(); params = dict(re.findall(r'^\[([^:]+): (.*)\]$', text, re.M))
        assert int(params['num_iterations']) == rounds and len(re.findall(r'^Tree=\d+$', text, re.M)) == rounds
        assert re.search(r'^feature_names=(.*)$', text, re.M).group(1).split() == spec['features']
        expected = dict(spec['parameters'], objective='binary' if head == 'classifier' else 'quantile')
        if head != 'classifier': expected['alpha'] = float(head)
        for k, v in expected.items(): assert (params[k] == v if isinstance(v, str) else float(params[k]) == float(v)), (head, k)
    _, winter, wp, wq, wb = query(raw, 'winter'); _, whole, qp, qq, qb = query(raw, 'Q1')
    feb = whole.timestamp.dt.month.eq(2).to_numpy()
    for a, b in [(whole.loc[feb, 'id'].to_numpy(), winter.id.to_numpy()), (qp[feb], wp), (qq[feb], wq), (qb[feb], wb)]:
        np.testing.assert_array_equal(a, b)
    return {'same_four_winter_model_paths_and_hashes': catalogs[0], 'feature_order_and_fixed_rounds_exact': True,
        'February_ids_original_probability_quantiles_baseline_exact': True,
        'legacy_provenance_limit': 'Original winter H has no newly invented head-fit manifest; reuse pinned historical source, original configuration, and passed raw-Cohort/lineage audits.'}


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/metrics.json'))
    assert read(m.OUT / 'selection.json')['passed']
    assert read(m.OUT / 'independent_audit.json')['passed']
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    assert review['warm_source_sha256'] == sha(warm.__file__)
    files = [Path(__file__), Path(m.__file__), Path(warm.__file__), OUT / 'prefit_source_review.json',
        m.OUT / 'plan.json', m.OUT / 'selection.json', m.OUT / 'independent_audit.json',
        warm.RECIPE, warm.WINTER.parent.parent.parent / 'configuration.json',
        ROOT / 'experiments/cache/train.pkl', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    parent = read(m.OUT / 'plan.json')
    for p, h in parent['source_sha256'].items(): assert sha(ROOT / p) == h
    files += [ROOT / p for p in parent['source_sha256']]
    for f in m.FIT_MONTHS:
        a, b = m.OUT / f / 'replay.json', m.OUT / f'independent_{f}_audit.json'
        assert read(a)['passed'] and read(b)['passed']; files += [a, b, m.OUT / f / 'metrics.json']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl'); proof = cold_proof(raw)
    for f in ['winter', 'Q1']:
        assert read(COLD_AUDIT[f])['passed']
        files += [*query_paths(f).values(), COLD[f] / 'energy_models.json', COLD_AUDIT[f]]
    files += [ROOT / v['path'] for v in proof['same_four_winter_model_paths_and_hashes'].values()]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'parent_plan_sha256': sha(m.OUT / 'plan.json'), 'order': ORDER, 'fit_OOF_months': TRAIN,
        'unchanged_estimator': {'ridge': m.RIDGE, 'initial': m.INITIAL.tolist(), 'epsilon': m.EPSILON,
            'options': m.OPTIONS, 'KKT_tolerance': m.KKT_TOLERANCE, 'a_lower_bound': 0.,
            'objective': 'Equalmonth N/(M*Nmonth) NLL +64*((a-1)^2+b^2), entire objective/gradient divided byN.'},
        'unchanged_decoder': 'Same original p and lowerq1/q3/q5; calibrate only heating p, nonnegative q sort, hurdlemedian,cap60,nearest.25. Fan inputs untouched.',
        'March': 'No earlier declared OOF; exact identity a1,b0, no optimizer call.',
        'forward_gates': {'improved_ge': 3, 'mean_weighted_delta_lt': 0., 'each_heating_delta_le': .01, 'target_weight': .2},
        'forward_failfast': 'March0 means May/July/August all must improve; stop when >.01 or improved+remaining<3. No warm580fit before forwardpassed.',
        'winter_gate': {'heating_delta_le': 0.},
        'Q1_gate': {'overall_heating_delta_lt': 0., 'each_month_heating_delta_le': .01, 'February_exact': True},
        'warm_components': {'source': str(Path(warm.__file__).relative_to(ROOT)), 'rounds': 580,
            'features': warm.recipe()['features'], 'prefixes': {f: list(range(4, mo)) for f, mo in warm.FOLDS.items()},
            'policy': 'After forwardpassed, separately freeze warm plan before3nativefits. No held labels in warm probability fitting. All3replays and independentrawaudits required; seal immutable warm_completion before calibratorfit.'},
        'winter_Q1': 'Fit one calibrator on new warm MayJulyAug OOF finite heatingbinary. Use unchanged AprSep native query experts. Q1 loads same saved winter calibrator; optimizer forbidden, allFebruary arrays exact.',
        'cold_source_proof': proof,
        'adaptive_limits': 'Repeated months and parent development known; strict temporal fit does not make new untouched validation. No parameter/round/weight rescue.',
        'no_native_fit_in_this_runner': True, 'production_eligible': False,
        'versions': parent['versions'], 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('HEATING_CONFIRM_FROZEN', sha(OUT / 'plan.json'), flush=True)


def verify():
    plan = read(OUT / 'plan.json')
    assert plan['parent_plan_sha256'] == sha(m.OUT / 'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'scipy']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h, p
    assert plan['order'] == ORDER and plan['fit_OOF_months'] == TRAIN
    return plan


def seal_warm():
    verify(); assert read(OUT / 'forward_selection.json')['passed']
    assert not (OUT / 'winter/calibrator.json').exists()
    wp = warm.verify(); files = [warm.OUT / 'plan.json']
    for f in warm.FOLDS:
        d = warm.OUT / f; audit = warm.OUT / f'independent_{f}_audit.json'
        assert read(d / 'replay.json')['passed'] and read(audit)['passed']
        meta = read(d / 'manifest.json')
        assert meta['contract']['warm_plan_sha256'] == sha(warm.OUT / 'plan.json')
        assert meta['contract']['fit_months'] == wp['folds'][f]['fit_months']
        assert sha(d / 'model.txt') == meta['model_sha256']
        for name, key in [('fit_ids', 'fit_ids_sha256'), ('fit_binary_labels', 'fit_binary_labels_sha256'), ('ids', 'query_ids_sha256')]:
            assert ah(np.load(d / f'{name}.npy')) == meta['contract'][key]
        assert ah(np.load(d / 'probability.npy')) == meta['first_probability_sha256']
        files += [audit, *[d / n for n in ['model.txt', 'manifest.json', 'fit_ids.npy', 'fit_binary_labels.npy', 'ids.npy', 'probability.npy', 'replay.json']]]
    save(OUT / 'warm_completion.json', {'passed': True, 'confirmation_plan_sha256': sha(OUT / 'plan.json'),
        'warm_plan_sha256': sha(warm.OUT / 'plan.json'), 'artifact_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}})
    print('WARM_COMPLETION_SEALED', sha(OUT / 'warm_completion.json'), flush=True)


def score(y, t, original, candidate):
    valid = np.isfinite(y); masks = {'overall': valid, 'cold_lt50': valid & (t < 50), 'extreme_cold_le30': valid & (t <= 30)}
    result = {}
    for name, mask in masks.items():
        if not mask.any(): continue
        a, b = [float(abs(y[mask] - p[mask]).mean()) for p in [original, candidate]]
        result[name] = {'observed_rows': int(mask.sum()), 'baseline_heating_mae': a, 'candidate_heating_mae': b,
            'heating_delta': b - a, 'weighted_delta': .2 * (b - a)}
    return result


def selection(fold, report):
    delta = report['overall']['heating_delta']
    if fold in FORWARD:
        completed = FORWARD[:FORWARD.index(fold) + 1]
        values = {f: read(OUT / f / 'metrics.json')['overall']['heating_delta'] for f in completed}
        improved = sum(v < 0 for v in values.values()); possible = improved + len(FORWARD) - len(completed)
        failed = max(values.values()) > .01 or possible < 3
        if failed or len(completed) == 4:
            mean = .2 * float(np.mean(list(values.values())))
            passed = not failed and len(completed) == 4 and improved >= 3 and mean < 0
            save(OUT / 'forward_selection.json', {'passed': passed, 'deltas': values, 'completed': completed,
                'improved': improved, 'maximum_possible_improved': possible, 'mean_weighted_delta': mean,
                'warm_fits_not_run': True, 'production_eligible': False})
            if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Necessary forward gate failed; no warm experts,winter,Q1 or CSV.'})
    elif fold == 'winter' and delta > 0:
        save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Winter necessary nonworsening gate failed; noQ1 orCSV.'})
    elif fold == 'Q1':
        passed = delta < 0 and max(v['overall']['heating_delta'] for v in report['months'].values()) <= .01
        save(OUT / 'acceptance.json', {'confirmation_gates_passed': passed, 'production_eligible': False,
            'reason': 'Final replay/independent audit and explicit production review required; noCSV in this runner.',
            'Q1_overall': report['overall'], 'Q1_months': {k: v['overall'] for k, v in report['months'].items()}})


def run(fold, replay=False):
    import scipy.optimize
    verify()
    for earlier in ORDER[:ORDER.index(fold)]:
        assert read(OUT / earlier / 'replay.json')['passed'] and read(OUT / f'independent_{earlier}_audit.json')['passed']
    if not replay: assert not (OUT / 'acceptance.json').exists()
    if fold in ['winter', 'Q1']:
        assert read(OUT / 'forward_selection.json')['passed']
        complete = read(OUT / 'warm_completion.json'); assert complete['passed']
        assert complete['confirmation_plan_sha256'] == sha(OUT / 'plan.json')
        for p, h in complete['artifact_sha256'].items(): assert sha(ROOT / p) == h, p
    if fold == 'Q1': assert read(OUT / 'winter/metrics.json')['overall']['heating_delta'] <= 0
    if replay or fold in ['march', 'Q1']:
        def forbidden(*a, **k): raise AssertionError('Optimizer forbidden for replay, Marchidentity and Q1')
        scipy.optimize.minimize = forbidden
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fi, fp, fy, fm, fw, scopes = fit_data(raw, fold)
    mask, cov, original_p, q, baseline = query(raw, fold); vi = cov.id.to_numpy()
    assert not np.isin(fi, vi).any()
    contract_fold = 'winter' if fold == 'Q1' else fold
    _, contract_cov, cp, cq, cb = query(raw, contract_fold)
    contract = {'confirmation_plan_sha256': sha(OUT / 'plan.json'), 'fit_scopes': scopes,
        'fit_ids_sha256': ah(fi), 'fit_probability_sha256': ah(fp), 'fit_binary_labels_sha256': ah(fy),
        'fit_months_sha256': ah(fm), 'fit_weights_sha256': ah(fw),
        'query_ids_sha256': ah(contract_cov.id.to_numpy()), 'query_original_probability_sha256': ah(cp),
        'query_original_quantiles_sha256': ah(cq), 'baseline_sha256': ah(cb), 'query_labels_used_in_fit': False,
        'warm_completion_sha256': sha(OUT / 'warm_completion.json') if fold in ['winter', 'Q1'] else None}
    directory = OUT / fold; directory.mkdir(parents=True, exist_ok=True)
    model_path = OUT / contract_fold / 'calibrator.json'; started = time.monotonic()
    if not replay and fold != 'Q1':
        assert not model_path.exists()
        if len(fi): theta, solver = m.fit_calibrator(fp, fy, fm)
        else: theta, solver = m.INITIAL.copy(), {'identity_fallback': True, 'optimizer_calls': 0}
        first = m.calibrate(original_p, theta)
        save(model_path, {'contract': contract, 'theta': theta.tolist(), 'solver': solver,
            'query_probability_sha256': ah(first)})
    saved = read(model_path); assert saved['contract'] == contract
    theta = np.array(saved['theta'], dtype=float)
    if len(fi):
        value, gradient = m.objective(theta, m.logits(fp), fy, fw)
        assert value == saved['solver']['normalized_objective']
        assert m.projected_gradient(theta, gradient) <= m.KKT_TOLERANCE
    else: np.testing.assert_array_equal(theta, m.INITIAL)
    calibrated = m.calibrate(original_p, theta); candidate = m.final(calibrated, q)
    if fold != 'Q1':
        assert ah(calibrated) == saved['query_probability_sha256']
        if not replay: np.testing.assert_array_equal(calibrated, first)
    values = {'fit_ids': fi, 'fit_probability': fp, 'fit_binary_labels': fy, 'fit_months': fm, 'fit_weights': fw,
        'ids': vi, 'original_probability': original_p, 'original_quantiles': q,
        'calibrated_probability': calibrated, 'baseline': baseline, 'candidate': candidate}
    if fold == 'Q1':
        model_sha = sha(model_path)
        assert read(OUT / 'winter/replay.json')['model_sha256'] == model_sha
        assert read(OUT / 'independent_winter_audit.json')['model_sha256'] == model_sha
        feb = cov.timestamp.dt.month.eq(2).to_numpy()
        for name, value in values.items():
            expected = np.load(OUT / 'winter' / f'{name}.npy')
            np.testing.assert_array_equal(value if name.startswith('fit_') else value[feb], expected)
        save(directory / 'same_winter_model.json', {'model_sha256': model_sha, 'February_all_query_arrays_exact': True,
            'same_fit_data_and_parameters': True, 'optimizer_forbidden': True})
    for name, value in values.items(): array(directory / f'{name}.npy', value, replay)
    # Only now are the query heating labels read for evaluation.
    y = raw.loc[mask, 'heating_energy'].to_numpy(float); temperature = cov.Outdoor_Temperature.to_numpy(float)
    report = score(y, temperature, baseline, candidate)
    report['theta'] = theta.tolist(); report['changed_query_rows'] = int((candidate != baseline).sum())
    if fold == 'Q1':
        report['months'] = {str(month): score(y[use], temperature[use], baseline[use], candidate[use])
            for month in [1, 2, 3] for use in [cov.timestamp.dt.month.eq(month).to_numpy()]}
    save(directory / 'metrics.json', report); selection(fold, report)
    if replay: save(directory / 'replay.json', {'passed': True, 'optimizer_forbidden': True,
        'all_arrays_contract_metrics_exact': True, 'model_sha256': sha(model_path), 'February_exact': fold == 'Q1'})
    else: save(directory / 'timing.json', {'seconds': time.monotonic() - started})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run', 'replay', 'seal-warm'])
    p.add_argument('--fold', choices=ORDER, default='march'); a = p.parse_args()
    if a.mode == 'prepare': prepare()
    elif a.mode == 'seal-warm': seal_warm()
    else: run(a.fold, a.mode == 'replay')
