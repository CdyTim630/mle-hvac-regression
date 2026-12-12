"""Frozen winter-first confirmation of the single categorical-clock classifier feature."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_fan_clock_category as m
import numpy as np
import pandas as pd

OUT = m.OUT / 'confirmation'
S10 = ROOT / 'experiments/results/optimization_v10/fan_half_hour/confirmation'
FOLDS = {'winter': 2, 'march': 3, 'may': 5, 'july': 7, 'august': 8}


def control(fold, ids, plan):
    values = {name: np.load(ROOT / filename) for name, filename in plan['paths'][fold].items()}
    np.testing.assert_array_equal(values['ids'], ids)
    if 'base_ids' in values:
        np.testing.assert_array_equal(values['base_ids'], ids)
    assert values['probability'].shape == (len(ids), 4) and values['quantiles'].shape == (len(ids), 5)
    assert values['base_probability'].shape == (len(ids),) and values['base_quantiles'].shape == (len(ids), 3)
    baseline = np.load(m.pool.OUT / 'confirmation' / fold / 'candidate.npy')
    np.testing.assert_array_equal(baseline, m.pool.processed(m.pool.pooled_median(
        values['base_probability'], values['base_quantiles'], values['probability'], values['quantiles'])))
    values['baseline'] = baseline
    return values


def prepare():
    assert m.read(m.OUT / 'development/selection.json')['passed']
    assert m.read(m.OUT / 'predict_only_audit.json')['passed']
    assert m.read(m.OUT / 'independent_development_audit.json')['audit_passed']
    spec = m.read(m.OUT / 'plan.json'); m.verify(spec)
    old = m.read(m.pool.OUT / 'confirmation/plan.json')
    files = [Path(__file__), Path(m.__file__), m.OUT / 'plan.json', m.OUT / 'development/selection.json',
        m.OUT / 'predict_only_audit.json', m.OUT / 'independent_development_audit.json',
        m.pool.OUT / 'confirmation/plan.json', m.pool.OUT / 'confirmation/acceptance.json',
        S10 / 'plan.json', S10 / 'acceptance.json', S10 / 'predict_only_audit.json', S10 / 'independent_audit.json']
    for paths in old['paths'].values():
        files += [ROOT / filename for filename in paths.values()]
    for fold in [*FOLDS, 'Q1']:
        files.append(m.pool.OUT / 'confirmation' / fold / 'candidate.npy')
        files += [S10 / fold / 'ids.npy', S10 / fold / 'candidate.npy']
    plan = {'hypothesis': spec['hypothesis'], 'development_plan_sha256': m.sha(m.OUT / 'plan.json'),
        'unchanged_spec': 'Same142featuresincludingclockcategory/fourcategoricalfeatures/classifierparameters/classorder/CDFpool;fixed432roundsforallconfirmation.',
        'folds': FOLDS, 'classifier_rounds': 432, 'winter_fit_months': [4, 5, 6, 7, 8, 9],
        'forward_fit': 'Strictly prior months only', 'paths': old['paths'],
        'baseline': 'Same-fold accepted S09 CDF-pool saved arrays; all q/base unchanged.',
        'diagnostic_only': 'Also report versus same-fold S10 half-hour saved arrays; never use this comparison as a gate.',
        'winter_gate_first': 'Stop immediately after winter if fan delta>0; do not score forward folds or Q1.',
        'gates': {'winter_delta_le': 0., 'forward_mean_lt': 0., 'minimum_forward_improving': 3, 'each_forward_delta_le': .01},
        'Q1': {'requires': 'All five confirmation gates pass', 'same_winter_classifier': True,
            'quarter_delta_lt': 0., 'each_month_delta_le': .01, 'February_probability_and_candidate_exact': True},
        'failure_policy': 'No parameter/weight/feature/round rescue. Complete all four forward folds only if winter passes.',
        'no_test_or_submission': True,
        'limitations': ['Repeated robustness folds, not fresh validation.', 'Winter/Q1 retrospective with only66Q1households.',
            'Same original S09 upper-tail interpolation and historical winter-base limitations.'],
        'source_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in sorted(set(files))}}
    raw = pd.read_pickle(m.CACHE / 'train.pkl'); preflight = {}
    for fold, month in [*FOLDS.items(), ('Q1', None)]:
        use = raw.timestamp.dt.month.le(3) if month is None else raw.timestamp.dt.month.eq(month)
        ids = raw.loc[use, 'id'].to_numpy(); values = control(fold, ids, plan)
        preflight[fold] = {'rows': len(ids), 'ids_sha256': m.ahash(ids), 'S09_control_replay_exact': True}
    plan['baseline_preflight'] = preflight
    path = OUT / 'plan.json'
    plan['declared_utc'] = m.read(path)['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    m.save(path, plan)
    print(json.dumps({'prepared': True, 'plan_sha256': m.sha(path), 'source_sha256': m.sha(__file__),
        'baseline_preflight': preflight}, indent=2), flush=True)


def combine(values, probability):
    return m.pool.processed(m.pool.pooled_median(values['base_probability'], values['base_quantiles'],
        probability, values['quantiles']))


def s10_diagnostic(fold, valid, candidate):
    np.testing.assert_array_equal(np.load(S10 / fold / 'ids.npy'), valid.id.to_numpy())
    old = np.load(S10 / fold / 'candidate.npy')
    assert old.shape == candidate.shape and np.isfinite(old).all()
    report = {'diagnostic_only_not_a_gate': True, 'scores': m.score(valid, old, candidate),
        'baseline_candidate_sha256': m.sha(S10 / fold / 'candidate.npy'),
        'baseline_ids_sha256': m.sha(S10 / fold / 'ids.npy')}
    m.save(OUT / fold / 'S10_diagnostic.json', report)
    print('S10_DIAGNOSTIC', fold, json.dumps(report['scores']['overall']), flush=True)


def save_fold(folder, ids, probability, baseline, candidate, report):
    for name, value in [('ids', ids), ('probability', probability), ('baseline', baseline), ('candidate', candidate)]:
        m.array(folder / f'{name}.npy', value)
    m.save(folder / 'metrics.json', report)
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p.name != 'integrity.json')
    m.save(folder / 'integrity.json', {'files_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in files}})


def finish(result, replay, trained_folds):
    m.save(OUT / 'acceptance.json', result)
    if replay:
        assert m.TRAIN_CALLS == 0
        m.save(OUT / 'predict_only_audit.json', {'passed': True, 'training_calls': m.TRAIN_CALLS,
            'folds': trained_folds, 'all_saved_models_arrays_metrics_acceptance_exact': True,
            'plan_sha256': m.sha(OUT / 'plan.json'), 'acceptance_sha256': m.sha(OUT / 'acceptance.json')})
    print(json.dumps(result, indent=2), flush=True)


def run(replay=False):
    spec = m.read(m.OUT / 'plan.json'); plan = m.read(OUT / 'plan.json'); m.verify(spec)
    assert plan['development_plan_sha256'] == m.sha(m.OUT / 'plan.json')
    for filename, digest in plan['source_sha256'].items():
        assert m.sha(ROOT / filename) == digest, filename
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Clock-category confirmation replay forbids fitting')
        m.lgb.train = forbidden
    raw, x = m.load_features(); assert list(x.columns) == spec['features']
    reports = {}; completed = []
    for fold, month in plan['folds'].items():
        fm = raw.timestamp.dt.month.isin(plan['winter_fit_months']) if fold == 'winter' else raw.timestamp.dt.month.lt(month)
        vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm, ['id', 'fan_energy']].reset_index(drop=True)
        valid = raw.loc[vm].reset_index(drop=True); ids = valid.id.to_numpy()
        values = control(fold, ids, plan)
        print('CONFIRM_CLOCK_CATEGORY', fold, 'fit', len(fit), 'evaluation', len(valid), 'replay', replay, flush=True)
        probability = m.fit_classifier(fit, ids, x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True),
            spec, plan['classifier_rounds'], OUT / fold / 'models', replay)
        candidate = combine(values, probability)
        reports[fold] = m.score(valid, values['baseline'], candidate); completed.append(fold)
        s10_diagnostic(fold, valid, candidate)
        save_fold(OUT / fold, ids, probability, values['baseline'], candidate, reports[fold])
        print(fold, json.dumps(reports[fold]['overall']), flush=True)
        if fold == 'winter' and reports[fold]['overall']['fan_delta'] > 0:
            result = {'passed': False, 'production_eligible': False, 'reason': 'Winter-first nonworse gate failed',
                'winter_delta': reports[fold]['overall']['fan_delta'], 'forward_folds_scored': [],
                'Q1_scored': False, 'plan_sha256': m.sha(OUT / 'plan.json')}
            finish(result, replay, completed)
            return
    deltas = [reports[f]['overall']['fan_delta'] for f in ['march', 'may', 'july', 'august']]
    gates = {'winter_nonworse': reports['winter']['overall']['fan_delta'] <= 0,
        'forward_mean_negative': float(np.mean(deltas)) < 0, 'at_least3of4': sum(v < 0 for v in deltas) >= 3,
        'each_forward_le01': all(v <= .01 for v in deltas)}
    result = {'passed': all(gates.values()), 'gates': gates, 'mean_forward_weighted_delta': .2*float(np.mean(deltas)),
        'plan_sha256': m.sha(OUT / 'plan.json'), 'Q1_scored': False, 'Q1_passed': None}
    if result['passed']:
        use = raw.timestamp.dt.month.le(3); valid = raw.loc[use].reset_index(drop=True)
        xv = x.loc[use].reset_index(drop=True); ids = valid.id.to_numpy()
        model_path = OUT / 'winter/models/classifier.txt'; meta = m.read(OUT / 'winter/models/classifier.json')
        assert m.sha(model_path) == meta['model_sha256']
        model = m.lgb.Booster(model_file=str(model_path))
        assert model.feature_name() == spec['features'] and model.num_trees() == 4*plan['classifier_rounds']
        probability = model.predict(xv, num_threads=3)
        assert probability.shape == (len(ids), 4) and np.isfinite(probability).all()
        np.testing.assert_allclose(probability.sum(1), 1, rtol=0, atol=1e-12)
        feb = valid.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(probability[feb], np.load(OUT / 'winter/probability.npy'))
        values = control('Q1', ids, plan); candidate = combine(values, probability)
        np.testing.assert_array_equal(candidate[feb], np.load(OUT / 'winter/candidate.npy'))
        q1 = {'quarter': m.score(valid, values['baseline'], candidate), 'months': {},
            'households': int(valid.household_id.nunique()), 'same_winter_model': True,
            'February_probability_and_candidate_exact': True, 'retrospective_not_independent': True}
        for month in [1, 2, 3]:
            take = valid.timestamp.dt.month.eq(month).to_numpy()
            q1['months'][str(month)] = m.score(valid.loc[take].reset_index(drop=True), values['baseline'][take], candidate[take])
        q1['passed'] = q1['quarter']['overall']['fan_delta'] < 0 and all(v['overall']['fan_delta'] <= .01 for v in q1['months'].values())
        s10_diagnostic('Q1', valid, candidate)
        save_fold(OUT / 'Q1', ids, probability, values['baseline'], candidate, q1)
        result['Q1_scored'] = True; result['Q1_passed'] = q1['passed']
        print('Q1', json.dumps(q1['quarter']['overall']), flush=True)
    result['production_eligible'] = result['passed'] and result['Q1_passed'] is True
    m.verify(spec)
    for filename, digest in plan['source_sha256'].items():
        assert m.sha(ROOT / filename) == digest, filename
    finish(result, replay, completed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'replay'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.mode == 'replay')
