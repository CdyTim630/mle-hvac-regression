"""Fixed seasonal confirmation of the four learned HVAC upper-quantile heads.

No lower head, histogram, support weight, S10 distribution or other target fits.
Preparation requires both independently audited development folds to pass.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import sys
import time
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(k, '1')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_energy_upper_fan as dev

conf, parent, math, upper = dev.conf, dev.parent, dev.oldmath, dev.upper
OUT = dev.OUT / 'confirmation'
ORDER = ['winter', 'march', 'may', 'july', 'august', 'Q1']
FORWARD = ['march', 'may', 'july', 'august']
MONTHS = {'winter': 2, 'march': 3, 'may': 5, 'july': 7, 'august': 8}
sha, ahash, save, array, read = dev.sha, dev.ahash, dev.save, dev.array, dev.read
TRAIN_CALLS = 0


def confidence_dir(fold):
    return conf.OUT / fold if fold in ['winter', 'march'] else conf.OUT / 'confirmation' / fold


def energy_dir(fold):
    return parent.OUT / fold if fold in ['winter', 'march'] else conf.OUT / 'confirmation' / fold


def table_dir(fold):
    return parent.OUT / 'winter' if fold == 'Q1' else energy_dir(fold)


def masks(raw, fold):
    month = raw.timestamp.dt.month
    fit = month.between(4, 9) if fold in ['winter', 'Q1'] else month.lt(MONTHS[fold])
    query = month.le(3) if fold == 'Q1' else month.eq(MONTHS[fold])
    assert not (fit & query).any()
    return fit, query


def verify(plan):
    dev.verify(read(dev.OUT / 'plan.json'))
    assert dev.versions() == plan['versions']
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p


def control(fold, raw, replay_curve=False):
    fm, vm = masks(raw, fold)
    context = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = context.id.to_numpy()
    fit = raw.loc[fm, parent.COVARIATES + parent.TARGETS].copy()
    fit = fit.loc[np.isfinite(fit[parent.TARGETS].to_numpy()).all(axis=1)].reset_index(drop=True)
    counts, support, weight = conf.support_weights(fit, context)
    source, energy_source, table_source = confidence_dir(fold), energy_dir(fold), table_dir(fold)
    for directory in [source, energy_source, conf.parity_dir(fold)]: np.testing.assert_array_equal(ids, np.load(directory / 'ids.npy'))
    np.testing.assert_array_equal(support, np.load(source / 'query_support.npy'))
    np.testing.assert_array_equal(weight, np.load(source / 'query_weight.npy'))
    assert read(source / 'fit_support.json') == {str(k): int(v) for k, v in counts.items()}
    meta = read(table_source / 'tables_manifest.json')
    expected = {'observed_fit_ids_hash': ahash(fit.id.to_numpy()), 'observed_fit_C_H_F_hash': ahash(fit[parent.TARGETS].to_numpy()),
        'fit_context_hash': ahash(parent.contexts(fit[parent.COVARIATES])), 'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
    key, plan_path = ('plan_sha256', parent.OUT / 'plan.json') if fold in ['winter', 'march', 'Q1'] else ('confirmation_plan_sha256', conf.OUT / 'confirmation/plan.json')
    expected[key] = sha(plan_path)
    assert meta['contract'] == expected and sha(table_source / 'tables.npz') == meta['tables_sha256']
    with np.load(table_source / 'tables.npz') as z: tables = {k: z[k] for k in z.files}
    energy = {t: tuple(np.load(energy_source / f'{t}_{k}.npy') for k in ['p', 'q']) for t in dev.ROUNDS}
    for p, q in energy.values():
        assert p.shape == (len(ids),) and q.shape == (len(ids), 3) and np.isfinite(p).all() and np.isfinite(q).all()
        assert ((p >= 0) & (p <= 1)).all()
    for p, digest in read(conf.parity_dir(fold) / 'integrity.json')['files_sha256'].items(): assert sha(ROOT / p) == digest, p
    fan = {k: np.load(p) for k, p in parent.fan_sources()[fold].items()}
    for k in ['ids', 'base_ids']:
        if k in fan: np.testing.assert_array_equal(fan[k], ids)
    fan['p'] = np.load(conf.parity_dir(fold) / 'probability.npy')
    assert fan['p'].shape == (len(ids), 4) and np.isfinite(fan['p']).all() and (fan['p'] >= 0).all()
    np.testing.assert_allclose(fan['p'].sum(axis=1), 1., rtol=0, atol=1e-12)
    baseline, rawbaseline = [np.load(source / f'{k}.npy') for k in ['candidate', 'raw_candidate']]
    s10 = np.load(conf.parity_dir(fold) / 'candidate.npy')
    np.testing.assert_array_equal(np.rint(rawbaseline*4)/4, baseline)
    np.testing.assert_array_equal(baseline[support == 0], s10[support == 0])
    if replay_curve:
        rebuilt, pieces = conf.predict(context, energy, fan, tables, weight)
        np.testing.assert_array_equal(rebuilt, rawbaseline); assert pieces == read(source / 'segments.json')
    if fold == 'Q1':
        feb = context.timestamp.dt.month.eq(2).to_numpy()
        for target, pair in energy.items():
            for name, a in zip(['p', 'q'], pair): np.testing.assert_array_equal(a[feb], np.load(parent.OUT / 'winter' / f'{target}_{name}.npy'))
        for name, a in [('ids', ids), ('query_support', support), ('query_weight', weight), ('raw_candidate', rawbaseline), ('candidate', baseline)]:
            np.testing.assert_array_equal(a[feb], np.load(conf.OUT / 'winter' / f'{name}.npy'))
    return {'ids': ids, 'context': context, 'support': support, 'weight': weight, 'energy': energy, 'fan': fan,
        'tables': tables, 'baseline': baseline, 'raw_baseline': rawbaseline, 'S10': s10}


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/models/*/*.txt'))
    development = read(dev.OUT / 'plan.json'); dev.verify(development)
    assert read(dev.OUT / 'selection.json')['passed']
    assert read(conf.OUT / 'confirmation/acceptance.json')['production_eligible']
    files = [Path(__file__), dev.OUT / 'plan.json', dev.OUT / 'selection.json', dev.OUT / 'audit_saved.py', dev.OUT / 'audit_source_review.json',
        conf.OUT / 'confirmation/plan.json', conf.OUT / 'confirmation/acceptance.json', conf.OUT / 'confirmation/forward_selection.json']
    files += [ROOT / p for p in development['source_sha256']]
    for fold in dev.FOLDS:
        assert read(dev.OUT / fold / 'replay.json')['passed'] and read(dev.OUT / f'independent_{fold}_audit.json')['passed']
        files += [dev.OUT / f'independent_{fold}_audit.json']
        files += [p for p in (dev.OUT / fold).rglob('*') if p.is_file() and p.suffix != '.log']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl'); preflight = {}
    for fold in ORDER:
        source = confidence_dir(fold); audit = source.parent / f'independent_{fold}_audit.json'
        assert read(source / 'replay.json')['passed'] and read(audit)['passed']
        for folder in {source, energy_dir(fold), table_dir(fold)}:
            files += [p for p in folder.rglob('*') if p.is_file() and p.suffix != '.log']
        files += [audit, conf.parity_dir(fold) / 'integrity.json']
        files += [ROOT / p for p in read(conf.parity_dir(fold) / 'integrity.json')['files_sha256']]
        files += list(parent.fan_sources()[fold].values())
        c = control(fold, raw); fm, vm = masks(raw, fold)
        preflight[fold] = {'rows': len(c['ids']), 'original_IDs_p_lower3_histogram_support_contracts_exact': True,
            'positive_fit_rows': {t: int((fm & np.isfinite(raw[s['target']].to_numpy(float)) & raw[s['target']].gt(0)).sum()) for t, s in development['energy_specs'].items()}}
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'development_plan_sha256': sha(dev.OUT / 'plan.json'), 'energy_specs': development['energy_specs'],
        'new_heads': dev.UPPER_LEVELS, 'rounds_by_target': dev.ROUNDS, 'iteration_policy': development['iteration_policy'],
        'unchanged_candidate': 'Only positive C/H q.7/q.9; same C141/H139, cap999/538, seed/parameters, original p/lower3/table/support and S10CDF; sequential upper max; same seven-knot counter-rank mechanism and median/quarter rounding.',
        'scope': 'Winter fit Apr-Sep and evaluate February. Forward folds use only earlier months. Q1 uses the exact winter upper checkpoints and original winter lower p/q/table/support, without fitting or monthly updates.',
        'adaptive_history': 'Continuation of the one upper-tail candidate after development passed. Confidence and seasonal folds have been reused; this is adaptive offline evidence, not an untouched holdout.',
        'baseline': 'Accepted confidence same-fold fan candidate; S10 diagnostic only.', 'execution_order': ORDER,
        'winter_gate': {'fan_delta_vs_confidence_le': 0.},
        'forward_gate': {'folds': FORWARD, 'each_fan_delta_vs_confidence_le': .01, 'improved_ge': 3, 'mean_weighted_delta_lt': 0.},
        'Q1_gate': {'quarter_fan_delta_vs_confidence_lt': 0., 'each_month_delta_le': .01, 'February_exact': True},
        'gating': 'Winter failure stops before forward. Any forward delta>+.01 stops later folds. All4 forward gates required before Q1. Each previous fold requires replay+independent audit before later actual execution.',
        'no_rescue_fullfit_or_submission': True, 'CPU_threads': 3, 'sequential_heads': True,
        'Q1_batch_contract': 'Upper-head inference from saved winter models only; decoder separately by month with original4096 batch size, ensuring February identical to winter.',
        'baseline_preflight': preflight, 'versions': dev.versions(),
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = read(OUT / 'plan.json')['declared_utc']
    save(OUT / 'plan.json', plan); print('PREPARED_NO_FIT', sha(OUT / 'plan.json'), 'SOURCE', sha(__file__), flush=True)


def head(target, alpha, raw, fold, plan, replay):
    global TRAIN_CALLS
    import lightgbm as lgb
    if replay or fold == 'Q1':
        def forbidden(*a, **k): raise AssertionError('Upper confirmation replay/Q1 forbids model fitting')
        lgb.train = forbidden
    spec = plan['energy_specs'][target]; fm, vm = masks(raw, fold); label_name = spec['target']
    use = fm & np.isfinite(raw[label_name].to_numpy(float)) & raw[label_name].gt(0)
    label = raw.loc[use, label_name].to_numpy(float); ids = raw.loc[vm, 'id'].to_numpy()
    x = parent.features(spec); assert x.index.equals(raw.index) and list(x.columns) == spec['features']
    params = dict(spec['parameters'], num_threads=3, objective='quantile', alpha=alpha); cap = plan['rounds_by_target'][target]
    folder = OUT / ('winter' if fold == 'Q1' else fold) / 'models' / target
    path = folder / f'q{alpha}.txt'; predicted = folder / f'q{alpha}_prediction.npy'
    contract = {'confirmation_plan_sha256': sha(OUT / 'plan.json'), 'target_spec': spec, 'parameters': params, 'requested_cap': cap,
        'all_fit_ids_sha256': ahash(raw.loc[fm, 'id'].to_numpy()), 'all_fit_target_sha256': ahash(raw.loc[fm, label_name].to_numpy()),
        'positive_fit_ids_sha256': ahash(raw.loc[use, 'id'].to_numpy()), 'positive_fit_labels_sha256': ahash(label),
        'positive_rows': len(label), 'query_ids_sha256': ahash(ids), 'no_validation_dataset': True}
    if fold == 'Q1':
        meta = read(path.with_suffix('.json')); winter_contract = dict(contract, query_ids_sha256=ahash(raw.loc[raw.timestamp.dt.month.eq(2), 'id'].to_numpy()))
        assert meta['contract'] == winter_contract and sha(path) == meta['model_sha256'] and sha(predicted) == meta['prediction_sha256']
    elif replay:
        meta = read(path.with_suffix('.json')); assert meta['contract'] == contract and sha(path) == meta['model_sha256'] and sha(predicted) == meta['prediction_sha256']
    else:
        folder.mkdir(parents=True, exist_ok=True)
        assert not any(p.exists() for p in [path, path.with_suffix('.json'), predicted]), 'No overwrite or implicit resume'
        print('FIT', fold, target, alpha, len(label), cap, flush=True); start = time.monotonic()
        ds = lgb.Dataset(x.loc[use], label=label, categorical_feature=spec['categorical_features']); TRAIN_CALLS += 1
        model = lgb.train(params, ds, num_boost_round=cap); direct = model.predict(x.loc[vm], num_threads=3)
        model.save_model(str(path)); del model, ds
    model = lgb.Booster(model_file=str(path)); actual = model.current_iteration()
    assert model.feature_name() == spec['features'] and model.num_trees() == actual and 1 <= actual <= cap
    assert model.params['objective'] == 'quantile' and float(model.params['alpha']) == alpha
    values = model.predict(x.loc[vm], num_threads=3); assert values.shape == (len(ids),) and np.isfinite(values).all()
    termination = 'requested_cap_reached' if actual == cap else 'native_no_further_legal_split_inferred_without_evalset_or_early_stopping'
    if replay or fold == 'Q1':
        assert meta['actual_iterations'] == actual and meta['requested_cap'] == cap and meta['termination_reason'] == termination
        np.testing.assert_array_equal(values[raw.loc[vm, 'timestamp'].dt.month.eq(2).to_numpy()] if fold == 'Q1' else values, np.load(predicted))
    else:
        np.testing.assert_array_equal(values, direct); array(predicted, values)
        save(path.with_suffix('.json'), {'contract': contract, 'model_sha256': sha(path), 'prediction_sha256': sha(predicted), 'save_reload_exact': True,
            'requested_cap': cap, 'actual_iterations': actual, 'termination_reason': termination, 'held_evaluation_dataset_or_early_stopping': False, 'seconds': time.monotonic()-start})
    return values


def selection(fold, report):
    delta = report['overall']['fan_delta_vs_confidence']
    if fold == 'winter' and delta > 0 or fold in FORWARD and delta > .01:
        save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': f'{fold} necessary confidence gate failed; no later confirmation.'}); return
    if all((OUT / f / 'metrics.json').exists() for f in FORWARD):
        deltas = {f: read(OUT / f / 'metrics.json')['overall']['fan_delta_vs_confidence'] for f in FORWARD}
        mean = .2*float(np.mean(list(deltas.values()))); passed = max(deltas.values()) <= .01 and sum(d < 0 for d in deltas.values()) >= 3 and mean < 0
        save(OUT / 'forward_selection.json', {'passed': passed, 'fan_deltas_vs_confidence': deltas, 'mean_weighted_delta': mean})
        if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Complete4 forward gate failed; no Q1.'})
    if fold == 'Q1':
        passed = delta < 0 and max(v['fan_delta_vs_confidence'] for v in report['months'].values()) <= .01
        save(OUT / 'acceptance.json', {'production_eligible': passed, 'confirmation_plan_sha256': sha(OUT / 'plan.json'), 'same_winter_models_tables_support': True,
            'February_exact': True, 'Q1_overall': report['overall'], 'Q1_months': report['months'], 'status': 'Model gates only; independent replay/audit also required.'})


def decode(fold, c, energy):
    if fold != 'Q1': return dev.predict(c, energy)
    result = np.empty(len(c['ids'])); pieces = []
    for month in [1, 2, 3]:
        take = c['context'].timestamp.dt.month.eq(month).to_numpy()
        part = {k: c[k][take] for k in ['ids', 'support', 'weight', 'baseline', 'raw_baseline', 'S10']}
        part.update({'context': c['context'].loc[take].reset_index(drop=True), 'tables': c['tables'],
            'fan': {k: v[take] for k, v in c['fan'].items()}})
        values, detail = dev.predict(part, {t: tuple(a[take] for a in pair) for t, pair in energy.items()})
        result[take] = values; pieces.append({'month': month, 'segments': detail})
    return result, pieces


def run(fold, replay=False):
    assert fold in ORDER and 'torch' not in sys.modules
    plan = read(OUT / 'plan.json'); verify(plan)
    for previous in ORDER[:ORDER.index(fold)]:
        report = read(OUT / previous / 'metrics.json'); assert report['overall']['fan_delta_vs_confidence'] <= (0. if previous == 'winter' else .01)
        assert read(OUT / previous / 'replay.json')['passed'] and read(OUT / f'independent_{previous}_audit.json')['passed']
    if fold == 'Q1': assert read(OUT / 'forward_selection.json')['passed']
    def forbidden(*a, **k): raise AssertionError('Existing histograms and lower energy heads are never fitted')
    math.fit_tables = forbidden; parent.new_control = forbidden
    d = OUT / fold
    if replay:
        for name in ['ids', 'raw_candidate', 'candidate', 'baseline', 'S10', 'query_support', 'query_weight']: assert (d / f'{name}.npy').exists()
        assert (d / 'metrics.json').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl'); c = control(fold, raw, replay_curve=True); energy = {}
    for target in dev.ROUNDS:
        oldp, oldq = c['energy'][target]
        predicted_upper = np.column_stack([head(target, alpha, raw, fold, plan, replay) for alpha in dev.UPPER_LEVELS])
        newq = upper.extend_quantiles(oldq, predicted_upper); energy[target] = (oldp, newq)
        for name, a in [('p', oldp), ('lower_q', oldq), ('raw_upper', predicted_upper), ('decoded_five_q', newq)]: array(d / f'{target}_{name}.npy', a)
    prediction, pieces = decode(fold, c, energy); candidate = np.rint(prediction*4)/4
    assert np.isfinite(prediction).all() and ((prediction >= 0) & (prediction <= 30)).all()
    if fold == 'Q1':
        feb = c['context'].timestamp.dt.month.eq(2).to_numpy()
        for target, pair in energy.items():
            for name, a in zip(['p', 'decoded_five_q'], pair): np.testing.assert_array_equal(a[feb], np.load(OUT / 'winter' / f'{target}_{name}.npy'))
        for name, a in [('ids', c['ids']), ('query_support', c['support']), ('query_weight', c['weight']), ('baseline', c['baseline']), ('S10', c['S10']), ('raw_candidate', prediction), ('candidate', candidate)]:
            np.testing.assert_array_equal(a[feb], np.load(OUT / 'winter' / f'{name}.npy'))
    for name, a in [('ids', c['ids']), ('raw_candidate', prediction), ('candidate', candidate), ('baseline', c['baseline']), ('S10', c['S10']), ('query_support', c['support']), ('query_weight', c['weight'])]: array(d / f'{name}.npy', a)
    save(d / 'segments.json', pieces)
    fm, vm = masks(raw, fold); valid = raw.loc[vm].reset_index(drop=True); report = dev.score(valid, c, candidate)
    if fold == 'Q1':
        report['months'] = {}
        for month in [1, 2, 3]:
            take = valid.timestamp.dt.month.eq(month).to_numpy(); part = {k: c[k][take] for k in ['support', 'baseline', 'S10']}
            report['months'][str(month)] = dev.score(valid.loc[take].reset_index(drop=True), part, candidate[take])['overall']
    save(d / 'metrics.json', report); selection(fold, report); verify(plan)
    if replay:
        assert TRAIN_CALLS == 0
        save(d / 'replay.json', {'passed': True, 'native_model_training_calls': 0, 'histogram_and_lower_head_fitting_forbidden': True,
            'all_models_arrays_metrics_exact': True, 'same_winter_February_exact': fold == 'Q1'})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run'])
    p.add_argument('--fold', choices=ORDER, default='winter'); p.add_argument('--replay', action='store_true'); a = p.parse_args()
    prepare() if a.mode == 'prepare' else run(a.fold, a.replay)
