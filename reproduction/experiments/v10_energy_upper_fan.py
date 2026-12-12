"""Single learned-HVAC-upper-tail candidate against accepted confidence fan.

Only positive C/H q.7 and q.9 heads are new. No lower energy head, histogram,
support rule, fan distribution, mixture weight or other target is modified.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import sys
import time
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ.setdefault(k, '1')
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_conditional_confidence as conf
from experiments import v10_energy_upper_math as upper
from experiments import v10_energy_upper_selfcheck as checks

parent, oldmath = conf.parent, conf.math
OUT = ROOT / 'experiments/results/optimization_v10/energy_upper_fan'
FOLDS = {'april': 4, 'september': 9}
UPPER_LEVELS = [.7, .9]
ROUNDS = {'cooling': 999, 'heating': 538}
sha, ahash, save, array = conf.sha, conf.ahash, conf.save, conf.array
TRAIN_CALLS = 0


def read(p): return json.loads(Path(p).read_text())


def versions(): return {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}


def verify(plan):
    assert versions() == plan['versions']
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p


def control(fold, raw, replay_curve=False):
    vm = raw.timestamp.dt.month.eq(FOLDS[fold]); ids = raw.loc[vm, 'id'].to_numpy()
    context = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); fit = conf.fit_rows(raw, fold)
    counts, support, weight = conf.support_weights(fit, context)
    source = conf.OUT / fold; original = parent.OUT / fold
    for directory in [source, original, conf.parity_dir(fold)]: np.testing.assert_array_equal(ids, np.load(directory / 'ids.npy'))
    np.testing.assert_array_equal(support, np.load(source / 'query_support.npy'))
    np.testing.assert_array_equal(weight, np.load(source / 'query_weight.npy'))
    assert read(source / 'fit_support.json') == {str(k): int(v) for k, v in counts.items()}
    meta = read(original / 'tables_manifest.json')
    assert meta['contract'] == {'plan_sha256': sha(parent.OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(fit.id.to_numpy()),
        'observed_fit_C_H_F_hash': ahash(fit[parent.TARGETS].to_numpy()), 'fit_context_hash': ahash(parent.contexts(fit[parent.COVARIATES])),
        'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
    assert sha(original / 'tables.npz') == meta['tables_sha256']
    with np.load(original / 'tables.npz') as z: tables = {k: z[k] for k in z.files}
    energy = {t: tuple(np.load(original / f'{t}_{k}.npy') for k in ['p', 'q']) for t in ROUNDS}
    for p, q in energy.values():
        assert p.shape == (len(ids),) and q.shape == (len(ids), 3) and np.isfinite(p).all() and np.isfinite(q).all()
        assert ((p >= 0) & (p <= 1)).all()
    fan = {k: np.load(p) for k, p in parent.fan_sources()[fold].items()}
    for k in ['ids', 'base_ids']:
        if k in fan: np.testing.assert_array_equal(fan[k], ids)
    fan['p'] = np.load(conf.parity_dir(fold) / 'probability.npy')
    baseline, rawbaseline = [np.load(source / f'{k}.npy') for k in ['candidate', 'raw_candidate']]
    s10 = np.load(conf.parity_dir(fold) / 'candidate.npy')
    if replay_curve:
        rebuilt, pieces = conf.predict(context, energy, fan, tables, weight)
        np.testing.assert_array_equal(rebuilt, rawbaseline)
        assert pieces == read(source / 'segments.json')
    np.testing.assert_array_equal(np.rint(rawbaseline*4)/4, baseline)
    np.testing.assert_array_equal(baseline[support == 0], s10[support == 0])
    return {'ids': ids, 'context': context, 'support': support, 'weight': weight, 'energy': energy, 'fan': fan,
        'tables': tables, 'baseline': baseline, 'raw_baseline': rawbaseline, 'S10': s10}


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/models/*/*.txt'))
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    report = checks.run(); original = read(parent.OUT / 'plan.json'); specs = original['energy_specs']
    assert {t: s['rounds']['0.5'] for t, s in specs.items()} == ROUNDS
    assert read(conf.OUT / 'confirmation/acceptance.json')['production_eligible']
    assert read(conf.OUT / 'confirmation/forward_selection.json')['passed']
    assert read(ROOT / 'optimized/conditional_confidence_candidate/independent_audit.json')['audit_passed']
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    files = [Path(__file__), Path(upper.__file__), Path(checks.__file__), Path(conf.__file__), Path(parent.__file__), Path(oldmath.__file__),
        ROOT / 'experiments/v9_distribution_pool.py', checks.ORACLE, parent.OUT / 'plan.json',
        conf.OUT / 'plan.json', conf.OUT / 'initial_acceptance.json', conf.OUT / 'contract_supplement.json',
        conf.OUT / 'confirmation/plan.json', conf.OUT / 'confirmation/forward_selection.json', conf.OUT / 'confirmation/acceptance.json',
        ROOT / 'optimized/conditional_confidence_candidate/production_plan.json', ROOT / 'optimized/conditional_confidence_candidate/independent_audit.json',
        ROOT / 'experiments/results/optimization_v10/energy_tail_feasibility/description.json',
        ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [ROOT / 'experiments/cache' / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for path in [parent.OUT / 'plan.json', conf.OUT / 'plan.json']:
        for p, digest in read(path)['source_sha256'].items(): assert sha(ROOT / p) == digest, p
        files += [ROOT / p for p in read(path)['source_sha256']]
    preflight = {}
    for fold, month in FOLDS.items():
        assert read(conf.OUT / fold / 'replay.json')['passed'] and read(conf.OUT / f'independent_{fold}_audit.json')['passed']
        files += conf.paths(fold)
        files += [conf.OUT / fold / n for n in ['ids.npy', 'candidate.npy', 'raw_candidate.npy', 'query_support.npy', 'query_weight.npy', 'fit_support.json', 'segments.json', 'input_manifest.json', 'replay.json']]
        files += [conf.OUT / f'independent_{fold}_audit.json']
        c = control(fold, raw); fm = raw.timestamp.dt.month.lt(month)
        preflight[fold] = {'rows': len(c['ids']), 'IDs_support_joint_fit_contract_exact': True,
            'positive_fit_rows': {t: int((fm & np.isfinite(raw[s['target']].to_numpy(float)) & raw[s['target']].gt(0)).sum()) for t, s in specs.items()}}
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Learn two upper conditional HVAC quantiles instead of assuming the entire .5-to-1 tail is linear up to60, then integrate the unchanged conditional fan mechanism.',
        'adaptive_history': 'New hypothesis after confidence passed all repeated temporal folds and reached Public1.61065. Unconditional Apr-Sep positive-label summaries motivate a model test; they do not demonstrate conditional calibration or untouched holdout performance.',
        'energy_specs': specs, 'new_heads': UPPER_LEVELS, 'rounds_by_target': ROUNDS,
        'rounds_source': 'Fixed original q.5 count: cooling999, heating538, for both new quantile levels in every fold.',
        'fit': 'Each target separately: finite positive target values strictly before validation month; exactly existing C141/H139 feature lists and categories. No fan labels, held labels or other energy target as features or fitting labels.',
        'parameters': 'Original target spec parameters; only objective=quantile, alpha=.7/.9 and CPU num_threads=3. No early stopping or validation Dataset.',
        'iteration_policy': 'Fixed requested cap C999/H538. Accept 1<=actual_iterations<=cap with exact save/reload. A shorter model is recorded as native no-further-split termination inferred from no held/eval set or early-stopping callback; never extend or rescue it.',
        'prefit_runtime_revision': 'Before any fit or candidate score, archived original source/plan under prefit_archive and replaced strict actual==requested with a legal native fixed-cap contract. No parameter, feature, distribution or gate change.',
        'lower_preservation': 'Keep original p and raw lower3 arrays immutable. Decoded lower3=sort(clip(oldq,0,60)), upper70=max(lower50,clip(raw70)),upper90=max(upper70,clip(raw90)); never sort all5.',
        'decoder': 'Seven knots at0,.1,.3,.5,.7,.9,1; original countermonotonic C/H coupling and every5/15/25/30 bin root. Reuse frozen confidence weighted_median, histogram, support w=.5*n/(n+672), S10CDF and quarter rounding.',
        'baseline': 'Accepted same-fold confidence candidate; S10 scores are diagnostic only.',
        'gates': {'each_fan_delta_vs_confidence_le': 0., 'mean_equal_month_weighted_delta_le': -.001},
        'order': list(FOLDS), 'failure_policy': 'April worsens => stop September. Otherwise both development gates required. No weight/count/upper-level/projection rescue.',
        'confirmation': {'separate_source_and_control_freeze_required': True, 'order': ['winter', 'march', 'may', 'july', 'august', 'Q1'],
            'baseline': 'confidence', 'winter_fit': 'April-September', 'winter_delta_le': 0., 'forward_prior_only': True,
            'forward_each_le': .01, 'forward_improved_ge': 3, 'forward_mean_weighted_lt': 0.,
            'Q1': 'Same winter upper-head models plus same original winter p/lower heads/table/support; aggregate<0,eachmonth<=.01,February exact.'},
        'other_targets_unchanged': True, 'no_fullfit_or_submission': True, 'CPU_threads': 3, 'sequential_heads': True,
        'limitations': ['Upper learned knots still require monotone projection and an assumed q.9-to-cap60 tail.', 'C/H marginal dependence remains the fixed anti-rank approximation.',
            'Repeated folds and post-parent diagnostics are adaptive evidence. No guarantee of Public or Private improvement.'],
        'versions': versions(), 'baseline_preflight': preflight, 'synthetic_math_checks': report,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = read(OUT / 'plan.json')['declared_utc']
    save(OUT / 'plan.json', plan); save(OUT / 'selfcheck.json', report)
    print('PREPARED_NO_FIT', sha(OUT / 'plan.json'), 'SOURCE', sha(__file__), preflight, flush=True)


def head(target, alpha, raw, fold, plan, replay):
    global TRAIN_CALLS
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **k): raise AssertionError('Energy upper-tail replay forbids fitting')
        lgb.train = forbidden
    spec = plan['energy_specs'][target]; fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    label_name = spec['target']; observed = fm & np.isfinite(raw[label_name].to_numpy(float)); use = observed & raw[label_name].gt(0)
    label = raw.loc[use, label_name].to_numpy(float); ids = raw.loc[vm, 'id'].to_numpy()
    x = parent.features(spec); assert x.index.equals(raw.index) and list(x.columns) == spec['features']
    params = dict(spec['parameters'], num_threads=3, objective='quantile', alpha=alpha)
    rounds = plan['rounds_by_target'][target]
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'target_spec': spec, 'parameters': params, 'rounds': rounds,
        'all_prior_ids_sha256': ahash(raw.loc[fm, 'id'].to_numpy()), 'all_prior_target_sha256': ahash(raw.loc[fm, label_name].to_numpy()),
        'positive_fit_ids_sha256': ahash(raw.loc[use, 'id'].to_numpy()), 'positive_fit_labels_sha256': ahash(label),
        'positive_rows': len(label), 'query_ids_sha256': ahash(ids), 'no_validation_dataset': True}
    folder = OUT / fold / 'models' / target; folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'q{alpha}.txt'; meta_path = path.with_suffix('.json'); predicted = folder / f'q{alpha}_prediction.npy'
    if replay:
        meta = read(meta_path); assert meta['contract'] == contract and sha(path) == meta['model_sha256']
        assert sha(predicted) == meta['prediction_sha256']
    else:
        assert not any(p.exists() for p in [path, meta_path, predicted]), 'No overwrite or implicit resume'
        print('FIT', fold, target, alpha, len(label), rounds, flush=True); start = time.monotonic()
        ds = lgb.Dataset(x.loc[use], label=label, categorical_feature=spec['categorical_features'])
        TRAIN_CALLS += 1; model = lgb.train(params, ds, num_boost_round=rounds)
        direct = model.predict(x.loc[vm], num_threads=3); model.save_model(str(path)); del model, ds
    model = lgb.Booster(model_file=str(path))
    actual = model.current_iteration()
    assert model.feature_name() == spec['features'] and model.num_trees() == actual and 1 <= actual <= rounds
    assert model.params['objective'] == 'quantile' and float(model.params['alpha']) == alpha
    values = model.predict(x.loc[vm], num_threads=3); assert values.shape == (len(ids),) and np.isfinite(values).all()
    termination = 'requested_cap_reached' if actual == rounds else 'native_no_further_legal_split_inferred_without_evalset_or_early_stopping'
    if replay:
        np.testing.assert_array_equal(values, np.load(predicted))
        assert meta['actual_iterations'] == actual and meta['requested_cap'] == rounds and meta['termination_reason'] == termination
    else:
        np.testing.assert_array_equal(values, direct); array(predicted, values)
        save(meta_path, {'contract': contract, 'model_sha256': sha(path), 'prediction_sha256': sha(predicted), 'save_reload_exact': True,
            'requested_cap': rounds, 'actual_iterations': actual, 'termination_reason': termination,
            'held_evaluation_dataset_or_early_stopping': False, 'seconds': time.monotonic()-start})
    return values


def predict(c, energy):
    context = c['context']; assert list(context.columns) == parent.COVARIATES
    hi = oldmath.household_index(c['tables']['households'], context.household_id.to_numpy()); ctx = parent.contexts(context)
    tables = oldmath.compiled_tables(c['tables']); prediction = np.empty(len(context)); pieces = []
    for first in range(0, len(context), parent.BATCH):
        sl = slice(first, first+parent.BATCH)
        segment = upper.segments(
            energy['cooling'][0][sl], energy['cooling'][1][sl], energy['heating'][0][sl], energy['heating'][1][sl], hi[sl], ctx[sl])
        prediction[sl] = conf.weighted_median(tables, segment, *[c['fan'][k][sl] for k in ['bp', 'bq', 'p', 'q']], c['weight'][sl])
        pieces.append({'start': first, 'rows': len(prediction[sl]), 'segments': len(segment['row']), 'sha256': {k: ahash(v) for k, v in segment.items()}})
    np.testing.assert_array_equal(prediction[c['support'] == 0], c['raw_baseline'][c['support'] == 0])
    return prediction, pieces


def score(valid, c, candidate):
    y = valid.fan_energy.to_numpy(float); observed = np.isfinite(y); t = valid.Outdoor_Temperature.to_numpy(float); support = c['support']
    masks = {'overall': observed, 'cold_lt50': observed & (t < 50), 'extreme_le30': observed & (t <= 30),
        'unseen': observed & (support == 0), 'seen_lt672': observed & (support > 0) & (support < 672),
        'seen_ge672': observed & (support >= 672), 'truth0': y == 0, 'truth5': y == 5, 'truth30': y == 30}
    report = {}
    for name, take in masks.items():
        if not take.any(): continue
        baseline, s10, after = [float(abs(y[take]-p[take]).mean()) for p in [c['baseline'], c['S10'], candidate]]
        report[name] = {'rows': int(take.sum()), 'baseline_confidence_mae': baseline, 'baseline_S10_mae': s10, 'candidate_mae': after,
            'fan_delta_vs_confidence': after-baseline, 'weighted_delta_vs_confidence': .2*(after-baseline), 'fan_delta_vs_S10_diagnostic': after-s10}
    return report


def run(fold, replay=False):
    assert fold in FOLDS and 'torch' not in sys.modules
    plan = read(OUT / 'plan.json'); verify(plan)
    if fold == 'september': assert read(OUT / 'april/metrics.json')['overall']['fan_delta_vs_confidence'] <= 0
    def forbidden(*a, **k): raise AssertionError('Histogram fitting forbidden in energy-upper branch')
    oldmath.fit_tables = forbidden
    d = OUT / fold
    if replay:
        for name in ['ids', 'raw_candidate', 'candidate', 'baseline', 'query_support', 'query_weight']: assert (d / f'{name}.npy').exists()
        assert (d / 'metrics.json').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl'); c = control(fold, raw, replay_curve=True)
    energy = {}
    for target in ROUNDS:
        oldp, oldq = c['energy'][target]
        predicted_upper = np.column_stack([head(target, level, raw, fold, plan, replay) for level in UPPER_LEVELS])
        newq = upper.extend_quantiles(oldq, predicted_upper); energy[target] = (oldp, newq)
        for name, a in [('p', oldp), ('lower_q', oldq), ('raw_upper', predicted_upper), ('decoded_five_q', newq)]: array(d / f'{target}_{name}.npy', a)
    prediction, segments = predict(c, energy); candidate = np.rint(prediction*4)/4
    assert np.isfinite(prediction).all() and ((prediction >= 0) & (prediction <= 30)).all()
    for name, a in [('ids', c['ids']), ('raw_candidate', prediction), ('candidate', candidate), ('baseline', c['baseline']),
        ('S10', c['S10']), ('query_support', c['support']), ('query_weight', c['weight'])]: array(d / f'{name}.npy', a)
    save(d / 'segments.json', segments)
    valid = raw.loc[raw.timestamp.dt.month.eq(FOLDS[fold])].reset_index(drop=True); report = score(valid, c, candidate)
    save(d / 'metrics.json', report)
    if fold == 'april' and report['overall']['fan_delta_vs_confidence'] > 0:
        save(OUT / 'selection.json', {'passed': False, 'reason': 'April worsened against confidence; stop September.', 'production_eligible': False})
    if fold == 'september':
        delta = {f: read(OUT / f / 'metrics.json')['overall']['fan_delta_vs_confidence'] for f in FOLDS}
        mean = .2*float(np.mean(list(delta.values()))); passed = all(v <= 0 for v in delta.values()) and mean <= -.001
        save(OUT / 'selection.json', {'passed': passed, 'fan_deltas_vs_confidence': delta, 'mean_weighted_delta': mean, 'production_eligible': False,
            'next_action': 'Separate confirmation freeze only after replay and independent audit' if passed else 'REJECT; no rescue/fullfit/CSV'})
    verify(plan)
    if replay:
        assert TRAIN_CALLS == 0
        save(d / 'replay.json', {'passed': True, 'native_model_training_calls': 0, 'histogram_fit_forbidden': True, 'all_models_arrays_metrics_exact': True})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run'])
    p.add_argument('--fold', choices=FOLDS, default='april'); p.add_argument('--replay', action='store_true'); a = p.parse_args()
    if a.mode == 'selfcheck': print(checks.run())
    elif a.mode == 'prepare': prepare()
    else: run(a.fold, a.replay)
