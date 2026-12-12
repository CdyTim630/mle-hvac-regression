"""Separately frozen remaining seasonal confirmation for confidence fan CDF.

Only missing May/July frozen-v4 energy controls and same-scope histograms fit.
Initial parents/plans remain immutable. Q1 reuses the original winter models.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import sys
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(name, '1')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_conditional_confidence as m

parent, math = m.parent, m.math
OUT = m.OUT / 'confirmation'
ORDER = ['may', 'july', 'august', 'Q1']
FORWARD = ['march', 'may', 'july', 'august']
sha, ahash, save, array = m.sha, m.ahash, m.save, m.array


def fan_paths(fold):
    return sorted(set([*parent.fan_sources()[fold].values(),
        *[m.parity_dir(fold) / f'{n}.npy' for n in ['ids', 'probability', 'candidate']],
        m.parity_dir(fold) / 'integrity.json']))


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/energy_models/*/*.txt'))
    initial = json.loads((m.OUT / 'initial_acceptance.json').read_text())
    assert initial['initial_gates_passed'] and not initial['production_eligible']
    assert json.loads((m.OUT / 'contract_supplement.json').read_text())['passed']
    original = json.loads((parent.OUT / 'plan.json').read_text())
    files = [Path(__file__), Path(m.__file__), Path(parent.__file__), Path(math.__file__),
        m.OUT / 'plan.json', m.OUT / 'selection.json', m.OUT / 'initial_acceptance.json', m.OUT / 'contract_supplement.json',
        m.OUT / 'audit_saved.py', m.OUT / 'audit_contracts.py', parent.OUT / 'audit_saved.py',
        parent.OUT / 'plan.json', parent.OUT / 'independent_winter_audit.json', parent.POOL / 'confirmation/plan.json', ROOT / 'experiments/v9_distribution_pool.py',
        ROOT / 'experiments/results/hurdle/thermal_noannual_cold_transfer/configuration.json',
        ROOT / 'experiments/recipes/frozen_v4.json', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [ROOT / 'experiments/cache' / f for f in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in m.FOLDS:
        audit = json.loads((m.OUT / f'independent_{fold}_audit.json').read_text()); assert audit['passed']
        assert json.loads((m.OUT / fold / 'replay.json').read_text())['passed']
        files += [m.OUT / f'independent_{fold}_audit.json', m.OUT / fold / 'replay.json', m.OUT / fold / 'metrics.json']
        files += [m.OUT / fold / f'{n}.npy' for n in ['ids', 'candidate', 'raw_candidate', 'query_support', 'query_weight', 'baseline']]
    winter = json.loads((parent.OUT / 'winter/energy_models.json').read_text())
    files += [parent.OUT / 'winter' / n for n in ['energy_models.json', 'tables.npz', 'tables_manifest.json', 'ids.npy']]
    files += [parent.OUT / 'winter' / f'{t}_{k}.npy' for t in ['cooling', 'heating'] for k in ['p', 'q']]
    for target in winter.values():
        for item in target.values():
            p = ROOT / item['path']; assert sha(p) == item['sha256']; files.append(p)
            if p.with_suffix('.json').exists(): files.append(p.with_suffix('.json'))
    for fold in ORDER: files += fan_paths(fold)
    for target in original['energy_sources']['august'].values():
        assert target['available']
        for item in target['files'].values():
            p = ROOT / item['path']; assert sha(p) == item['sha256']; files.append(p)
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'initial_plan_sha256': sha(m.OUT / 'plan.json'),
        'unchanged_candidate': 'w=.5*n/(n+672), n=same outer-fit jointly finite C/H/F count; w*original mechanism+(1-w)*S10CDF; same64/atom median/nearest.25; unknown exact S10.',
        'adaptive_history': 'Continuation after declared initial gates passed. March support hypothesis was adaptive after old-parent March rejection; none of these reused months is an untouched holdout.',
        'energy_specs': original['energy_specs'], 'august_energy_sources': original['energy_sources']['august'],
        'winter_energy_models': winter, 'fan_sources': {f: {k: str(p.relative_to(ROOT)) for k, p in parent.fan_sources()[f].items()} for f in ORDER},
        'new_energy_fit': 'May: Jan-Apr; July: Jan-Jun. Original frozen-v4 C141/H139 feature order, categorical list, seed/parameters/rounds. Classifier uses finite target fit rows; q.1/.3/.5 use positive finite target rows. No validation Dataset, early stopping, target-feature or extra rounds.',
        'new_histograms': 'May/July/August same original hierarchy and smoothing, jointly finite C/H/F strictly earlier-month labels. Support uses the same joint labels; no held C/H/F in prediction.',
        'winter_Q1': 'Use unchanged original Apr-Sep-fit winter C/H checkpoints and histogram; count support from Apr-Sep only, no Q1 fitting or monthly updates. Frozen feature cache is causal exogenous. February energy arrays, weights, raw/final predictions must be exact initial winter.',
        'execution_order': ORDER, 'CPU_threads': 3, 'no_Torch_import': True,
        'forward_gate': {'folds': FORWARD, 'improved_ge': 3, 'mean_weighted_delta_lt': 0., 'each_fan_delta_vs_S10_le': .01},
        'winter_gate_already_passed': {'fan_delta_vs_S10_le': 0.},
        'Q1_gate': {'quarter_fan_delta_vs_S10_lt': 0., 'each_month_delta_le': .01, 'February_exact': True},
        'failure_policy': 'Any next forward delta>+.01 stops later folds. All4forward gates required before Q1. No threshold/weight/bin/control-budget rescue. No fullfit, CSV or submission in this runner.',
        'runtime_versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def build_energy(raw, fm, vm, fold, plan, replay):
    values, evidence = {}, {}
    for target, spec in plan['energy_specs'].items():
        if fold == 'august':
            source = plan['august_energy_sources'][target]
            for item in source['files'].values(): assert sha(ROOT / item['path']) == item['sha256']
            meta = json.loads((ROOT / source['files']['manifest']['path']).read_text()); assert meta['spec'] == spec
            ids, p, q = [np.load(ROOT / source['files'][k]['path']) for k in ['ids', 'p', 'q']]
            np.testing.assert_array_equal(ids, raw.loc[vm, 'id'].to_numpy())
            values[target] = (p, q); evidence[target] = {'reused_arrays': source}; continue
        import lightgbm as lgb
        if replay:
            def forbidden(*a, **k): raise AssertionError('LightGBM fitting forbidden on replay')
            lgb.train = forbidden
        x = parent.features(spec); assert x.index.equals(raw.index) and list(x.columns) == spec['features']
        predictions = []; models = {}
        label_name = spec['target']; observed = fm & np.isfinite(raw[label_name].to_numpy(float)); positive = observed & raw[label_name].gt(0)
        for head, count in spec['rounds'].items():
            if fold == 'Q1':
                item = plan['winter_energy_models'][target][head]; path = ROOT / item['path']
                assert sha(path) == item['sha256']
                booster = lgb.Booster(model_file=str(path)); models[head] = item
            else:
                use = observed if head == 'classifier' else positive
                label = raw.loc[use, label_name].gt(0).to_numpy(int) if head == 'classifier' else raw.loc[use, label_name].to_numpy(float)
                params = dict(spec['parameters'], num_threads=3, objective='binary' if head == 'classifier' else 'quantile')
                if head != 'classifier': params['alpha'] = float(head)
                path = OUT / fold / 'energy_models' / target / ('classifier.txt' if head == 'classifier' else f'q{head}.txt')
                metadata = path.with_suffix('.json'); path.parent.mkdir(parents=True, exist_ok=True)
                contract = {'confirmation_plan_sha256': sha(OUT / 'plan.json'), 'spec': spec, 'parameters': params, 'requested_rounds': count,
                    'fit_ids_hash': ahash(raw.loc[use, 'id'].to_numpy()), 'fit_label_hash': ahash(label),
                    'validation_ids_hash': ahash(raw.loc[vm, 'id'].to_numpy())}
                if metadata.exists():
                    old = json.loads(metadata.read_text()); assert old['contract'] == contract and sha(path) == old['model_sha256']
                    booster = lgb.Booster(model_file=str(path))
                else:
                    assert not replay and not path.exists()
                    print('FIT', fold, target, head, count, int(use.sum()), flush=True)
                    ds = lgb.Dataset(x.loc[use], label=label, categorical_feature=spec['categorical_features'])
                    booster = lgb.train(params, ds, num_boost_round=count)
                    direct = booster.predict(x.loc[vm], num_threads=3); booster.save_model(str(path))
                    save(metadata, {'contract': contract, 'model_sha256': sha(path)})
                    booster = lgb.Booster(model_file=str(path))
                    np.testing.assert_array_equal(booster.predict(x.loc[vm], num_threads=3), direct)
                models[head] = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)}
            assert booster.num_trees() == count and booster.feature_name() == spec['features']
            predictions.append(booster.predict(x.loc[vm], num_threads=3)); del booster
        p, q = predictions[0], np.column_stack(predictions[1:]); values[target] = (p, q); evidence[target] = models
        if fold == 'Q1':
            feb = raw.loc[vm, 'timestamp'].dt.month.eq(2).to_numpy()
            for k, a in zip(['p', 'q'], values[target]): np.testing.assert_array_equal(a[feb], np.load(parent.OUT / 'winter' / f'{target}_{k}.npy'))
    for target, (p, q) in values.items():
        assert p.shape == (int(vm.sum()),) and q.shape == (int(vm.sum()), 3)
        assert np.isfinite(p).all() and np.isfinite(q).all() and ((p >= 0) & (p <= 1)).all()
        for k, a in zip(['p', 'q'], [p, q]): array(OUT / fold / f'{target}_{k}.npy', a)
    save(OUT / fold / 'energy_models.json', evidence)
    return values


def histogram(fit, fold, replay):
    if fold == 'Q1':
        folder = parent.OUT / 'winter'; meta = json.loads((folder / 'tables_manifest.json').read_text())
        expected = {'plan_sha256': sha(parent.OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(fit.id.to_numpy()),
            'observed_fit_C_H_F_hash': ahash(fit[parent.TARGETS].to_numpy()), 'fit_context_hash': ahash(parent.contexts(fit[parent.COVARIATES])),
            'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
    else:
        folder = OUT / fold
        expected = {'confirmation_plan_sha256': sha(OUT / 'plan.json'), 'observed_fit_ids_hash': ahash(fit.id.to_numpy()),
            'observed_fit_C_H_F_hash': ahash(fit[parent.TARGETS].to_numpy()), 'fit_context_hash': ahash(parent.contexts(fit[parent.COVARIATES])),
            'fit_households_hash': ahash(fit.household_id.to_numpy()), 'fit_rows': len(fit)}
        if not (folder / 'tables_manifest.json').exists():
            assert not replay and not (folder / 'tables.npz').exists(); folder.mkdir(parents=True, exist_ok=True)
            model = math.fit_tables(fit.household_id.to_numpy(), parent.contexts(fit[parent.COVARIATES]), *[fit[t].to_numpy() for t in parent.TARGETS])
            np.savez(folder / 'tables.npz', **model)
            save(folder / 'tables_manifest.json', {'contract': expected, 'tables_sha256': sha(folder / 'tables.npz')})
        meta = json.loads((folder / 'tables_manifest.json').read_text())
    assert meta['contract'] == expected and sha(folder / 'tables.npz') == meta['tables_sha256']
    with np.load(folder / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    save(OUT / fold / 'histogram_provenance.json', {'source': str(folder.relative_to(ROOT)), 'manifest': meta})
    return model


def selection(fold, report):
    if fold != 'Q1' and report['overall']['fan_delta_vs_S10'] > .01:
        save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': f'{fold} exceeds fixed +.01 gate; later forward/Q1 not run.'})
        return
    if all((OUT / f / 'metrics.json').exists() for f in ['may', 'july', 'august']):
        delta = {'march': json.loads((m.OUT / 'march/metrics.json').read_text())['overall']['fan_delta_vs_S10']}
        delta.update({f: json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] for f in ['may', 'july', 'august']})
        mean = .2 * float(np.mean(list(delta.values())))
        passed = sum(v < 0 for v in delta.values()) >= 3 and mean < 0 and max(delta.values()) <= .01
        save(OUT / 'forward_selection.json', {'passed': passed, 'fan_deltas_vs_S10': delta, 'mean_weighted_delta': mean})
        if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Complete four-forward gate failed; no Q1.'})
    if fold == 'Q1':
        eligible = report['overall']['fan_delta_vs_S10'] < 0 and max(v['fan_delta_vs_S10'] for v in report['months'].values()) <= .01
        save(OUT / 'acceptance.json', {'production_eligible': eligible, 'confirmation_plan_sha256': sha(OUT / 'plan.json'),
            'same_winter_checkpoints_histogram_support': True, 'February_exact': True, 'Q1_overall': report['overall'], 'Q1_months': report['months'],
            'status': 'Model gates only; independent replay/audit must also pass before any production.'})


def run(fold, replay=False):
    assert fold in ORDER and 'torch' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text())
    versions = {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    assert versions == plan['runtime_versions'], (versions, plan['runtime_versions'])
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    for p, digest in json.loads((m.OUT / 'plan.json').read_text())['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    for previous in ORDER[:ORDER.index(fold)]:
        assert json.loads((OUT / previous / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] <= .01
    if fold == 'Q1': assert json.loads((OUT / 'forward_selection.json').read_text())['passed']
    if replay:
        def forbidden(*a, **k): raise AssertionError('Histogram fitting forbidden on replay')
        math.fit_tables = forbidden
        for name in ['ids', 'query_support', 'query_weight', 'raw_candidate', 'candidate', 'baseline']:
            assert (OUT / fold / f'{name}.npy').exists()
        assert (OUT / fold / 'metrics.json').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fm = raw.timestamp.dt.month.between(4, 9) if fold == 'Q1' else raw.timestamp.dt.month.lt(parent.FOLDS[fold])
    vm = raw.timestamp.dt.month.le(3) if fold == 'Q1' else raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    fit = raw.loc[fm, parent.COVARIATES + parent.TARGETS].copy()
    fit = fit.loc[np.isfinite(fit[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    counts, support, weight = m.support_weights(fit, cov)
    for name, a in [('ids', ids), ('observed_fit_ids', fit.id.to_numpy()), ('observed_fit_C_H_F', fit[parent.TARGETS].to_numpy()), ('query_support', support), ('query_weight', weight)]:
        array(OUT / fold / f'{name}.npy', a)
    save(OUT / fold / 'fit_support.json', {str(k): int(v) for k, v in counts.items()})
    model = histogram(fit, fold, replay); energy = build_energy(raw, fm, vm, fold, plan, replay)
    for p, digest in json.loads((m.parity_dir(fold) / 'integrity.json').read_text())['files_sha256'].items(): assert sha(ROOT / p) == digest, p
    fan = {k: np.load(ROOT / p) for k, p in plan['fan_sources'][fold].items()}
    for key in ['ids', 'base_ids']:
        if key in fan: np.testing.assert_array_equal(ids, fan[key])
    np.testing.assert_array_equal(ids, np.load(m.parity_dir(fold) / 'ids.npy'))
    fan['p'] = np.load(m.parity_dir(fold) / 'probability.npy')
    assert fan['p'].shape == (len(ids), 4) and np.isfinite(fan['p']).all() and (fan['p'] >= 0).all()
    np.testing.assert_allclose(fan['p'].sum(axis=1), 1., rtol=0, atol=1e-12)
    baseline_raw = parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']])
    baseline = np.rint(baseline_raw * 4) / 4
    np.testing.assert_array_equal(baseline, np.load(m.parity_dir(fold) / 'candidate.npy'))
    prediction, pieces = m.predict(cov, energy, fan, model, weight); candidate = np.rint(prediction * 4) / 4
    np.testing.assert_array_equal(prediction[support == 0], baseline_raw[support == 0])
    if fold == 'Q1':
        feb = cov.timestamp.dt.month.eq(2).to_numpy()
        for name, a in [('ids', ids), ('query_support', support), ('query_weight', weight), ('raw_candidate', prediction), ('candidate', candidate), ('baseline', baseline)]:
            np.testing.assert_array_equal(a[feb], np.load(m.OUT / 'winter' / f'{name}.npy'))
    for name, a in [('raw_candidate', prediction), ('candidate', candidate), ('baseline', baseline)]: array(OUT / fold / f'{name}.npy', a)
    save(OUT / fold / 'segments.json', pieces)
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); t = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
    report = m.score(y, t, baseline, candidate, support)
    if fold == 'Q1':
        report['months'] = {str(k): m.score(y[u], t[u], baseline[u], candidate[u], support[u])['overall']
            for k in [1, 2, 3] for u in [cov.timestamp.dt.month.eq(k).to_numpy()]}
    save(OUT / fold / 'metrics.json', report); selection(fold, report)
    if replay: save(OUT / fold / 'replay.json', {'passed': True, 'model_and_histogram_training_forbidden': True,
        'all_arrays_metrics_exact': True, 'same_winter_February_exact': fold == 'Q1'})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run'])
    p.add_argument('--fold', choices=ORDER, default='may'); p.add_argument('--replay', action='store_true'); a = p.parse_args()
    prepare() if a.mode == 'prepare' else run(a.fold, a.replay)
