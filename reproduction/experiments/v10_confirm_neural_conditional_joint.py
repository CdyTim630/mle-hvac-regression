"""Separate fixed joint-CDF confirmation; pure NumPy and read-only components.

The companion pure-Torch process fits only four missing unchanged neural
models into this branch. All accepted-confidence energy/tables are reused.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_neural_conditional_joint as m
import numpy as np
import pandas as pd

OUT = m.OUT / 'confirmation'
ORDER = ['march', 'may', 'july', 'august', 'Q1']
confidence, parent, math = m.confidence, m.parent, m.math
sha, ahash, save, array = m.sha, m.ahash, m.save, m.array
NN_RUNNER = ROOT / 'experiments/v10_joint_neural_components.py'


def component_paths(fold):
    prior = confidence.OUT / fold if fold == 'march' else confidence.OUT / 'confirmation' / fold
    table = parent.OUT / ('winter' if fold == 'Q1' else 'march') if fold in ['march', 'Q1'] else prior
    energy = parent.OUT / 'march' if fold == 'march' else prior
    par = confidence.parity_dir(fold)
    return {'confidence_directory': str(prior.relative_to(ROOT)), 'table_directory': str(table.relative_to(ROOT)),
        'energy_directory': str(energy.relative_to(ROOT)), 'S10_directory': str(par.relative_to(ROOT)),
        'fan': {k: str(p.relative_to(ROOT)) for k, p in parent.fan_sources()[fold].items()}}


def prepare():
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    assert not list(OUT.glob('neural/*/model.pt')) and not list(OUT.glob('*/metrics.json'))
    assert json.loads((m.OUT / 'initial_acceptance.json').read_text())['initial_gates_passed']
    assert json.loads((m.OUT / 'independent_development_audit.json').read_text())['passed']
    assert json.loads((m.OUT / 'independent_winter_audit.json').read_text())['passed']
    assert json.loads((confidence.OUT / 'confirmation/acceptance.json').read_text())['production_eligible']
    files = [Path(__file__), NN_RUNNER, Path(m.__file__), Path(confidence.__file__), Path(parent.__file__), Path(math.__file__),
        m.NN_SOURCE, m.NN / 'plan.json', ROOT / 'experiments/v10_confirm_conditional_confidence.py',
        m.OUT / 'plan.json', m.OUT / 'development_selection.json', m.OUT / 'initial_acceptance.json',
        m.OUT / 'audit_saved.py', m.OUT / 'audit_source_contract.json', m.OUT / 'independent_development_audit.json', m.OUT / 'independent_winter_audit.json',
        confidence.OUT / 'plan.json', confidence.OUT / 'confirmation/plan.json', confidence.OUT / 'confirmation/acceptance.json',
        ROOT / 'experiments/v9_distribution_pool.py', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [ROOT / 'experiments/cache' / name for name in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in m.FOLDS:
        assert json.loads((m.OUT / fold / 'replay.json').read_text())['passed']
        files += [m.OUT / fold / name for name in ['replay.json', 'metrics.json', 'ids.npy', 'candidate.npy', 'raw_candidate.npy', 'query_support.npy', 'query_weight.npy']]
    components = {f: component_paths(f) for f in ORDER}
    for fold, paths in components.items():
        prior, table, energy, par = [ROOT / paths[k] for k in ['confidence_directory', 'table_directory', 'energy_directory', 'S10_directory']]
        audit = confidence.OUT / ('independent_march_audit.json' if fold == 'march' else f'confirmation/independent_{fold}_audit.json')
        assert json.loads(audit.read_text())['passed'] and json.loads((prior / 'replay.json').read_text())['passed']
        files += [audit, prior / 'replay.json', table / 'tables.npz', table / 'tables_manifest.json']
        files += [prior / name for name in ['ids.npy', 'candidate.npy', 'raw_candidate.npy', 'query_support.npy', 'query_weight.npy', 'fit_support.json', 'segments.json']]
        files += [energy / f'{target}_{kind}.npy' for target in ['cooling', 'heating'] for kind in ['p', 'q']]
        files += [par / name for name in ['ids.npy', 'probability.npy', 'candidate.npy', 'integrity.json']]
        files += [ROOT / p for p in paths['fan'].values()]
    folder = m.NN / 'confirmation/winter'; manifest = json.loads((folder / 'manifest.json').read_text())
    winter = dict(manifest['artifacts'], **{'manifest.json': sha(folder / 'manifest.json'), 'ids.npy': sha(folder / 'ids.npy')})
    for name, digest in winter.items(): assert sha(folder / name) == digest
    files += [folder / name for name in winter]
    spec = json.loads((m.NN / 'plan.json').read_text())
    assert len(spec['features']) == 141 and len(spec['numeric_features']) == 138 and spec['epochs'] == 28
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'development_plan_sha256': sha(m.OUT / 'plan.json'), 'NN_component_spec_sha256': sha(m.NN / 'plan.json'),
        'unchanged_candidate': '.25*HHpriorNN_CDF+.75*(w*mechanism_CDF+(1-w)*S10CDF),w=.5*n/(n+672)',
        'new_neural_models': 'March Jan-Feb;May Jan-Apr;July Jan-Jun;August Jan-Jul. Same141features/138numeric,28epochs/LR/seed/architecture/CE/HHdropout/fixed128offset/scalers/vocabs. New joint-owned neural/fold checkpoints; explicit confirmation_plan and component_spec contracts. No rejected-parent output or source is modified.',
        'NN_settings': {k: spec[k] for k in ['features', 'numeric_features', 'categories', 'epochs', 'learning_rates', 'seed', 'batch_size', 'prediction_batch_size', 'architecture', 'household_offset']},
        'component_paths': components, 'winter_neural_artifacts': winter,
        'no_new_energy_or_histogram_fits': True,
        'neural_runtime': 'Separate pureTorch CPU2/MPS process, same saved-device/batches for replay; prediction process pureNumPy,no native model imports.',
        'execution_order': ORDER, 'forward_gate': {'improved_ge': 3, 'mean_weighted_delta_lt': 0., 'each_fan_delta_vs_S10_le': .01},
        'Q1_gate': {'overall_fan_delta_vs_S10_lt': 0., 'each_month_delta_le': .01, 'February_exact': True},
        'Q1_model': 'Reuse existing Apr-Sep-fit HHbias winter checkpoint/scaler/vocab/fixedbuffer; same monthly8192batches. Use completed confidence Q1 energy arrays from same winter8models and same winter table/support. No Q1 fitting or monthly prior updates.',
        'failure_policy': 'Every forward necessary failure stops later NN fits. >=3improve and mean<0 required before Q1. Each completed fold needs neural no-fit replay, decoder replay and independent audit before next fit. No rescue.',
        'current_best_context': 'Confidence S11 Public1.61065 was known before this confirmation freeze. Joint winter vsS10=-.002359330484 but vsconfidence=+.026364405271 is already known. This is adaptive validation; winter is not a fresh holdout.',
        'required_diagnostics': 'All folds report fan delta versus confidence; Q1 additionally monthly and cold<50/extreme<=30 comparisons versus confidence. These diagnostics do not choose weights; passing oldS10 gates does not imply improvement over current S11 or authorize submission.',
        'parent_status': 'Standalone HHbias remains rejected; confidence acceptance remains separate. No fullfit/testCSV/submission in this runner.',
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('CONFIRMATION_FROZEN', sha(OUT / 'plan.json'), flush=True)


def selection(fold, report):
    delta = report['overall']['fan_delta_vs_S10']
    if fold != 'Q1' and delta > .01:
        save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': f'{fold} fails fixed +.01 necessary S10 gate; no later folds.'})
        return
    if all((OUT / f / 'metrics.json').exists() for f in ORDER[:-1]):
        values = {f: json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] for f in ORDER[:-1]}
        mean = .2 * float(np.mean(list(values.values())))
        passed = sum(v < 0 for v in values.values()) >= 3 and mean < 0 and max(values.values()) <= .01
        save(OUT / 'forward_selection.json', {'passed': passed, 'fan_deltas_vs_S10': values, 'mean_weighted_delta': mean})
        if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Four-forward S10 gates failed; no Q1.'})
    if fold == 'Q1':
        passed = delta < 0 and max(v['overall']['fan_delta_vs_S10'] for v in report['months'].values()) <= .01
        save(OUT / 'acceptance.json', {'fixed_S10_confirmation_gates_passed': passed, 'production_eligible': False,
            'reason': 'Independent replay/audit and current-best confidence comparison required; oldS10 gate alone never authorizes production.',
            'Q1_overall': report['overall'], 'Q1_months': {k: v['overall'] for k, v in report['months'].items()},
            'Q1_cold': {k: report[k] for k in ['cold_lt50', 'extreme_cold_le30'] if k in report}})


def run(fold, replay=False):
    assert fold in ORDER and 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']}
    for path, digest in plan['source_sha256'].items(): assert sha(ROOT / path) == digest, path
    for previous in ORDER[:ORDER.index(fold)]:
        assert json.loads((OUT / previous / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] <= .01
        assert json.loads((OUT / previous / 'replay.json').read_text())['passed']
        assert json.loads((OUT / f'independent_{previous}_audit.json').read_text())['passed']
    if fold == 'Q1': assert json.loads((OUT / 'forward_selection.json').read_text())['passed']
    def forbidden(*a, **k): raise AssertionError('No histogram fitting in joint confirmation')
    math.fit_tables = forbidden
    directory = OUT / fold; nn = OUT / 'neural' / fold
    assert json.loads((nn / 'replay.json').read_text())['passed']
    if replay: assert all((directory / f'{name}.npy').exists() for name in ['candidate', 'raw_candidate', 'ids', 'query_support', 'query_weight', 'baseline', 'confidence'])
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fm = raw.timestamp.dt.month.between(4, 9) if fold == 'Q1' else raw.timestamp.dt.month.lt(parent.FOLDS[fold])
    vm = raw.timestamp.dt.month.le(3) if fold == 'Q1' else raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    fit = raw.loc[fm, parent.COVARIATES + parent.TARGETS].copy()
    fit = fit.loc[np.isfinite(fit[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    counts, support, weight = confidence.support_weights(fit, cov)
    paths = plan['component_paths'][fold]
    prior, table, energy_dir, par = [ROOT / paths[k] for k in ['confidence_directory', 'table_directory', 'energy_directory', 'S10_directory']]
    for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight)]:
        np.testing.assert_array_equal(values, np.load(prior / f'{name}.npy')); array(directory / f'{name}.npy', values)
    save(directory / 'fit_support.json', {str(k): int(v) for k, v in counts.items()})
    with np.load(table / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    energy = {t: tuple(np.load(energy_dir / f'{t}_{k}.npy') for k in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(ROOT / p) for k, p in paths['fan'].items()}; fan['p'] = np.load(par / 'probability.npy')
    for key in ['ids', 'base_ids']:
        if key in fan: np.testing.assert_array_equal(ids, fan[key])
    np.testing.assert_array_equal(ids, np.load(par / 'ids.npy')); np.testing.assert_array_equal(ids, np.load(nn / 'ids.npy'))
    probability = np.load(nn / 'probability.npy')
    if fold == 'Q1':
        meta = json.loads((nn / 'provenance.json').read_text()); assert meta['confirmation_plan_sha256'] == sha(OUT / 'plan.json')
        assert sha(nn / 'probability.npy') == meta['probability_sha256'] and meta['artifacts'] == plan['winter_neural_artifacts']
    else:
        meta = json.loads((nn / 'manifest.json').read_text()); assert meta['contract']['confirmation_plan_sha256'] == sha(OUT / 'plan.json')
        assert meta['contract']['component_spec_sha256'] == plan['NN_component_spec_sha256']
        for name, digest in meta['artifacts'].items(): assert sha(nn / name) == digest
    baseline = np.rint(parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']]) * 4) / 4
    np.testing.assert_array_equal(baseline, np.load(par / 'candidate.npy'))
    old_raw, pieces = confidence.predict(cov, energy, fan, model, weight)
    np.testing.assert_array_equal(old_raw, np.load(prior / 'raw_candidate.npy'))
    assert pieces == json.loads((prior / 'segments.json').read_text())
    previous = np.rint(old_raw * 4) / 4; np.testing.assert_array_equal(previous, np.load(prior / 'candidate.npy'))
    prediction, new_pieces = m.predict(cov, energy, fan, model, probability, weight); assert new_pieces == pieces
    candidate = np.rint(prediction * 4) / 4
    if fold == 'Q1':
        feb = cov.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(probability[feb], np.load(m.NN / 'confirmation/winter/probability.npy'))
        for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight), ('raw_candidate', prediction), ('candidate', candidate)]:
            np.testing.assert_array_equal(values[feb], np.load(m.OUT / 'winter' / f'{name}.npy'))
    for name, values in [('raw_candidate', prediction), ('candidate', candidate), ('baseline', baseline), ('confidence', previous)]: array(directory / f'{name}.npy', values)
    save(directory / 'segments.json', pieces)
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); t = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
    report = m.score(y, t, baseline, previous, candidate, support)
    if fold == 'Q1':
        report['months'] = {str(k): m.score(y[use], t[use], baseline[use], previous[use], candidate[use], support[use])
            for k in [1, 2, 3] for use in [cov.timestamp.dt.month.eq(k).to_numpy()]}
    save(directory / 'metrics.json', report); selection(fold, report)
    if replay: save(directory / 'replay.json', {'passed': True, 'model_and_histogram_fits_forbidden': True, 'all_arrays_metrics_exact': True, 'February_exact': fold == 'Q1'})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run'])
    parser.add_argument('--fold', choices=ORDER, default='march'); parser.add_argument('--replay', action='store_true'); args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.fold, args.replay)
