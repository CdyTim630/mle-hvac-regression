"""Fixed seasonal confirmation of the new household-prior CE + S10 fan-CDF blend, winter first."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_neural_fan_hh_bias as m
import numpy as np
import pandas as pd
import torch

OUT = m.OUT/'confirmation'
FOLDS = {'winter': 2, 'march': 3, 'may': 5, 'july': 7, 'august': 8}


def prepare():
    assert json.loads((m.OUT/'selection.json').read_text())['passed']
    assert json.loads((m.OUT/'replay_audit.json').read_text())['passed']
    assert json.loads((m.OUT/'independent_development_audit.json').read_text())['passed']
    old = json.loads((m.POOL/'confirmation/plan.json').read_text())
    files = [Path(__file__), Path(m.__file__),
             m.OUT/'plan.json', m.OUT/'selection.json', m.OUT/'replay_audit.json',
             m.OUT/'independent_development_audit.json',
             m.POOL/'confirmation/plan.json', m.POOL/'confirmation/acceptance.json', m.S10/'confirmation/plan.json', m.S10/'confirmation/acceptance.json', m.S10/'confirmation/independent_audit.json']
    paths = {}
    for fold,values in old['paths'].items():
        values = dict(values)
        values['probability'] = str((m.S10/'confirmation'/fold/'probability.npy').relative_to(ROOT))
        values['parity_ids'] = str((m.S10/'confirmation'/fold/'ids.npy').relative_to(ROOT))
        paths[fold] = values
        files += [ROOT/p for p in values.values()]
    for fold in [*FOLDS, 'Q1']:
        files += [m.S10/'confirmation'/fold/'candidate.npy']
    plan = {'hypothesis': 'The fixed25% household-prior neural distribution +75% S10 distribution blend improves beyond development months.',
            'development_spec_sha256': m.sha(m.OUT/'plan.json'),
            'folds': FOLDS, 'winter_fit_months': [4, 5, 6, 7, 8, 9],
            'forward_fit': 'All rows strictly before validation month',
            'all_model_settings': 'Unchanged frozen development spec:141 features,121 classes,fixed28epochs,sameLR,seed,batch sizes,train-only scaling/vocab,unweighted121classCE,fixed128-smoothing HH offset with same embedding dropout mask.',
            'paths': paths, 'baseline': 'Same-fold current accepted S10 fan arrays; all gates use S10',
            'gates': {'winter_delta_le': 0., 'forward_mean_lt': 0., 'forward_min_improved': 3, 'each_forward_delta_le': .01},
            'Q1': {'same_winter_checkpoint': True, 'quarter_delta_lt': 0., 'each_month_delta_le': .01,
                   'inference_batches': 'Each month separately, same8192rowbatches and roworder as February confirmation; exact February probability replay.'},
            'failure_policy': 'Winter first and immediate rejection if fanDelta>0. Otherwise complete4forwardfolds then reject if anygatefails; no blend/epoch/source rescue. Q1 only after5foldpass.',
            'leakage_scope': 'Existing repeated robustness folds; winter/Q1 retrospective, not independent external validation.',
            'source_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in sorted(set(files))}}
    path = OUT/'plan.json'
    plan['declared_utc'] = json.loads(path.read_text())['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    m.save(path, plan)
    print('CONFIRMATION_FROZEN', m.sha(path), flush=True)


def load_features():
    raw = pd.read_pickle(m.CACHE/'train.pkl')
    x = pd.read_pickle(m.CACHE/'train_features.pkl')
    extra = pd.read_pickle(m.CACHE/'extra_features_train.pkl'); thermal = pd.read_pickle(m.CACHE/'thermal_features_train.pkl')
    assert x.index.equals(raw.index) and x.index.equals(extra.index) and x.index.equals(thermal.index)
    return raw, pd.concat([x, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)


def pool(fold, prob, ids, plan):
    saved = {name: np.load(ROOT/path) for name, path in plan['paths'][fold].items()}
    np.testing.assert_array_equal(saved['ids'], ids)
    np.testing.assert_array_equal(saved['parity_ids'],ids)
    if 'base_ids' in saved:
        np.testing.assert_array_equal(saved['base_ids'], ids)
    bp, bq, p, q = [saved[name] for name in ['base_probability', 'base_quantiles', 'probability', 'quantiles']]
    baseline = np.load(m.S10/'confirmation'/fold/'candidate.npy')
    np.testing.assert_array_equal(np.rint(m.mix_median(bp, bq, p, q, prob, 0)*4)/4, baseline)
    candidate = np.rint(m.mix_median(bp, bq, p, q, prob)*4)/4
    return baseline, candidate


def score(frame, baseline, candidate):
    y = frame.fan_energy.to_numpy(dtype=float)
    masks = {'overall': np.isfinite(y), 'cold_lt50': np.isfinite(y) & frame.Outdoor_Temperature.lt(50).to_numpy(),
             'extreme_cold_le30': np.isfinite(y) & frame.Outdoor_Temperature.le(30).to_numpy(),
             'truth_zero': y == 0, 'truth_five': y == 5, 'truth_thirty': y == 30,
             'truth_other_interior': (y > 0) & (y < 30) & (y != 5)}
    result = {}
    for name, use in masks.items():
        if not use.any():
            continue
        before, after = [float(np.abs(y[use]-v[use]).mean()) for v in [baseline, candidate]]
        result[name] = {'rows': int(use.sum()), 'baseline_mae': before, 'candidate_mae': after,
                        'fan_delta': after-before, 'weighted_delta': .2*(after-before)}
    return result


def predict_q1(x, spec):
    folder = OUT/'winter'; device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['contract']['device'] == str(device)
    for name, digest in manifest['artifacts'].items():
        assert m.sha(folder/name) == digest
    ckpt = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
    model = m.DistributionMLP(ckpt['n_numeric'], ckpt['category_counts']).to(device)
    model.load_state_dict(ckpt['state_dict'])
    with np.load(folder/'preprocessing.npz') as z:
        prep = (z['means'].copy(), z['scales'].copy(), json.loads((folder/'vocabulary.json').read_text()))
    with np.load(folder/'household_prior.npz') as z:
        np.testing.assert_array_equal(model.household_logit_offset.detach().cpu().numpy(), z['offset'])
    p = m.predict(model, x, spec['numeric_features'], prep, device)
    del model, ckpt; gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    return p


def run(replay=False):
    assert 'lightgbm' not in sys.modules
    torch.set_num_threads(2)
    spec = json.loads((m.OUT/'plan.json').read_text()); plan = json.loads((OUT/'plan.json').read_text())
    assert spec['versions'] == {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    for mapping in [spec['source_sha256'], plan['source_sha256']]:
        for path, digest in mapping.items():
            assert m.sha(ROOT/path) == digest, path
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Confirmation replay forbids fitting')
        torch.optim.AdamW = forbidden
    raw, x = load_features()
    assert list(x.columns) == spec['features']
    reports = {}
    for fold, month in plan['folds'].items():
        fm = raw.timestamp.dt.month.isin(plan['winter_fit_months']) if fold == 'winter' else raw.timestamp.dt.month.lt(month)
        vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm, ['id', 'household_id', 'fan_energy']].reset_index(drop=True); valid = raw.loc[vm].reset_index(drop=True)
        print('CONFIRM_FOLD', fold, 'fit', len(fit), 'evaluate', len(valid), flush=True)
        probability = m.fit_predict(fit, valid.id.to_numpy(), x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True), spec, OUT/fold, replay)
        baseline, candidate = pool(fold, probability, valid.id.to_numpy(), plan)
        reports[fold] = score(valid, baseline, candidate)
        for name, value in [('ids', valid.id.to_numpy()), ('baseline', baseline), ('candidate', candidate)]:
            m.array(OUT/fold/(name+'.npy'), value)
        m.save(OUT/fold/'metrics.json', reports[fold]); print(fold, json.dumps(reports[fold]['overall']), flush=True)
        if fold == 'winter' and reports[fold]['overall']['fan_delta'] > 0:
            result = {'passed': False, 'production_eligible': False, 'Q1_passed': None,
                      'gates': {'winter_nonworse': False}, 'forward_not_run': True,
                      'reason': 'Winter necessary gate failed; no forward training or Q1',
                      'plan_sha256': m.sha(OUT/'plan.json')}
            m.save(OUT/'acceptance.json', result)
            if replay:
                m.save(OUT/'replay_audit.json', {'passed': True, 'training_calls_forbidden': True,
                    'all_completed_models_probabilities_predictions_metrics_exact': True,
                    'folds': ['winter'], 'plan_sha256': m.sha(OUT/'plan.json')})
            print(json.dumps(result, indent=2), flush=True)
            return
    ds = [reports[f]['overall']['fan_delta'] for f in ['march', 'may', 'july', 'august']]
    gates = {'winter_nonworse': reports['winter']['overall']['fan_delta'] <= 0,
             'forward_mean_negative': float(np.mean(ds)) < 0, 'at_least3of4': sum(v < 0 for v in ds) >= 3,
             'each_forward_le01': all(v <= .01 for v in ds)}
    result = {'gates': gates, 'passed': all(gates.values()), 'mean_forward_weighted_delta': .2*float(np.mean(ds)),
              'plan_sha256': m.sha(OUT/'plan.json'), 'Q1_passed': None}
    if result['passed']:
        mask = raw.timestamp.dt.month.le(3); valid = raw.loc[mask].reset_index(drop=True)
        xq = x.loc[mask].reset_index(drop=True)
        probability = np.empty((len(valid), 121), dtype='float32')
        for month in [1, 2, 3]:
            use = valid.timestamp.dt.month.eq(month).to_numpy()
            probability[use] = predict_q1(xq.loc[use].reset_index(drop=True), spec)
        feb = valid.timestamp.dt.month.eq(2).to_numpy()
        np.testing.assert_array_equal(probability[feb], np.load(OUT/'winter/probability.npy'))
        difference = float(np.max(np.abs(probability[feb]-np.load(OUT/'winter/probability.npy'))))
        baseline, candidate = pool('Q1', probability, valid.id.to_numpy(), plan)
        np.testing.assert_array_equal(candidate[feb], np.load(OUT/'winter/candidate.npy'))
        q1 = {'quarter': score(valid, baseline, candidate), 'months': {}, 'households': int(valid.household_id.nunique()),
              'retrospective_not_independent': True, 'same_winter_checkpoint': True,
              'february_probability_max_difference_from_batch_placement': difference, 'february_quarter_rounded_candidate_exact': True}
        for month in [1, 2, 3]:
            use = valid.timestamp.dt.month.eq(month).to_numpy()
            q1['months'][str(month)] = score(valid.loc[use].reset_index(drop=True), baseline[use], candidate[use])
        q1['passed'] = q1['quarter']['overall']['fan_delta'] < 0 and all(v['overall']['fan_delta'] <= .01 for v in q1['months'].values())
        for name, value in [('ids', valid.id.to_numpy()), ('probability', probability), ('baseline', baseline), ('candidate', candidate)]:
            m.array(OUT/'Q1'/(name+'.npy'), value)
        m.save(OUT/'Q1/metrics.json', q1); result['Q1_passed'] = q1['passed']
        print('Q1', json.dumps(q1['quarter']['overall']), flush=True)
    result['production_eligible'] = result['passed'] and result['Q1_passed'] is True
    m.save(OUT/'acceptance.json', result)
    if replay:
        m.save(OUT/'replay_audit.json', {'passed': True, 'training_calls_forbidden': True, 'all_models_probabilities_predictions_metrics_exact': True,
                                       'plan_sha256': m.sha(OUT/'plan.json')})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'replay'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.mode == 'replay')
