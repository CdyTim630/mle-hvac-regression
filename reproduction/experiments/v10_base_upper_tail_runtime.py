"""Narrow native constant-head count exception for the frozen upper-tail branch.

The original requested 1200 rounds, source, plan and saved models stay intact.
Only q.9's single constant-30 tree may have fewer actual trees; no early stopping.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import v10_base_upper_tail as core

CONTRACT = core.OUT / 'runtime_contract.json'


def check_count(model, alpha, labels):
    count = model.num_trees()
    if count == core.ROUNDS:
        return {'requested_rounds': core.ROUNDS, 'actual_trees': count, 'native_constant_stop': False}
    assert alpha == .9 and count == 1, 'Only a q.9 single constant tree may stop structurally'
    dump = model.dump_model()
    tree = dump['tree_info'][0]
    assert len(dump['tree_info']) == 1 and tree['num_leaves'] == 1
    assert tree['tree_structure'] == {'leaf_value': 30, 'leaf_count': len(labels)}
    assert core.np.isfinite(labels).all() and (labels > 0).all() and (labels <= 30).all()
    assert float(core.np.quantile(labels, .9)) == 30.
    assert model.params['objective'] == 'quantile' and float(model.params['alpha']) == .9
    return {'requested_rounds': core.ROUNDS, 'actual_trees': count, 'native_constant_stop': True,
            'single_leaf_value': 30., 'fit_q90': 30., 'fit_rows': len(labels)}


def train_heads(fit, ids, x, xv, plan, directory, replay):
    # Same data, contracts, parameters, fit calls and predictions as frozen core.
    directory.mkdir(parents=True, exist_ok=True); positive = fit.fan_energy.gt(0).to_numpy()
    predictions = []; y = fit.loc[positive, 'fan_energy'].to_numpy()
    for alpha in core.NEW_LEVELS:
        path = directory / f'q{alpha}.txt'; meta = directory / f'q{alpha}_manifest.json'
        contract = {'plan_sha256': core.sha(core.OUT / 'plan.json'), 'alpha': alpha, 'rounds': core.ROUNDS,
            'parameters': dict(plan['parameters'], alpha=alpha), 'features': plan['features'],
            'positive_fit_ids_hash': core.ahash(fit.loc[positive, 'id'].to_numpy()), 'positive_fit_label_hash': core.ahash(y),
            'positive_fit_rows': int(positive.sum()), 'validation_ids_hash': core.ahash(ids)}
        if meta.exists():
            saved = json.loads(meta.read_text()); assert saved['contract'] == contract and core.sha(path) == saved['model_sha256']
            model = core.lgb.Booster(model_file=str(path))
        else:
            assert not replay and not path.exists()
            ds = core.lgb.Dataset(x.loc[positive], label=y, categorical_feature=plan['categorical_features']); started = time.monotonic()
            print(f'FIT {directory.parent.name} base q{alpha} positive={len(y)} requested_rounds={core.ROUNDS}', flush=True)
            model = core.lgb.train(contract['parameters'], ds, num_boost_round=core.ROUNDS); model.save_model(str(path))
            core.save(meta, {'contract': contract, 'model_sha256': core.sha(path), 'fit_seconds': time.monotonic() - started})
            del ds
        assert model.feature_name() == plan['features'] and float(model.params['alpha']) == alpha
        count = check_count(model, alpha, y)
        prediction = model.predict(xv, num_threads=3)
        if count['native_constant_stop']: assert (prediction == 30.).all()
        core.save(directory / f'q{alpha}_actual_count.json', dict(count, model_sha256=core.sha(path),
            runtime_contract_sha256=core.sha(CONTRACT), alpha=alpha,
            constant_predictions_exactly30=True if count['native_constant_stop'] else None))
        predictions.append(prediction); del model
    return core.np.column_stack(predictions)


def prepare():
    assert not list(core.OUT.glob('*/metrics.json')), 'Runtime exception must be frozen before candidate scoring'
    paths = [Path(__file__), Path(core.__file__), core.OUT / 'plan.json', core.OUT / 'constant_tail_incident.json',
             core.OUT / 'constant_prediction_check.json', core.OUT / 'audit_saved_tail.py']
    paths += sorted((core.OUT / 'april/models').glob('*'))
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Runtime assertion repair after native structural stopping, before candidate scores; not a model/hyperparameter revision.',
        'original_failure_exec_session': 36166,
        'permitted_exception': 'Only alpha=.9 requested1200 resulting in1 tree with one leaf exactly30 and fit-label q90=30; all scored predictions exactly30. All other shortened models raise.',
        'unchanged': 'Original source/plan, positive cohort, features, parameters, all requested rounds1200, no validation set or early stopping, existing model bytes, pooling and gates.',
        'retrain_existing_models': False,
        'source_sha256': {str(p.relative_to(core.ROOT)): core.sha(p) for p in paths}}
    if CONTRACT.exists(): plan['declared_utc'] = json.loads(CONTRACT.read_text())['declared_utc']
    core.save(CONTRACT, plan)
    print(json.dumps({'runtime_contract_sha256': core.sha(CONTRACT)}), flush=True)


def run(fold, replay):
    contract = json.loads(CONTRACT.read_text())
    for path, digest in contract['source_sha256'].items(): assert core.sha(core.ROOT / path) == digest, path
    if fold == 'Q1':
        # Explicit guard before native prediction; same fitted winter models only.
        manifest = json.loads((core.OUT / 'winter/manifest.json').read_text())
        for alpha in core.NEW_LEVELS:
            path = core.OUT / 'winter/models' / f'q{alpha}.txt'
            head = json.loads(path.with_name(f'q{alpha}_manifest.json').read_text())
            count = json.loads(path.with_name(f'q{alpha}_actual_count.json').read_text())
            assert core.sha(path) == head['model_sha256'] == manifest['model_files_sha256'][str(alpha)] == count['model_sha256']
            assert count['runtime_contract_sha256'] == core.sha(CONTRACT)
    if replay:
        def forbidden(*a, **k): raise AssertionError('LightGBM fit forbidden during saved-model replay')
        core.lgb.train = forbidden
    core.train_heads = train_heads
    core.run(fold, replay=replay)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run'])
    p.add_argument('--fold', choices=[*core.FOLDS, 'Q1'], default='april'); p.add_argument('--predict-only', action='store_true'); args = p.parse_args()
    if args.mode == 'prepare': prepare()
    else: run(args.fold, args.predict_only)
