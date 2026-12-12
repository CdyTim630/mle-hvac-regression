"""Fixed March/August confirmation of the final 3993-round fan q0.5 candidate.

Only q0.5 is fitted. The saved 600/456/1782 classifier/q0.1/q0.3 models are
copied exactly from long_confirmation_fan. No validation stopping or tuning.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import json
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_optimized as runner
from experiments.confirm_long_fan import expected_manifest, fit_component, hash_paths

OLD_KEY = 'fan_energy__hurdle_thermal_long'
NEW_KEY = 'fan_energy__hurdle_thermal_q50_3993'
OLD_ROUNDS = {'classifier': 600, '0.1': 456, '0.3': 1782, '0.5': 2000}
NEW_ROUNDS = {**OLD_ROUNDS, '0.5': 3993}


def validate_recipe(base, recipe):
    old, new = base['components'][OLD_KEY], recipe['components'][NEW_KEY]
    assert old['rounds'] == OLD_ROUNDS and new['rounds'] == NEW_ROUNDS
    for key in old.keys() - {'source', 'rounds'}: assert old[key] == new[key], key
    normalized = copy.deepcopy(recipe)
    normalized['description'] = base['description']
    normalized['components'].pop(NEW_KEY)
    normalized['components'][OLD_KEY] = old
    assert normalized['targets']['fan_energy']['members'] == [
        {'component': 'fan_energy__hurdle_base', 'weight': .5}, {'component': NEW_KEY, 'weight': .5}]
    normalized['targets']['fan_energy']['members'][1]['component'] = OLD_KEY
    assert normalized == base, 'Changes beyond the frozen q0.5 replacement are forbidden'


def prepare(args, base, recipe):
    validate_recipe(base, recipe)
    source_model = ROOT/'experiments/results/hurdle/thermal_fan_q50_4000/fan_energy_q0.5.txt'
    model = lgb.Booster(model_file=str(source_model))
    spec = recipe['components'][NEW_KEY]
    assert model.num_trees() == 3993 and model.feature_name() == spec['features']
    del model
    sources = [ROOT/name for name in ['experiments/confirm_fan_q50_3993.py',
        'experiments/confirm_long_fan.py', 'train_optimized.py', 'experiments/hurdle.py', 'train_hvac.py']]
    source_hashes = hash_paths(sources)
    snapshot = args.output_dir/'source_snapshots'/runner.digest(source_hashes)[:12]
    for source in sources:
        destination = snapshot/source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    provenance = {'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'shared_recipe_path': str(args.recipe.relative_to(ROOT)), 'recipe_sha256': runner.digest(recipe),
        'reference_recipe_sha256': runner.digest(base), 'source_file_sha256': source_hashes,
        'source_q05_model_sha256': runner.file_digest(source_model), 'fixed_rounds': NEW_ROUNDS,
        'only_model_permitted_to_train': 'q0.5', 'validation_stopping_or_tuning': False,
        'interpretation': 'Additional fixed-count checks on previously inspected months; not untouched holdouts.',
        'resource_policy': 'Start only after original cooling prefit exits; at most two large jobs.'}
    runner.core.save_json(args.output_dir/'prepare.json', provenance)
    return provenance


def difference(new, old):
    return None if new['weighted_mae'] is None or old['weighted_mae'] is None else new['weighted_mae']-old['weighted_mae']


def forward(fold, raw, x, signature, base, recipe, args):
    start, end = (pd.Timestamp(value, tz='UTC') for value in runner.FOLDS[fold])
    train_mask, valid_mask = raw.timestamp.lt(start), raw.timestamp.ge(start) & raw.timestamp.lt(end)
    fit, xx = (frame.loc[train_mask].reset_index(drop=True) for frame in [raw, x])
    valid, xv = (frame.loc[valid_mask].reset_index(drop=True) for frame in [raw, x])
    ids = valid.id.to_numpy(); assert len(np.unique(ids)) == len(ids)
    long_dir = ROOT/'optimized/long_confirmation_fan'/fold
    old_dir = long_dir/'models/fan_energy'/OLD_KEY
    tree_dir = ROOT/'optimized/frozen_v2'/fold
    v3_dir = ROOT/'optimized/frozen_v3'/fold
    nn_dir = ROOT/'experiments/results/neural/frozen_v1'
    base_fan_dir = tree_dir/'models/fan_energy/fan_energy__hurdle_base'
    for path in [long_dir/'ids.npy', old_dir/'prediction_ids.npy', tree_dir/'ids.npy',
                 v3_dir/'ids.npy', nn_dir/f'{fold}_ids.npy', base_fan_dir/'prediction_ids.npy']:
        np.testing.assert_array_equal(ids, np.load(path))
    assert json.loads((long_dir/'recipe.json').read_text()) == base
    assert json.loads((nn_dir/fold/'spec.json').read_text()) == recipe['neural']['spec']
    old_spec, spec = base['components'][OLD_KEY], recipe['components'][NEW_KEY]
    assert json.loads((old_dir/'manifest.json').read_text()) == expected_manifest(old_spec, fit, signature)
    old_provenance = json.loads((old_dir/'fit_provenance.json').read_text())
    for path, sha in old_provenance['model_file_sha256'].items():
        assert runner.file_digest(ROOT/path) == sha
    tree = np.load(tree_dir/'predictions.npy').copy()
    neural = np.load(nn_dir/f'{fold}_predictions.npy')
    original_v3 = np.load(v3_dir/'predictions.npy')
    np.testing.assert_array_equal(runner.finalize_prediction(tree, base, neural), original_v3)
    base_fan = np.load(base_fan_dir/'predictions.npy')
    old_fan = np.load(old_dir/'predictions.npy')
    tree[:, 3] = (.5*base_fan+.5*old_fan).clip(0, 30)
    long_reference = np.load(long_dir/'predictions.npy')
    np.testing.assert_array_equal(runner.finalize_prediction(tree, base, neural), long_reference)
    destination = args.output_dir/fold
    component_dir = destination/'models/fan_energy'/NEW_KEY
    destination.mkdir(parents=True, exist_ok=True)
    runner.core.save_json(destination/'recipe.json', recipe)
    runner.core.log(f'{fold}: fixed q0.5=3993 only; copy classifier/q0.1/q0.3 unchanged')
    new_fan = fit_component(spec, fit, valid, xx, xv, component_dir, signature, args.threads,
                           old_dir, old_spec)
    first_provenance = component_dir/'first_fit_provenance.json'
    current_provenance = json.loads((component_dir/'fit_provenance.json').read_text())
    assert set(current_provenance['newly_trained_models']).issubset({'0.5'})
    if not first_provenance.exists(): shutil.copy2(component_dir/'fit_provenance.json', first_provenance)
    original_fit = json.loads(first_provenance.read_text())
    assert original_fit['newly_trained_models'] == ['0.5']
    assert set(original_fit['copied_exact_models']) == {'classifier', '0.1', '0.3'}
    old_q = np.load(old_dir/'quantiles.npy')
    new_q = np.load(component_dir/'quantiles.npy')
    np.testing.assert_array_equal(new_q[:, :2], old_q[:, :2])
    np.testing.assert_array_equal(np.load(component_dir/'probability.npy'), np.load(old_dir/'probability.npy'))
    copied_hashes = {}
    for name in ['classifier.txt', 'q0.1.txt', 'q0.3.txt']:
        copied_hashes[name] = runner.file_digest(component_dir/name)
        assert copied_hashes[name] == runner.file_digest(old_dir/name)
    model = lgb.Booster(model_file=str(component_dir/'q0.5.txt'))
    assert model.num_trees() == 3993
    prefix = model.predict(xv.loc[:, spec['features']], num_iteration=2000, num_threads=args.threads)
    prefix_difference = float(np.max(np.abs(prefix-old_q[:, 2])))
    np.testing.assert_array_equal(prefix, old_q[:, 2])
    tree[:, 3] = (.5*base_fan+.5*new_fan).clip(0, 30)
    prediction = runner.finalize_prediction(tree, recipe, neural)
    np.testing.assert_array_equal(prediction[:, :3], original_v3[:, :3])
    np.testing.assert_array_equal(prediction[:, :3], long_reference[:, :3])
    np.save(destination/'predictions.npy', prediction); np.save(destination/'ids.npy', ids)
    seen = valid.household_id.isin(fit.household_id.unique())
    masks = {'overall': np.ones(len(valid), bool), 'seen': seen, 'new_households': ~seen,
             'cold': valid.Outdoor_Temperature.lt(50)}
    report = {'recipe_sha256': runner.digest(recipe), 'reference_recipe_sha256': runner.digest(base),
        'fixed_rounds_no_validation_selection': True, 'only_refitted_model': 'q0.5', 'frozen_rounds': NEW_ROUNDS,
        'total_rows': len(valid), 'training_positive_rows': int(fit.fan_energy.gt(0).sum()),
        'all_ids_verified': True, 'unmodified_targets_bitwise_preserved': True,
        'reference_reassembled_bitwise': True, 'prefix_2000_max_absolute_difference': prefix_difference,
        'prefix_2000_bitwise_equal': True, 'unchanged_model_sha256': copied_hashes,
        'slices': {}, 'interpretation': 'Additional fixed-count checks on previously inspected months; no validation early stopping or weight selection.'}
    for name, mask in masks.items():
        original_score = runner.core.score(valid, original_v3, mask)
        long_score = runner.core.score(valid, long_reference, mask)
        candidate_score = runner.core.score(valid, prediction, mask)
        report['slices'][name] = {'reference_v3': original_score, 'reference_long_2000': long_score,
            'candidate_3993': candidate_score, 'weighted_delta_vs_v3': difference(candidate_score, original_score),
            'weighted_delta_vs_long_2000': difference(candidate_score, long_score)}
    source_paths = [tree_dir/'predictions.npy', v3_dir/'predictions.npy', long_dir/'predictions.npy',
        long_dir/'ids.npy', base_fan_dir/'predictions.npy', old_dir/'probability.npy', old_dir/'quantiles.npy',
        old_dir/'predictions.npy', nn_dir/f'{fold}_predictions.npy']
    report['source_prediction_sha256'] = hash_paths(source_paths)
    report['prediction_sha256'] = runner.file_digest(destination/'predictions.npy')
    report['model_file_sha256'] = hash_paths([component_dir/name for name in
        ['classifier.txt', 'q0.1.txt', 'q0.3.txt', 'q0.5.txt']])
    runner.core.save_json(destination/'metrics.json', report)
    runner.core.log(f'{fold} fixed 3993 confirmation: {report["slices"]["overall"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-recipe', type=Path, default=ROOT/'experiments/recipes/frozen_v3_long_fan.json')
    parser.add_argument('--recipe', type=Path, default=ROOT/'experiments/recipes/frozen_v3_fan_q50_3993.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'optimized/fan_q50_3993_confirmation')
    parser.add_argument('--folds', nargs='+', choices=['march', 'august'], default=['march', 'august'])
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.threads <= 3: parser.error('Use at most three CPU threads')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base, recipe = json.loads(args.base_recipe.read_text()), json.loads(args.recipe.read_text())
    provenance = prepare(args, base, recipe)
    if args.prepare_only:
        runner.core.log(f'Prepared shared fixed recipe {runner.digest(recipe)}; no features loaded or model fitted')
        return
    signature = runner.checked_cache()
    provenance.update(started_utc=datetime.now(timezone.utc).isoformat(), status='started', folds=args.folds,
        threads=args.threads, feature_signature=signature,
        versions={'python': platform.python_version(), 'lightgbm': lgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__})
    runner.core.save_json(args.output_dir/'run.json', provenance)
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    x = runner.load_features('train', 'thermal')
    for fold in args.folds: forward(fold, raw, x, signature, base, recipe, args)
    assert runner.digest(json.loads(args.recipe.read_text())) == runner.digest(recipe)
    assert runner.digest(json.loads(args.base_recipe.read_text())) == runner.digest(base)
    provenance.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat())
    runner.core.save_json(args.output_dir/'run.json', provenance)


if __name__ == '__main__': main()
