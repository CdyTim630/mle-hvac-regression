"""One bounded September thermal fan q0.5 cap check; other heads are reused.

Training uses unchanged parameters/features and only increases the q0.5 cap
to 4000 with patience150. No frozen recipe or submission is modified.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_hvac as core
from train_optimized import checked_cache, finalize_prediction
from experiments.hurdle import load_features, params, mixture_median
from experiments.compare_thermal_long import paired_household_interval

OUTPUT = ROOT/'experiments/results/hurdle/thermal_fan_q50_4000'
LONG = ROOT/'experiments/results/hurdle/thermal_long'


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(raw, output):
    valid = raw.loc[raw.timestamp.ge(pd.Timestamp('2017-09-01', tz='UTC')) &
                    raw.timestamp.lt(pd.Timestamp('2017-10-01', tz='UTC'))].reset_index(drop=True)
    ids = valid.id.to_numpy()
    for tag in ['base', 'thermal', 'thermal_long', 'thermal_fan_q50_4000']:
        np.testing.assert_array_equal(ids, np.load(ROOT/f'experiments/results/hurdle/{tag}/september_id.npy'))
    nnroot = ROOT/'experiments/results/neural'
    np.testing.assert_array_equal(ids, np.load(nnroot/'residual_mlp_long/september_ids.npy'))
    probability = np.load(LONG/'september_fan_energy_probability.npy')
    quantiles = np.load(LONG/'september_fan_energy_quantiles.npy')
    replacement = np.load(output/'september_q0.5.npy')
    assert quantiles.shape == (len(valid), 3) and replacement.shape == (len(valid),)
    assert np.isfinite(replacement).all()
    candidate_quantiles = quantiles.copy(); candidate_quantiles[:, 2] = replacement
    baseline_fan = mixture_median(probability, quantiles, [.1, .3, .5])
    candidate_fan = mixture_median(probability, candidate_quantiles, [.1, .3, .5])
    long_matrix = np.load(LONG/'september_prediction.npy')
    np.testing.assert_allclose(baseline_fan, long_matrix[:, 3], rtol=1e-12, atol=1e-12)
    original_matrix = np.load(ROOT/'experiments/results/hurdle/thermal/september_prediction.npy')
    base_matrix = np.load(ROOT/'experiments/results/hurdle/base/september_prediction.npy')
    observed = valid.fan_energy.notna().to_numpy()
    positive = valid.fan_energy.gt(0).to_numpy()
    y = valid.fan_energy.to_numpy()
    metrics = {'positive_validation_rows': int(positive.sum()), 'observed_validation_rows': int(observed.sum()),
               'conditional_q05': {}, 'direct_mixture_mae': {}}
    old_quantiles = np.load(ROOT/'experiments/results/hurdle/thermal/september_fan_energy_quantiles.npy')
    for name, pred in [('original_q05', old_quantiles[:, 2]), ('q05_2000', quantiles[:, 2]), ('q05_extended', replacement)]:
        mae = float(np.abs(y[positive]-pred[positive]).mean())
        metrics['conditional_q05'][name] = {'positive_mae': mae, 'positive_pinball_loss': .5*mae}
    for name, pred in [('original_thermal', original_matrix[:, 3]), ('thermal_long_2000', baseline_fan), ('q05_extended_only', candidate_fan)]:
        metrics['direct_mixture_mae'][name] = float(np.abs(y[observed]-pred[observed]).mean())
    tree = np.load(nnroot/'september_frozen_v2_reference.npy')
    neural = np.load(nnroot/'residual_mlp_long/september_predictions.npy')
    recipe = json.loads((ROOT/'experiments/recipes/frozen_v3.json').read_text())
    baseline_v3 = finalize_prediction(tree, recipe, neural)
    np.testing.assert_allclose(baseline_v3, np.load(nnroot/'september_frozen_v3_development.npy'))
    variants = {'original_v3': baseline_v3}
    for label, fan in [('long_fan_2000', baseline_fan), ('extended_q05', candidate_fan)]:
        changed = tree.copy(); changed[:, 3] = (.5*base_matrix[:, 3]+.5*fan).clip(0, 30)
        variants[label] = finalize_prediction(changed, recipe, neural)
        changed[:, 1] = long_matrix[:, 1].clip(0, 60)
        variants[label+'_with_long_cooling'] = finalize_prediction(changed, recipe, neural)
    np.testing.assert_allclose(variants['long_fan_2000'], np.load(LONG/'september_v3_fan_only_predictions.npy'))
    np.testing.assert_allclose(variants['long_fan_2000_with_long_cooling'], np.load(LONG/'september_v3_both_predictions.npy'))
    metrics['ensembles'] = {name: core.score(valid, pred) for name, pred in variants.items()}
    metrics['paired_q05_extension_vs_2000'] = paired_household_interval(valid, variants['long_fan_2000'], variants['extended_q05'])
    metrics['paired_q05_extension_vs_original_v3'] = paired_household_interval(valid, baseline_v3, variants['extended_q05'])
    metrics['interpretation'] = ('Development-only head cap check with early stopping on September positive fan labels. '
                                 'All other saved heads are fixed; no untouched-holdout or hidden-Q4 claim.')
    for name, pred in variants.items(): np.save(output/f'september_{name}_predictions.npy', pred)
    np.save(output/'september_fan_energy_quantiles.npy', candidate_quantiles)
    np.save(output/'september_fan_energy_prediction.npy', candidate_fan)
    core.save_json(output/'comparison.json', metrics)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    if args.compare_only:
        compare(raw, OUTPUT); return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((LONG/'configuration.json').read_text())
    feature_signature = checked_cache()
    features = load_features('train', 'thermal')
    assert list(features.columns) == config['features']
    fit_mask = raw.timestamp.lt(pd.Timestamp('2017-09-01', tz='UTC'))
    val_mask = raw.timestamp.ge(pd.Timestamp('2017-09-01', tz='UTC')) & raw.timestamp.lt(pd.Timestamp('2017-10-01', tz='UTC'))
    positive = fit_mask & raw.fan_energy.notna() & raw.fan_energy.gt(0)
    valid = raw.loc[val_mask].reset_index(drop=True)
    xv = features.loc[val_mask].reset_index(drop=True)
    positive_val = valid.fan_energy.gt(0).to_numpy()
    np.testing.assert_array_equal(valid.id.to_numpy(), np.load(LONG/'september_id.npy'))
    parameters = params(SimpleNamespace(threads=3), 'quantile'); parameters['alpha'] = .5
    plan = {'target': 'fan_energy', 'fold': 'september', 'head': .5, 'maximum_rounds': 4000,
            'patience': 150, 'parameters': parameters, 'features': list(features.columns),
            'unchanged_other_heads': {'classifier': 600, '0.1': 456, '0.3': 1782},
            'training_positive_rows': int(positive.sum()), 'validation_positive_rows': int(positive_val.sum()),
            'feature_signature': feature_signature, 'source_sha256': file_hash(__file__),
            'unchanged_saved_arrays_sha256': {name: file_hash(LONG/name) for name in
                ['september_id.npy', 'september_fan_energy_probability.npy', 'september_fan_energy_quantiles.npy']}}
    core.save_json(OUTPUT/'plan.json', plan)
    ds = lgb.Dataset(features.loc[positive], label=raw.loc[positive, 'fan_energy'], categorical_feature=core.CATEGORICAL)
    vs = lgb.Dataset(xv.iloc[positive_val], label=valid.loc[positive_val, 'fan_energy'], reference=ds)
    history = {}; started = time.monotonic()
    core.log(f'One q.5 fit: {positive.sum():,} positive training rows, max4000/patience150/threads3')
    model = lgb.train(parameters, ds, num_boost_round=4000, valid_sets=[vs], valid_names=['positive_validation'],
                      callbacks=[lgb.early_stopping(150, verbose=True), lgb.record_evaluation(history), lgb.log_evaluation(250)])
    selected = model.best_iteration
    assert selected >= 2000, 'Earlier curve did not reproduce the existing 2000-round head'
    prediction_2000 = model.predict(xv, num_iteration=2000, num_threads=3)
    original_q2000 = np.load(LONG/'september_fan_energy_quantiles.npy')[:, 2]
    np.testing.assert_allclose(prediction_2000, original_q2000, rtol=1e-10, atol=1e-10)
    replacement = model.predict(xv, num_threads=3)
    model.save_model(str(OUTPUT/'fan_energy_q0.5.txt'))
    np.save(OUTPUT/'september_q0.5.npy', replacement)
    np.save(OUTPUT/'september_id.npy', valid.id.to_numpy())
    core.save_json(OUTPUT/'history.json', history)
    core.save_json(OUTPUT/'fit.json', {**plan, 'best_iteration': selected,
                   'selected_validation_pinball': model.best_score['positive_validation']['quantile'],
                   'first_2000_trees_match_saved_head': True, 'elapsed_seconds': time.monotonic()-started,
                   'model_sha256': file_hash(OUTPUT/'fan_energy_q0.5.txt')})
    core.save_json(OUTPUT/'configuration.json', {**config, 'tag': OUTPUT.name, 'rounds': 4000, 'patience': 150,
                   'targets': ['fan_energy'], 'folds': ['september'], 'trained_heads': [.5],
                   'other_heads_source': 'hurdle/thermal_long'})
    core.save_json(OUTPUT/'metrics.json', {'september': {'rounds': {'fan_energy': {
        'classifier': 600, '0.1': 456, '0.3': 1782, '0.5': selected}},
        'selection': 'September positive-label conditional q.5 early stopping; other heads reused unchanged'}})
    core.log(f'q.5 selected {selected} rounds; first2000 predictions match saved head; {time.monotonic()-started:.1f}s')
    compare(raw, OUTPUT)


if __name__ == '__main__': main()
