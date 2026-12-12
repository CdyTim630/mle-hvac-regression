"""Evaluate the single predeclared extended-round hurdle experiment.

Uses development-fold predictions, never edits a frozen recipe or submission.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from train_hvac import TARGETS, WEIGHTS, score
from train_optimized import finalize_prediction


def paired_household_interval(valid, baseline, candidate):
    truth = valid[TARGETS].to_numpy()
    observed = np.isfinite(truth).all(axis=1)
    weights = WEIGHTS
    delta = ((np.abs(candidate[observed]-truth[observed])-
              np.abs(baseline[observed]-truth[observed]))*weights).sum(axis=1)
    table = pd.DataFrame({'household': valid.loc[observed, 'household_id'].to_numpy(),
                          'delta': delta}).groupby('household').delta.agg(['sum', 'count'])
    rng = np.random.default_rng(20261008)
    picks = rng.integers(0, len(table), size=(4000, len(table)))
    boot = table['sum'].to_numpy()[picks].sum(axis=1)/table['count'].to_numpy()[picks].sum(axis=1)
    return {'weighted_delta': float(delta.mean()),
            'household_bootstrap_95pct': np.quantile(boot, [.025, .975]).tolist(),
            'households': len(table), 'replicates': len(boot),
            'uncertainty_note': 'Conditional on already selected predictions; '
             'does not account for repeated model selection on development folds.'}


def main():
    output = ROOT/'experiments/results/hurdle/thermal_long'
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    recipe = json.loads((ROOT/'experiments/recipes/frozen_v3.json').read_text())
    report = {'interpretation': 'Development-only convergence check using per-fold early stopping; '
              'not a frozen-round confirmation. NN predictions use the same development checkpoints '
              'as v3_development.json. No frozen recipe has been modified.', 'folds': {}}
    for fold, month in [('april', 4), ('september', 9)]:
        valid = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        old = np.load(ROOT/f'experiments/results/hurdle/thermal/{fold}_prediction.npy')
        new = np.load(output/f'{fold}_prediction.npy')
        base = np.load(ROOT/f'experiments/results/hurdle/base/{fold}_prediction.npy')
        tree = np.load(ROOT/f'experiments/results/neural/{fold}_frozen_v2_reference.npy')
        neural = np.load(ROOT/f'experiments/results/neural/residual_mlp_long/{fold}_predictions.npy')
        neural_ids = np.load(ROOT/f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy')
        np.testing.assert_array_equal(valid.id.to_numpy(), neural_ids)
        for tag in ['thermal', 'thermal_long', 'base']:
            component_ids = np.load(ROOT/f'experiments/results/hurdle/{tag}/{fold}_id.npy')
            np.testing.assert_array_equal(valid.id.to_numpy(), component_ids)
        for part in (old, new, base, tree, neural):
            assert part.shape == (len(valid), 4) and np.isfinite(part).all()
        np.testing.assert_allclose(tree[:, 1], old[:, 1].clip(0, 60))
        np.testing.assert_allclose(tree[:, 3], (.5*base[:, 3]+.5*old[:, 3]).clip(0, 30))
        changed = tree.copy()
        changed[:, 1] = new[:, 1].clip(0, 60)
        changed[:, 3] = (.5*base[:, 3]+.5*new[:, 3]).clip(0, 30)
        before = finalize_prediction(tree, recipe, neural)
        after = finalize_prediction(changed, recipe, neural)
        reference = np.load(ROOT/f'experiments/results/neural/{fold}_frozen_v3_development.npy')
        np.testing.assert_allclose(before, reference)
        # Also isolate the two substitutions to expose a tradeoff hidden by totals.
        variants = {'both': after}
        for name, column in [('cooling_only', 1), ('fan_only', 3)]:
            isolated = tree.copy(); isolated[:, column] = changed[:, column]
            variants[name] = finalize_prediction(isolated, recipe, neural)
        results = {'baseline_v3': score(valid, before), 'substitutions': {}, 'component_mae': {}}
        for target in ['cooling_energy', 'fan_energy']:
            j = TARGETS.index(target); take = valid[target].notna().to_numpy()
            y = valid.loc[take, target].to_numpy()
            results['component_mae'][target] = {
                'original': float(np.abs(old[take, j]-y).mean()),
                'extended': float(np.abs(new[take, j]-y).mean())}
        for name, prediction in variants.items():
            results['substitutions'][name] = {'score': score(valid, prediction),
                'paired_comparison': paired_household_interval(valid, before, prediction)}
            np.save(output/f'{fold}_v3_{name}_predictions.npy', prediction)
        report['folds'][fold] = results
    (output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
