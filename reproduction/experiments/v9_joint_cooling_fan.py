"""One fixed saved-prediction consistency hypothesis; no model fitting.

Clip cooling at twice the accepted pooled-CDF fan prediction. This is an
empirical support constraint, not a guarantee of improved marginal MAE.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v9/joint_cooling_fan'
COOL = ROOT / 'experiments/results/optimization_v9/cooling_four_mass'
FAN = ROOT / 'experiments/results/optimization_v9/distribution_pool'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == value, f'Immutable evidence differs: {path}'
    else:
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def project(cooling, fan):
    c, f = np.asarray(cooling, dtype=float), np.asarray(fan, dtype=float)
    assert c.shape == f.shape and np.isfinite(c).all() and np.isfinite(f).all()
    assert ((c >= 0) & (c <= 60)).all() and ((f >= 0) & (f <= 30)).all()
    assert np.equal(c * 4, np.rint(c * 4)).all()
    assert np.equal(f * 4, np.rint(f * 4)).all()
    return np.minimum(c, 2 * f)


def prepare():
    # These are algebraic checks without competition targets or scores.
    c = np.array([0., 1., 30., 60., 10., .25])
    f = np.array([0., 0., 30., 20., 4., .25])
    p = project(c, f)
    np.testing.assert_array_equal(p, [0., 0., 30., 40., 8., .25])
    np.testing.assert_array_equal(project(p, f), p)
    assert np.equal(p * 4, np.rint(p * 4)).all()
    paths = [Path(__file__), COOL / 'plan.json', FAN / 'plan.json',
             FAN / 'confirmation/acceptance.json',
             ROOT / 'experiments/results/optimization_v9/equipment_diagnostic/description.json',
             ROOT / 'experiments/cache/train.pkl', ROOT / 'submission_v9_cdf_pool.csv']
    for fold in ['april', 'september']:
        paths.append(FAN / f'development/{fold}/cdf75.npy')
    plan = {
        'hypothesis': 'Observed Apr-Aug cooling labels never exceed twice the simultaneous fan labels. Applying that support constraint to separate marginal predictions may reduce small false-positive cooling predictions.',
        'caution': 'Observed support is not proof for unseen Q4. Projecting an erroneous fan median can worsen cooling MAE. April appears in the descriptive training diagnostic, so development is not a pristine holdout.',
        'candidate_count': 1,
        'equation': 'cooling_new = min(cooling_v4_final, 2 * fan_v9_cdf_pool); other targets unchanged',
        'no_parameter_grid_or_alternative_projection': True,
        'development': {'april': 4, 'september': 9},
        'baseline': 'Current submitted CDF-pool recipe: fixed v4 cooling tree/NN median blend, v9 CDF-pool fan',
        'cooling_source': 'cooling_four_mass/<fold>/baseline_final.npy and ids.npy; upstream fixed plan pinned here, arrays bound before scoring once available',
        'fan_source': 'distribution_pool/development/<fold>/cdf75.npy, same month IDs checked against raw data',
        'gates': {'each_cooling_delta_le': 0., 'mean_weighted_delta_le': -.001},
        'early_failure': 'If April worsens, stop without September candidate scoring because a necessary gate has failed.',
        'confirmation': 'Only after development passes: separately freeze fixed March/May/July/August and February winter controls; >=3/4 forward improve, mean<0, each target delta<=.01, winter<=0; whole Q1 same winter models if feasible. No submission without confirmation.',
        'no_training_or_model_inference': True,
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
        'selfcheck': {'expected_projection': True, 'idempotent': True, 'quarter_grid': True},
    }
    path = OUT / 'plan.json'
    plan['declared_utc'] = json.loads(path.read_text())['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    save(path, plan)
    print(json.dumps({'prepared': True, 'plan_sha256': sha(path)}), flush=True)


def run():
    plan = json.loads((OUT / 'plan.json').read_text())
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    reports = {}
    for fold, month in plan['development'].items():
        paths = [COOL / fold / name for name in ['ids.npy', 'baseline_final.npy', 'metrics.json']]
        if not all(p.exists() for p in paths):
            print(json.dumps({'waiting_for_upstream': fold, 'scores_completed': list(reports)}), flush=True)
            return
        save(OUT / fold / 'inputs.json', {str(p.relative_to(ROOT)): sha(p) for p in paths})
        frame = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        ids, c = np.load(paths[0]), np.load(paths[1])
        np.testing.assert_array_equal(ids, frame.id.to_numpy())
        f = np.load(FAN / f'development/{fold}/cdf75.npy')
        candidate = project(c, f)
        y = frame.cooling_energy.to_numpy(dtype=float)
        masks = {'overall': np.isfinite(y), 'changed': np.isfinite(y) & (candidate != c),
                 'cold_lt50': np.isfinite(y) & frame.Outdoor_Temperature.lt(50).to_numpy(),
                 'truth_zero': y == 0, 'truth_positive': y > 0}
        slices = {}
        for name, use in masks.items():
            if not use.any():
                continue
            a, b = [float(np.abs(y[use] - v[use]).mean()) for v in [c, candidate]]
            slices[name] = {'rows': int(use.sum()), 'baseline_mae': a, 'candidate_mae': b,
                            'cooling_delta': b-a, 'weighted_delta': .2*(b-a)}
        report = {'fold': fold, 'changed_rows': int((candidate != c).sum()), 'slices': slices,
                  'plan_sha256': sha(OUT/'plan.json'), 'fan_unchanged': True, 'model_calls': 0}
        save(OUT/fold/'metrics.json', report)
        path = OUT/fold/'candidate_cooling.npy'
        if path.exists():
            np.testing.assert_array_equal(np.load(path), candidate)
        else:
            np.save(path, candidate)
        reports[fold] = report
        print(json.dumps(report), flush=True)
        if fold == 'april' and slices['overall']['cooling_delta'] > 0:
            save(OUT/'selection.json', {'passed': False, 'reason': 'April necessary non-worse gate failed',
                                       'september_scored': False, 'plan_sha256': sha(OUT/'plan.json')})
            return
    deltas = [r['slices']['overall']['cooling_delta'] for r in reports.values()]
    gates = {'both_nonworse': all(d <= 0 for d in deltas), 'mean_weighted_le_minus001': .2*float(np.mean(deltas)) <= -.001}
    save(OUT/'selection.json', {'passed': all(gates.values()), 'gates': gates,
                              'deltas': deltas, 'mean_weighted_delta': .2*float(np.mean(deltas)),
                              'plan_sha256': sha(OUT/'plan.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run()
