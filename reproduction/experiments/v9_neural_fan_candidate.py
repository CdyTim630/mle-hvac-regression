"""Train/replay the fixed neural fan distribution after seasonal acceptance.

Preserve the S09 CSV's ID and other three target field texts byte-for-byte.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v9_neural_fan_distribution as m
from experiments import v9_neural_fan_runtime as runtime
import numpy as np
import pandas as pd
import torch

OUT = ROOT/'optimized/neural_fan_cdf_candidate'
SOURCE = ROOT/'submission_v9_cdf_pool.csv'
OUTPUT = ROOT/'submission_v9_neural_cdf.csv'
BASE = ROOT/'optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base'
FOUR = ROOT/'optimized/four_mass_candidate/test'


def prepare():
    acceptance = json.loads((m.OUT/'confirmation/acceptance.json').read_text())
    assert acceptance['production_eligible'] is True
    assert json.loads((m.OUT/'confirmation/replay_audit.json').read_text())['passed']
    assert json.loads((m.OUT/'confirmation/independent_audit.json').read_text())['passed']
    files = [Path(__file__), Path(m.__file__), Path(runtime.__file__), SOURCE,
             m.OUT/'plan.json', m.OUT/'runtime_contract.json', m.OUT/'selection.json',
             m.OUT/'confirmation/plan.json', m.OUT/'confirmation/acceptance.json',
             m.OUT/'confirmation/replay_audit.json', m.OUT/'confirmation/independent_audit.json',
             ROOT/'optimized/cdf_pool_candidate/production_plan.json']
    for split in ['train', 'test']:
        files += [m.CACHE/f for f in [f'{split}.pkl', f'{split}_features.pkl', f'extra_features_{split}.pkl', f'thermal_features_{split}.pkl']]
    for folder in [BASE, FOUR]:
        files += [folder/(n+'.npy') for n in ['prediction_ids', 'probability', 'quantiles']]
    plan = {'baseline_public': 1.62832, 'baseline_csv': str(SOURCE.relative_to(ROOT)), 'candidate_csv': str(OUTPUT.relative_to(ROOT)),
            'training': 'All finite train fan labels; unchanged121-class neural spec, fixed28epochs, fit-only scaler/vocab; no test labels.',
            'rule': '75%S09 distribution +25%neural discrete distribution; exact inverse over union knots/atoms at.5, nearest.25.',
            'other_targets': 'ID and first3target rawCSVfieldtext retained exactly.',
            'source_sha256': {str(p.relative_to(ROOT)): m.sha(p) for p in sorted(set(files))},
            'limitation': 'Privateunknown; repeatedvalidation; inheritedbaseCDFupper-tail assumption; same-checkpoint replay required, retrainingnotclaimedbitwise.'}
    path = OUT/'production_plan.json'
    plan['declared_utc'] = json.loads(path.read_text())['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    m.save(path, plan); print('PRODUCTION_FROZEN', m.sha(path), flush=True)


def features(split):
    raw = pd.read_pickle(m.CACHE/f'{split}.pkl')
    x = pd.read_pickle(m.CACHE/f'{split}_features.pkl')
    extra = pd.read_pickle(m.CACHE/f'extra_features_{split}.pkl'); thermal = pd.read_pickle(m.CACHE/f'thermal_features_{split}.pkl')
    assert raw.index.equals(x.index) and x.index.equals(extra.index) and x.index.equals(thermal.index)
    return raw, pd.concat([x, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)


def run(replay=False):
    assert 'lightgbm' not in sys.modules
    torch.set_num_threads(2); m.predict = runtime.predict
    spec = json.loads((m.OUT/'plan.json').read_text()); plan = json.loads((OUT/'production_plan.json').read_text())
    assert spec['versions'] == {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    for mapping in [spec['source_sha256'], plan['source_sha256']]:
        for path, digest in mapping.items():
            assert m.sha(ROOT/path) == digest, path
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Full-data replay forbids training')
        torch.optim.AdamW = forbidden
    train, x = features('train'); test, xv = features('test')
    assert list(x.columns) == list(xv.columns) == spec['features']
    assert train.timestamp.max() < test.timestamp.min()
    ids = test.id.to_numpy(); assert len(ids) == 883200 and len(np.unique(ids)) == len(ids)
    source = pd.read_csv(SOURCE, float_precision='round_trip')
    np.testing.assert_array_equal(ids, source.id.to_numpy())
    np.testing.assert_array_equal(ids, np.load(BASE/'prediction_ids.npy'))
    np.testing.assert_array_equal(ids, np.load(FOUR/'prediction_ids.npy'))
    probability = m.fit_predict(train[['id', 'fan_energy']], ids, x, xv, spec, OUT/'model', replay)
    bp, bq = [np.load(BASE/(n+'.npy')) for n in ['probability', 'quantiles']]
    p, q = [np.load(FOUR/(n+'.npy')) for n in ['probability', 'quantiles']]
    baseline = source.fan_energy.to_numpy()
    np.testing.assert_array_equal(np.rint(m.mix_median(bp, bq, p, q, probability, 0)*4)/4, baseline)
    fan = np.rint(m.mix_median(bp, bq, p, q, probability)*4)/4
    m.array(OUT/'ids.npy', ids); m.array(OUT/'fan.npy', fan)
    target = OUT/'submission_replay.csv' if replay else OUTPUT
    assert not target.exists(), f'Refusing to overwrite {target}'
    with SOURCE.open() as src, target.open('w') as dst:
        header = src.readline(); assert header.strip() == 'id,indoor_temperature,cooling_energy,heating_energy,fan_energy'
        dst.write(header); rows = 0
        for rows, line in enumerate(src, 1):
            assert int(line.split(',', 1)[0]) == ids[rows-1]
            dst.write(line.rsplit(',', 1)[0]+f',{fan[rows-1]:.2f}\n')
        assert rows == len(ids)
    check = pd.read_csv(target, float_precision='round_trip')
    np.testing.assert_array_equal(check.iloc[:, :4].to_numpy(), source.iloc[:, :4].to_numpy())
    np.testing.assert_array_equal(check.fan_energy.to_numpy(), fan)
    assert np.isfinite(check.iloc[:, 1:].to_numpy()).all() and (check.iloc[:, 2:].to_numpy() >= 0).all()
    with SOURCE.open() as a, target.open() as b:
        for left, right in zip(a, b):
            assert left.rsplit(',', 1)[0] == right.rsplit(',', 1)[0]
    report = {'rows': len(ids), 'csv': str(target.relative_to(ROOT)), 'csv_sha256': m.sha(target),
              'production_plan_sha256': m.sha(OUT/'production_plan.json'), 'model_manifest_sha256': m.sha(OUT/'model/manifest.json'),
              'ids_other3target_values_and_fieldtext_exact': True, 'all_finite': True, 'all_energies_nonnegative': True,
              'fan_quarter_grid': bool(np.equal(fan*4, np.rint(fan*4)).all()), 'fan_range': [float(fan.min()), float(fan.max())],
              'changed_rows': int(np.count_nonzero(fan != baseline)), 'mean_absolute_prediction_change': float(np.abs(fan-baseline).mean()),
              'prediction_change_is_not_accuracy': True, 'monthly': {}}
    for month in [10, 11, 12]:
        use = test.timestamp.dt.month.eq(month).to_numpy()
        report['monthly'][str(month)] = {'baseline_fan_mean': float(baseline[use].mean()), 'candidate_fan_mean': float(fan[use].mean()),
                                        'changed_rows': int(np.count_nonzero(fan[use] != baseline[use]))}
    if replay:
        assert target.read_bytes() == OUTPUT.read_bytes()
        report.update(training_calls_forbidden=True, independent_process_csv_bytes_exact=True)
    m.save(OUT/('replay_audit.json' if replay else 'production_audit.json'), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run', 'replay'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.mode == 'replay')
