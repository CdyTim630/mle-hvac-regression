"""Read-only model replay: quantify the 2000-tree prefix reproduction error."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features


def main():
    output = ROOT/'experiments/results/hurdle/thermal_fan_q50_4000'
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    take = raw.timestamp.ge(pd.Timestamp('2017-09-01', tz='UTC')) & raw.timestamp.lt(pd.Timestamp('2017-10-01', tz='UTC'))
    np.testing.assert_array_equal(raw.loc[take, 'id'].to_numpy(), np.load(output/'september_id.npy'))
    features = load_features('train', 'thermal').loc[take].reset_index(drop=True)
    model = lgb.Booster(model_file=str(output/'fan_energy_q0.5.txt'))
    replay = model.predict(features, num_iteration=2000, num_threads=3)
    reference = np.load(ROOT/'experiments/results/hurdle/thermal_long/september_fan_energy_quantiles.npy')[:, 2]
    maximum = float(np.max(np.abs(replay-reference)))
    np.testing.assert_allclose(replay, reference, rtol=1e-10, atol=1e-10)
    report = {'mode': 'saved-model prediction only; no training', 'rows': len(replay),
              'prefix_trees': 2000, 'maximum_absolute_prediction_difference': maximum,
              'exact_array_equal': bool(np.array_equal(replay, reference)),
              'rtol': 1e-10, 'atol': 1e-10,
              'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'prefix_replay_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
