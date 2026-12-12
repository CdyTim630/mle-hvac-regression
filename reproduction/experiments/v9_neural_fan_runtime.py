"""Numerical-check correction for the frozen v9 neural distribution runner.

The original float32 121-way softmax sum tolerance was too strict (3e-7).
Its first run failed before checkpoint, predictions, or validation score.
Only the diagnostic tolerance changes to1e-5. Predictions and fitting remain
identical code and settings; probability normalization in CDF pooling is already
part of the frozen model specification.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v9_neural_fan_distribution as m
import numpy as np
import torch


def predict(model, x, numeric, prep, device):
    model.eval(); values = np.empty((len(x), 121), dtype='float32')
    with torch.inference_mode():
        for start in range(0, len(x), 8192):
            a, c = m.encode(x.iloc[start:start+8192], numeric, prep)
            values[start:start+len(a)] = model(torch.from_numpy(a).to(device), torch.from_numpy(c).to(device)).softmax(1).cpu().numpy()
    assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
    np.testing.assert_allclose(values.sum(1), 1, atol=1e-5, rtol=0)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'replay'])
    args = parser.parse_args()
    contract = {'frozen_plan_sha256': m.sha(m.OUT/'plan.json'), 'original_source_sha256': m.sha(Path(m.__file__)),
                'runtime_wrapper_sha256': m.sha(Path(__file__)),
                'only_change': 'float32 121-way softmax sum validation tolerance3e-7->1e-5; add upperbound1 guard; no modification to values/model/fitting/selection',
                'failed_run': 'development.log; exit1 before any checkpoint/prediction/validation score',
                'observed_max_abs_sum_error': 5.960464477539063e-7,
                'float32_121_terms_epsilon_bound': float(121*np.finfo(np.float32).eps),
                'settings_unchanged': True, 'no_validation_score_seen_before_runtime_fix': True}
    path = m.OUT/'runtime_contract.json'
    if args.mode == 'prepare':
        assert not (m.OUT/'april/model.pt').exists() and not (m.OUT/'april/metrics.json').exists()
        contract['declared_utc'] = datetime.now(timezone.utc).isoformat()
        m.save(path, contract)
        print('RUNTIME_PREPARED', m.sha(path), flush=True)
        return
    import json
    previous = json.loads(path.read_text()); contract['declared_utc'] = previous['declared_utc']
    assert previous == contract
    m.predict = predict
    m.run(replay=args.mode == 'replay')


if __name__ == '__main__':
    main()
