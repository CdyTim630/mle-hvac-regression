"""No-fit, no-query-label diagnosis of the frozen indoor CDF assertion."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v12_indoor_mode_distribution as m
from experiments import v12_indoor_mode_distribution_math as math

OUT = m.OUT/'numerical_diagnosis'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run():
    import lightgbm as lgb
    def forbidden(*a, **kw): raise AssertionError('Any fitting is forbidden in numerical diagnosis')
    lgb.train = forbidden
    plan = m.read(m.OUT/'plan.json'); d = m.OUT/'april'
    for p, h in plan['source_sha256'].items(): assert sha(ROOT/p) == h, p
    OUT.mkdir(parents=True, exist_ok=True)
    # These frames contain supplied covariates only. No query T/C/H is used.
    context = pd.read_pickle(m.CACHE/'train.pkl')[['id', 'timestamp']]
    query = context.timestamp.dt.month.eq(4)
    parts = [pd.read_pickle(m.CACHE/n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['original_spec']['features']].loc[query].copy()
    ids = context.loc[query, 'id'].to_numpy()
    contract = m.read(d/'q0.1_manifest.json')['contract']
    assert m.ah(ids) == contract['query_ids_sha256']
    for mode in range(4):
        z = x.copy(); z[m.MODE] = np.int8(mode)
        assert m.ah(z.to_numpy()) == contract['query_design_sha256_by_mode'][str(mode)]
    quantiles = []
    for alpha in m.ALPHAS:
        path = d/f'q{alpha}.txt'; meta = m.read(d/f'q{alpha}_manifest.json')
        assert meta['model_sha256'] == sha(path)
        model = lgb.Booster(model_file=str(path))
        assert model.num_trees() == 1800 and model.feature_name() == plan['features']
        values = m.query_all_modes(model, x, plan['features'])
        assert m.ah(values) == meta['first_prediction_sha256']
        quantiles.append(values); del model
    q = np.stack(quantiles, axis=2)
    energy = {}
    for target, entries in plan['energy_sources']['april'].items():
        np.testing.assert_array_equal(ids, np.load(ROOT/entries['ids']['path']))
        energy[target] = [np.load(ROOT/entries[k]['path']) for k in ['p', 'q']]
    w = math.mode_weights(*energy['cooling'], *energy['heating'])
    assert m.ah(w) == contract['predicted_mode_weights_sha256']
    lower, upper = contract['residual_bounds']
    decoded = np.empty(len(q)); right = np.empty(len(q)); left = np.empty(len(q))
    selected_lo = np.empty(len(q)); selected_hi = np.empty(len(q)); fractions = np.empty(len(q))
    for first in range(0, len(q), 2048):
        sl = slice(first, first+2048); k, weight = math.knots(q[sl], lower, upper), w[sl]
        support = np.sort(k.reshape(len(k), 28), axis=1)
        rc = np.column_stack([math.cdf(k, weight, support[:, j]) for j in range(28)])
        at = np.argmax(rc >= .5, axis=1); row = np.arange(len(k))
        hi = support[row, at]; before = np.maximum(at-1, 0)
        lo = support[row, before]; flo = rc[row, before]
        fhi_left = math.cdf(k, weight, hi, right=False)
        continuous = (at > 0) & (hi > lo) & (fhi_left >= .5) & (fhi_left > flo)
        fraction = np.divide(.5-flo, fhi_left-flo, out=np.zeros(len(k)), where=continuous).clip(0., 1.)
        value = np.where(continuous, lo+fraction*(hi-lo), hi)
        decoded[sl] = value; selected_lo[sl] = lo; selected_hi[sl] = hi; fractions[sl] = fraction
        right[sl] = math.cdf(k, weight, value); left[sl] = math.cdf(k, weight, value, right=False)
    bad = np.flatnonzero((right < .5-2e-13) | (left > .5+2e-13))
    details = []
    for i in bad[:128]:
        oracle = m.scalar_inverse(q[i], w[i], lower, upper)
        details.append({'position': int(i), 'id': int(ids[i]), 'raw_quantiles_by_mode': q[i].tolist(),
                        'mode_weights': w[i].tolist(), 'decoded': float(decoded[i]), 'oracle': oracle,
                        'difference': float(decoded[i]-oracle), 'cdf_right': float(right[i]),
                        'cdf_left': float(left[i]), 'lo': float(selected_lo[i]), 'hi': float(selected_hi[i]),
                        'fraction': float(fractions[i]), 'decoded_minus_hi': float(decoded[i]-selected_hi[i]),
                        'decoded_minus_lo': float(decoded[i]-selected_lo[i])})
    report = {'source_sha256': sha(__file__), 'plan_sha256': sha(m.OUT/'plan.json'),
              'failed_original_log_sha256': sha(m.OUT/'april_run.log'),
              'no_fit': True, 'query_covariates_only_no_TCH_labels': True,
              'all5native_head_predictions_match_first_manifest_hash': True,
              'query_rows': len(q), 'residual_bounds': [lower, upper],
              'failed_CDF_bracket_rows': len(bad), 'detailed_first_failed_rows': details,
              'max_rightCDF_shortfall': float(np.maximum(.5-right, 0.).max()),
              'max_leftCDF_excess': float(np.maximum(left-.5, 0.).max())}
    for name, values in [('conditional_quantiles', q), ('mode_weights', w), ('ids', ids),
                         ('frozen_decoded', decoded), ('bad_indices', bad)]:
        path = OUT/f'{name}.npy'
        if path.exists(): np.testing.assert_array_equal(np.load(path), values)
        else: np.save(path, values)
    m.save(OUT/'diagnosis.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'detailed_first_failed_rows'}, indent=2), flush=True)
    print(json.dumps(details[:4], indent=2), flush=True)


if __name__ == '__main__': run()
