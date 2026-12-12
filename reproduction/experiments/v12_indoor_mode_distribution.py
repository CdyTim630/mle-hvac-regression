"""One fixed privileged-fit HVAC-mode indoor CDF, marginalized at inference.

Only the thermal indoor expert is replaced. True C/H mode is permitted inside
the outer fit; query mode is integrated using frozen predicted marginals.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
import time
for key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_indoor_oof_energy as original
from experiments import v12_indoor_mode_distribution_math as math

OUT = ROOT/'experiments/results/optimization_v12/indoor_mode_distribution'
CACHE = ROOT/'experiments/cache'
RECIPE = ROOT/'experiments/recipes/frozen_v4.json'
INPUTS = ROOT/'experiments/results/optimization_v10/fan_conditional_marginal_feasibility/inputs.json'
FOLDS = {'april': 4, 'september': 9}
ALPHAS = [.1, .3, .5, .7, .9]
MODE = 'fit_HVAC_mode'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def read(path): return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False)+'\n'
    if path.exists(): assert path.read_text() == text, path
    else: path.write_text(text)


def array(path, value, replay):
    if replay: np.testing.assert_array_equal(np.load(path), value)
    else:
        assert not path.exists(), path
        np.save(path, value)


def cohort(raw, prefix):
    # Apply permitted time scope before accessing any labels.
    part = raw.loc[prefix, ['id', 'indoor_temperature', 'cooling_energy', 'heating_energy']]
    part = part.loc[np.isfinite(part[['indoor_temperature', 'cooling_energy', 'heating_energy']].to_numpy()).all(1)]
    assert len(part) and (part[['cooling_energy', 'heating_energy']].to_numpy() >= 0).all()
    mode = (part.cooling_energy.gt(0).astype(np.int8)
            + 2*part.heating_energy.gt(0).astype(np.int8)).to_numpy(np.int8)
    assert np.isin(mode, [0, 1, 2, 3]).all()
    return part, mode


def scalar_inverse(raw, weights, lower, upper):
    """Synthetic independent rational event-sweep oracle; no vector CDF calls."""
    from fractions import Fraction as F
    q = np.sort(np.clip(raw, lower, upper), axis=1)
    values = np.column_stack([np.full(4, lower), q, np.full(4, upper)])
    total = sum(F(float(w)) for w in weights)
    segments = []
    for m in range(4):
        for j, count in enumerate([1, 2, 2, 2, 2, 1]):
            segments.append((F(float(values[m, j])), F(float(values[m, j+1])),
                             F(float(weights[m])) / total * F(count, 10)))
    events = sorted({v for a, b, _ in segments for v in [a, b]})
    accumulated = F(0); half = F(1, 2)
    for at, x in enumerate(events):
        accumulated += sum(p for a, b, p in segments if a == b == x)
        if accumulated >= half: return float(x)
        if at == len(events)-1: break
        nxt = events[at+1]
        density = sum(p/(b-a) for a, b, p in segments if a <= x and b >= nxt and b > a)
        if density and accumulated + density*(nxt-x) >= half:
            return float(x+(half-accumulated)/density)
        accumulated += density*(nxt-x)
    raise AssertionError('Synthetic oracle did not reach a median')


def selfcheck():
    from experiments import v10_fan_conditional_math as old_math
    rng = np.random.default_rng(20261020)
    n = 64; pc, ph = rng.random(n), rng.random(n)
    pc[:8] = [0., 1., 0., 1., .5, .5, 1., 1.]
    ph[:8] = [0., 0., 1., 1., .5, .5, 1., 1.]
    qc, qh = rng.uniform(-20., 80., (n, 3)), rng.uniform(-20., 80., (n, 3))
    qc[4:8] = [[0, 0, 0], [0, 1, 2], [0, 0, 3], [0, 0, 0]]
    qh[4:8] = [[0, 0, 0], [0, 0, 0], [0, 2, 3], [0, 0, 0]]
    w = math.mode_weights(pc, qc, ph, qh)
    parts = old_math.segments(pc, qc, ph, qh, np.zeros(n, int), np.zeros(n, int))
    position = parts['table'] % 25
    mode = np.where(position < 15, position//5+1, 0)
    expected = np.column_stack([np.bincount(parts['row'], weights=parts['weight']*(mode == m), minlength=n) for m in range(4)])
    np.testing.assert_allclose(w, expected, atol=2e-15, rtol=0)
    raw = np.round(rng.uniform(-4., 4., (n, 4, 5))*4.)/4.
    raw[::5] = 0.; raw[1, 0] = -6.; raw[1, 1] = 6.
    result = math.median(raw, w, -5., 5., batch_size=7)
    oracle = np.array([scalar_inverse(raw[i], w[i], -5., 5.) for i in range(n)])
    np.testing.assert_allclose(result, oracle, atol=2e-12, rtol=0)
    rowwise = np.concatenate([math.median(raw[i:i+1], w[i:i+1], -5., 5.) for i in range(n)])
    np.testing.assert_array_equal(rowwise, result)
    # Two separated atom-heavy conditionals: the mixture median is 10,
    # whereas their weighted conditional medians would be 7.5.
    two = np.zeros((1, 4, 5)); two[0, 1] = 10.
    two_w = np.array([[.25, .75, 0., 0.]])
    np.testing.assert_array_equal(math.median(two, two_w, 0., 10.), [10.])
    np.testing.assert_array_equal(math.median(np.zeros((1, 4, 5)), two_w, 0., 0.), [0.])
    # Symmetric atom-heavy modes still have uniform tails bridging the bounds.
    plateau = np.zeros((1, 4, 5)); plateau[0, 1] = 10.
    plateau_w = np.array([[.5, .5, 0., 0.]])
    np.testing.assert_allclose(math.median(plateau, plateau_w, 0., 10.), [5.], atol=1e-14, rtol=0)
    data = pd.DataFrame({'id': [1, 2, 3, 4], 'indoor_temperature': [72., 73., np.nan, 75.],
                         'cooling_energy': [0., 2., 1., 0.], 'heating_energy': [0., 0., 0., 1.]})
    scope = np.array([True, True, True, False])
    a, modes = cohort(data, scope)
    poison = data.copy(); poison.loc[~scope, ['indoor_temperature', 'cooling_energy', 'heating_energy']] = -999.
    b, modes_b = cohort(poison, scope)
    pd.testing.assert_frame_equal(a, b); np.testing.assert_array_equal(modes, modes_b)
    assert len(a) == 2 and modes.tolist() == [0, 1]
    return {'passed': True, 'synthetic_only': True, 'mode_cases': n,
            'counter_rank_full_segment_mass_max_error': float(np.abs(w-expected).max()),
            'rational_scalar_CDF_inverse_cases': n, 'median_max_error': float(np.abs(result-oracle).max()),
            'rowwise_batch_exact': True, 'degenerate_and_flat_quantile_atoms': True,
            'mixture_not_weighted_conditional_medians': True,
            'symmetric_atom_heavy_modes_and_degenerate_bounds': True, 'held_label_poison_invariance': True}


def prepare():
    assert not (OUT/'plan.json').exists()
    review = read(OUT/'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__) and review['math_sha256'] == sha(math.__file__)
    spec = read(RECIPE)['components'][original.KEY]
    assert len(spec['features']) == 141 and spec['rounds'] == 1800 and spec['anchor'] == 'thermal'
    inventory = read(INPUTS)['folds']
    energy = {}
    files = [Path(__file__), Path(math.__file__), Path(original.__file__), RECIPE, INPUTS,
             OUT/'prefit_source_review.json', ROOT/'train_hvac.py', ROOT/'experiments/feature_search.py',
             ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',
             ROOT/'experiments/v10_fan_conditional_math.py',
             ROOT/'experiments/results/optimization_v10/indoor_hvac_mode_feasibility/description.json']
    files += [CACHE/n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS:
        control = original.controls(fold)
        files += [ROOT/control[n] for n in ['ids', 'old_component', 'old_model', 'old_metadata', 'baseline', 'baseline_ids', 'available', 'local_ids']]
        energy[fold] = {}
        for target in ['cooling', 'heating']:
            entry = inventory[fold][target]
            assert entry['available'] and entry['same_raw_csv_validation_ids']
            energy[fold][target] = entry['files']
            for item in entry['files'].values():
                path = ROOT/item['path']; assert sha(path) == item['sha256']; files.append(path)
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
            'hypothesis': 'Model the indoor residual distribution conditional on a training-only measured HVAC mode, then integrate mode uncertainty from frozen C/H prediction curves at query time. This tests privileged conditional distribution factorization, not adding in-sample or OOF classifier outputs to a point model.',
            'features': spec['features']+[MODE], 'categorical_features': spec['categorical_features']+[MODE],
            'mode_codes': {'0': 'idle', '1': 'cooling only', '2': 'heating only', '3': 'both'},
            'mode_category_contract': 'One shared head per quantile with mode categorical0..3; never fit separate sparse mode heads. All4 integer codes are queried even if a fit mode is absent; the native model then uses its categorical fallback. No held-label support repair.',
            'original_spec': spec, 'alphas': ALPHAS, 'rounds': 1800,
            'training': 'Strict prior-month rows jointly finite in indoor_temperature,cooling_energy,heating_energy. True C/H>0 is a fit-only categorical covariate. Labels are indoorT minus original thermal72/gain10 anchor, midpoint/72 fallback. Same original141 causal features and parameters except objectivequantile,alphafixed,num_threads3. Five1800round shared heads,noevalset/earlystop/search.',
            'cohort_limit': 'Conditional heads use joint finiteT/C/H instead of the original thermal head all-finiteT cohort. The candidate tests this complete factorization and cohort together; it is not an isolated causal mode-feature effect.',
            'query': 'For every supplied covariate row predict5conditional residual quantiles for each of4fixed mode codes. Original raw C/H p and lower3q arrays only: original sorted clipped0..60 quantile curves with endpoints0,60, effective zero mass including flat-zero positive knots, counterrank joint mode masses. No held T/C/H or fan values enter query prediction.',
            'conditional_CDF': 'Sort5rawquantiles ascending and clip to actual outer-fit joint-cohort residual min/max. Quantile levels[0,.1,.3,.5,.7,.9,1], endpoints equal those same two fit-only extrema for every mode. Linear quantile segments induce uniform components; flat segments are atoms. Compute sum_mode(weight*CDF) and its lower generalized median over all unionknots with exact piecewise linear interpolation. Never average conditional medians.',
            'final': 'baseline+.75*.75*(1-.1*localAvailable)*(newMarginalizedThermal-oldThermal), where newThermal=original query anchor+mixtureResidualMedian. No clipping/rounding/bias/weight/gate changes; other3targetoutputs and fan marginal inputs remain unchanged.',
            'folds': FOLDS, 'energy_sources': energy,
            'gates': {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .4},
            'failure_policy': 'April worsening stopsSeptember. A failed development gate stops this fixed branch; no mode merging, probabilities, endpoint,quantile,head,round or weight rescue. Devpass requires separately frozen winter/forward/Q1 confirmation before any fullfit/CSV.',
            'limitations': 'Modes are correlated responses to temperature, not causal effects. Correct predicted C/H marginals or counterrank dependence is not guaranteed; rarebothmode transfer and no cold support remain risks. Existing C/H legacy per-head fit manifest limitations and original indoor development-versus-production constituent budgets remain declared. Repeatedmonths are adaptive checks, not pristine holdouts.',
            'selfcheck': selfcheck(), 'production_eligible': False,
            'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
            'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT/'plan.json', plan); print('MODE_INDOOR_FROZEN', sha(OUT/'plan.json'), flush=True)


def query_all_modes(model, x, features):
    outputs = []
    for mode in range(4):
        z = x.copy(); z[MODE] = np.int8(mode)
        assert list(z) == features
        outputs.append(model.predict(z, num_threads=3))
    return np.column_stack(outputs)


def run(fold, replay=False):
    assert 'torch' not in sys.modules
    plan = read(OUT/'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT/p) == h, p
    if fold == 'september':
        assert read(OUT/'april/metrics.json')['indoor_delta'] <= 0
        assert read(OUT/'april/replay.json')['passed'] and read(OUT/'independent_april_audit.json')['passed']
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **kw): raise AssertionError('LightGBM training forbidden on replay')
        lgb.train = forbidden
    raw = pd.read_pickle(CACHE/'train.pkl')
    parts = [pd.read_pickle(CACHE/n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(z.index.equals(raw.index) for z in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['original_spec']['features']]
    prefix, vm = raw.timestamp.dt.month.lt(FOLDS[fold]), raw.timestamp.dt.month.eq(FOLDS[fold])
    fit, fit_mode = cohort(raw, prefix)
    ids, fit_ids = raw.loc[vm, 'id'].to_numpy(), fit.id.to_numpy()
    assert set(ids).isdisjoint(fit_ids) and raw.loc[prefix, 'timestamp'].max() < raw.loc[vm, 'timestamp'].min()
    xf, xv = x.loc[fit.index].copy(), x.loc[vm].copy()
    af, av = original.anchor(xf), original.anchor(xv)
    residual = fit.indoor_temperature.to_numpy()-af
    assert np.isfinite(residual).all()
    lower, upper = float(residual.min()), float(residual.max())
    xf[MODE] = fit_mode
    query_hashes = {}
    for mode in range(4):
        z = xv.copy(); z[MODE] = np.int8(mode)
        query_hashes[str(mode)] = ah(z.to_numpy())
    del z
    paths = {k: ROOT/v for k, v in original.controls(fold).items()}
    for k in ['ids', 'baseline_ids', 'local_ids']: np.testing.assert_array_equal(ids, np.load(paths[k]))
    old = np.load(paths['old_component']); baseline = np.load(paths['baseline'])[:, 0].astype(float)
    available = np.load(paths['available'])[:, 0]
    coefficient = .75*.75*(1-.1*available)
    control = lgb.Booster(model_file=str(paths['old_model']))
    assert control.feature_name() == plan['original_spec']['features'] and control.num_trees() == 1800
    np.testing.assert_array_equal(control.predict(xv, num_threads=3)+av, old)
    del control
    energy = {}
    for target, entries in plan['energy_sources'][fold].items():
        np.testing.assert_array_equal(ids, np.load(ROOT/entries['ids']['path']))
        energy[target] = [np.load(ROOT/entries[k]['path']) for k in ['p', 'q']]
    weights = math.mode_weights(*energy['cooling'], *energy['heating'])
    assert weights.shape == (len(ids), 4)
    d = OUT/fold; d.mkdir(parents=True, exist_ok=True)
    shared = {'plan_sha256': sha(OUT/'plan.json'), 'fold': fold, 'fit_ids_sha256': ah(fit_ids), 'query_ids_sha256': ah(ids),
              'fit_modes_sha256': ah(fit_mode), 'fit_mode_counts': np.bincount(fit_mode, minlength=4).tolist(),
              'fit_labels_sha256': ah(residual), 'fit_design_sha256': ah(xf.to_numpy()),
              'query_design_sha256_by_mode': query_hashes, 'query_original_anchor_sha256': ah(av),
              'residual_bounds': [lower, upper], 'predicted_mode_weights_sha256': ah(weights),
              'old_component_sha256': ah(old), 'baseline_sha256': ah(baseline),
              'coefficient_sha256': ah(coefficient), 'features': plan['features'],
              'categorical_features': plan['categorical_features'], 'rounds': 1800}
    all_quantiles = []
    for alpha in ALPHAS:
        params = dict(plan['original_spec']['parameters'], objective='quantile', metric='quantile', alpha=alpha, num_threads=3)
        contract = dict(shared, alpha=alpha, parameters=params)
        path, metadata = d/f'q{alpha}.txt', d/f'q{alpha}_manifest.json'
        if not replay:
            assert not path.exists() and not metadata.exists()
            start = time.monotonic()
            model = lgb.train(params, lgb.Dataset(xf, label=residual, categorical_feature=plan['categorical_features']), num_boost_round=1800)
            assert model.num_trees() == 1800 and model.feature_name() == plan['features']
            first = query_all_modes(model, xv, plan['features'])
            model.save_model(str(path))
            save(metadata, {'contract': contract, 'model_sha256': sha(path),
                            'first_prediction_sha256': ah(first), 'seconds': time.monotonic()-start})
            del model
        meta = read(metadata); assert meta['contract'] == contract and meta['model_sha256'] == sha(path)
        model = lgb.Booster(model_file=str(path))
        assert model.num_trees() == 1800 and model.feature_name() == plan['features']
        prediction = query_all_modes(model, xv, plan['features'])
        assert ah(prediction) == meta['first_prediction_sha256']
        all_quantiles.append(prediction)
        print(fold, 'head', alpha, 'native_reload_exact', flush=True)
        del model; gc.collect()
    quantiles = np.stack(all_quantiles, axis=2)
    median = math.median(quantiles, weights, lower, upper)
    new = av+median
    candidate = baseline+coefficient*(new-old)
    assert np.isfinite(candidate).all()
    values = {'fit_ids': fit_ids, 'ids': ids, 'fit_modes': fit_mode, 'residual_labels': residual,
              'query_anchor': av, 'old_component': old, 'baseline': baseline, 'coefficient': coefficient,
              'mode_weights': weights, 'conditional_quantiles': quantiles,
              'mixture_residual_median': median, 'new_component': new, 'candidate': candidate}
    for name, value in values.items(): array(d/f'{name}.npy', value, replay)
    save(d/'contract.json', shared)
    # Query labels are read only after prediction arrays and contracts exist.
    truth = raw.loc[vm, 'indoor_temperature'].to_numpy(float); finite = np.isfinite(truth)
    a, b = [float(np.abs(truth[finite]-v[finite]).mean()) for v in [baseline, candidate]]
    metric = {'baseline_indoor_mae': a, 'candidate_indoor_mae': b, 'indoor_delta': b-a,
              'weighted_delta': .4*(b-a), 'observed_rows': int(finite.sum())}
    save(d/'metrics.json', metric)
    if replay: save(d/'replay.json', {'passed': True, 'lightgbm_train_forbidden': True, 'all_saved_arrays_metrics_exact': True})
    if b > a or fold == 'september':
        deltas = {f: read(OUT/f/'metrics.json')['indoor_delta'] for f in FOLDS if (OUT/f/'metrics.json').exists()}
        mean = .4*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
                                  'deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(metric), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    parser.add_argument('--fold', choices=FOLDS, default='april')
    args = parser.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2, allow_nan=False))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
