"""Fixed supplied-covariate domain weighting of heating occurrence training.

One transductive candidate: query covariates, never query targets, set a coarse
density ratio. No cold/Q1 implementation or production is authorized by dev.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import re
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '3')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_oof_sigmoid as old
from experiments import v10_heating_warm_oof as warm

OUT = old.BASE / 'heating_domain_weighted'
CACHE = ROOT / 'experiments/cache'
CSV = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
COVARIATES = ['Outdoor_Temperature', 'Indoor_HeatSetpoint']
TEMP_EDGES = np.arange(-20., 121., 10.)
GAP_EDGES = np.arange(-60., 61., 10.)
FINITE_CELLS = (len(TEMP_EDGES) + 1) * (len(GAP_EDGES) + 1)
CELLS = FINITE_CELLS + 1
PSEUDO, MIN_RATIO, MAX_RATIO, ROUNDS = 1., .25, 4., 580
FOLDS = {'april': 4, 'september': 9}
MODELS = {'april': ROOT / 'experiments/results/hurdle/thermal_noannual/models/april/heating_energy_classifier.txt',
          'september': ROOT / 'experiments/results/optimization_v9/heating_normalized/september/models/shared_classifier.txt'}
sha, ah, read, save = old.sha, old.ah, old.read, old.save


def bin_index(covariates):
    assert list(covariates) == COVARIATES
    t, heat = [covariates[c].to_numpy(dtype=np.float64) for c in COVARIATES]
    assert not np.isinf(t).any() and not np.isinf(heat).any()
    # Float64 subtraction of the supplied values; neither feature cache nor
    # target/indoor-temperature observations enter this density estimator.
    gap = heat - t
    index = np.searchsorted(TEMP_EDGES, t, side='right') * (len(GAP_EDGES) + 1)
    index += np.searchsorted(GAP_EDGES, gap, side='right')
    index[~np.isfinite(t) | ~np.isfinite(heat)] = FINITE_CELLS
    assert ((index >= 0) & (index < CELLS)).all()
    return index.astype(np.int32)


def domain_weights(fit_covariates, query_covariates):
    assert len(fit_covariates) and len(query_covariates)
    fi, qi = bin_index(fit_covariates), bin_index(query_covariates)
    fn = np.bincount(fi, minlength=CELLS).astype(np.int64)
    qn = np.bincount(qi, minlength=CELLS).astype(np.int64)
    fp = (fn + PSEUDO) / (len(fi) + PSEUDO * CELLS)
    qp = (qn + PSEUDO) / (len(qi) + PSEUDO * CELLS)
    ratio = qp / fp
    clipped = np.clip(ratio, MIN_RATIO, MAX_RATIO)
    weight = clipped[fi]; divisor = float(weight.mean()); weight = weight / divisor
    assert np.isfinite(weight).all() and (weight > 0).all()
    np.testing.assert_allclose(weight.mean(), 1., rtol=2e-14, atol=0)
    return {'fit_bins': fi, 'query_bins': qi, 'fit_counts': fn, 'query_counts': qn,
        'fit_density': fp, 'query_density': qp, 'raw_ratio': ratio,
        'clipped_ratio': clipped, 'fit_weights': weight}, divisor


def selfcheck():
    t = np.array([-1e4, -20, -10, 0, 10, 120, 1e4, np.nan, 30., 10.])
    h = np.array([-1e4, -80, -60, 0, 20, 180, 1e4, 60., np.nan, 10.])
    fit = pd.DataFrame(dict(zip(COVARIATES, [t, h])))
    b = bin_index(fit)
    assert b[0] == 7 and b[1] == 15 and b[5] == 223 and b[6] == 217
    assert b[7] == b[8] == FINITE_CELLS
    same, divisor = domain_weights(fit, fit)
    np.testing.assert_array_equal(same['fit_weights'], np.ones(len(fit)))
    assert divisor == 1 and CELLS == 225
    query = pd.concat([fit.iloc[[0, 6]], fit.iloc[[7]]] * 19, ignore_index=True)
    result, divisor = domain_weights(fit, query)
    shuffled, reverse_divisor = domain_weights(fit.iloc[::-1], query.iloc[::-1])
    np.testing.assert_allclose(shuffled['fit_weights'][::-1], result['fit_weights'], atol=2e-15, rtol=0)
    np.testing.assert_allclose(reverse_divisor, divisor, atol=2e-15, rtol=0)
    for row, cell in enumerate(result['fit_bins']):
        scalar = ((result['query_counts'][cell] + 1) / (len(query) + CELLS)) / ((result['fit_counts'][cell] + 1) / (len(fit) + CELLS))
        np.testing.assert_allclose(result['fit_weights'][row], min(max(scalar, .25), 4) / divisor, rtol=1e-15)
    for mode in ['all_missing', 'single_cell']:
        frame = pd.DataFrame({COVARIATES[0]: [np.nan if mode == 'all_missing' else -1000.] * 3,
                              COVARIATES[1]: [60.] * 3})
        z, _ = domain_weights(frame, frame)
        np.testing.assert_array_equal(z['fit_weights'], np.ones(3))
    before = domain_weights(fit, query)[0]
    poison = query.assign(heating_energy=np.linspace(-1e10, 1e10, len(query)))
    after = domain_weights(fit, poison[COVARIATES])[0]
    for name in before: np.testing.assert_array_equal(before[name], after[name])
    return {'passed': True, 'synthetic_only_no_project_data': True, 'fixed225_bins_boundary_and_missing_bucket': True,
        'equal_domains_exact_unit_weights': True, 'scalar_Laplace_ratio_clip_and_mean_normalization': True,
        'permutation_invariance_with_float_tolerance': True, 'missing_and_extreme_inputs_finite': True,
        'query_target_poison_cannot_enter_covariate_interface': True}


def design(x):
    return {'features': list(x), 'dtypes': [str(x[c].dtype) for c in x], 'rows': len(x), 'sha256': ah(x.to_numpy())}


def native_proof():
    spec = warm.recipe(); proof = {}
    for fold, path in MODELS.items():
        text = path.read_text(); par = dict(re.findall(r'^\[([^:]+): (.*)\]$', text, re.M))
        for k, v in spec['parameters'].items(): assert (par[k] == v if isinstance(v, str) else float(par[k]) == float(v)), (fold, k)
        # April's historical early-stopped model contains580 actual trees but
        # retains its original1000-round request in the native parameter block.
        # The new weighted model requests exactly580; compare the actual control
        # ensemble, rather than misreporting the legacy requested iteration cap.
        actual = len(re.findall(r'^Tree=\d+$', text, re.M))
        assert actual == ROUNDS and int(par['num_iterations']) >= actual
        assert re.search(r'^feature_names=(.*)$', text, re.M).group(1).split() == spec['features']
        assert par['categorical_feature'] == ','.join(str(spec['features'].index(c)) for c in spec['categorical_features'])
        proof[fold] = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
            'actual_trees': actual, 'legacy_requested_num_iterations': int(par['num_iterations']),
            'features_categories_parameters_actual_rounds_match_original139_heating_recipe': True}
    return proof


def verify():
    assert 'torch' not in sys.modules
    plan = read(OUT / 'plan.json')
    assert plan['spec'] == warm.recipe() and plan['rounds'] == ROUNDS
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']}
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h, p
    return plan


def prepare():
    assert not (OUT / 'plan.json').exists() and not list(OUT.glob('*/model.txt'))
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    files = [Path(__file__), Path(old.__file__), Path(warm.__file__), warm.RECIPE, CSV,
        OUT / 'prefit_source_review.json', ROOT / 'train_hvac.py', ROOT / 'experiments/feature_search.py',
        ROOT / 'experiments/v9_heating_normalized.py', ROOT / 'experiments/error_analysis.py',
        ROOT / 'experiments/results/error_analysis/README.md']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS: files += [*old.paths(fold).values(), MODELS[fold]]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Reallocate finite-capacity heating occurrence training toward supplied query climate/heat-demand covariates using one fixed coarse density ratio.',
        'novelty_limit': 'Earlier error_analysis climate_reweighted_proxy reweighted reported validation weather errors, not model training. No matching native classifier importance-weight experiment found.',
        'transductive': True, 'query_interface': COVARIATES,
        'bins': {'temperature_internal_edges': TEMP_EDGES.tolist(), 'signed_heat_gap_internal_edges': GAP_EDGES.tolist(),
            'interval_rule': 'left closed,right open; finite edges plus open outside bins; Float64 heat−outdoor; any missing input assigned one extra bucket',
            'finite_cells': FINITE_CELLS, 'missing_bucket': FINITE_CELLS, 'total_cells': CELLS},
        'density': 'For each225cell,(count+1)/(domain_rows+225). Fit domain = finite-H-label outer-fit rows; query domain = ALL supplied query rows, with no label/finite-query-target filter.',
        'weight': 'Pquery/Pfit per cell; clip ratio to[.25,4], lookup fit rows, then divide by their mean. Final normalized weights need not themselves lie in[.25,4]. No class balancing.',
        'pseudo': PSEUDO, 'ratio_clip': [MIN_RATIO, MAX_RATIO], 'mean_normalize_fit_weights': True,
        'spec': warm.recipe(), 'rounds': ROUNDS, 'folds': FOLDS, 'native_control_proof': native_proof(),
        'control_replay_required_before_fit': 'Load original classifier with same139features and parameters/580trees; query probabilities must exactly match saved baseline before weighted training.',
        'fit_scope': 'Strict prior-month finite heating labels, binary target>0; finite-label presence selects fitted source covariate population, never target magnitude/class for density weights.',
        'prediction': 'Full weighted classifier probability replaces only final heating occurrence p. Original raw q.1/q.3/q.5 and nonnegative sort/hurdle median/cap60/nearest.25 unchanged. No probability blend; fan H inputs and other targets immutable.',
        'development_gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'April worsening stopsSeptember. No bin/pseudo/clip/blend/cap rescue. Development pass requires new seasonal source/plan review, not production.',
        'confirmation_required': {'winter_delta_le': 0., 'forward_improved_ge': 3, 'forward_mean_weighted_lt': 0., 'each_forward_delta_le': .01,
            'Q1_overall_delta_lt': 0., 'each_Q1_month_delta_le': .01, 'February_exact': True},
        'winter_Q1_required_policy': 'Winter fitAprSep, ratio uses only the fixed February query cohort IDs/covariates. Freeze that histogram/weights/model. Q1 uses this same winter model with original winter quantiles; no Q1 histogram/reweight/refit, February predictions exactly identical.',
        'limitations': 'Query supplied covariates are used transductively. Coarse density weights do not fix p(Y|X) changes, household mix confounding or missing cold-regime support. Labels absent in source cannot be created by weighting. Repeated months are adaptive development, not untouched holdouts.',
        'runtime': '3CPUthreads,580fixedrounds,noearlystop/noevalset,save-reload bitwise probabilities,replay forbids lgb.train.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'lightgbm']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('DOMAIN_FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    plan = verify()
    import lightgbm as lgb
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Classifier training forbidden in replay')
        lgb.train = forbidden
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['heating_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed'] and read(OUT / 'independent_april_audit.json')['passed']
    raw, x = warm.load_features()
    fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', *COVARIATES, 'heating_energy']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp', *COVARIATES]].reset_index(drop=True)
    assert fit.timestamp.max() < query.timestamp.min() and set(fit.id).isdisjoint(query.id)
    observed = np.isfinite(fit.heating_energy.to_numpy(float)); fit_observed = fit.loc[observed].reset_index(drop=True)
    y = fit_observed.heating_energy.gt(0).to_numpy(np.int8); fi = fit_observed.id.to_numpy(); vi = query.id.to_numpy()
    assert len(np.unique(y)) == 2
    xx = x.loc[fm].reset_index(drop=True).loc[observed].reset_index(drop=True); xv = x.loc[vm].reset_index(drop=True)
    ratios, divisor = domain_weights(fit_observed[COVARIATES], query[COVARIATES]); weights = ratios['fit_weights']
    src = old.paths(fold); np.testing.assert_array_equal(np.load(src['ids']), vi)
    p = old.valid_probability(np.load(src['p'])); q = np.load(src['q']); baseline = old.final(p, q)
    np.testing.assert_array_equal(baseline, np.load(src['baseline']))
    old_manifest = read(src['manifest'])
    assert old_manifest['fit_ids_sha256'] == ah(fit.id.to_numpy()) and old_manifest['fit_labels_sha256'] == ah(fit.heating_energy.to_numpy())
    assert old_manifest['observed_fit_rows'] == len(fi)
    control = lgb.Booster(model_file=str(MODELS[fold]))
    assert control.num_trees() == control.current_iteration() == ROUNDS and control.feature_name() == plan['spec']['features']
    np.testing.assert_array_equal(control.predict(xv, num_threads=3), p)
    del control
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fold': fold, 'fit_months': list(range(1, FOLDS[fold])),
        'fit_ids_sha256': ah(fi), 'fit_binary_labels_sha256': ah(y), 'fit_raw_heating_sha256': ah(fit_observed.heating_energy.to_numpy()),
        'fit_covariates_sha256': ah(fit_observed[COVARIATES].to_numpy()), 'query_covariates_sha256': ah(query[COVARIATES].to_numpy()),
        'weight_array_sha256': {k: ah(v) for k, v in ratios.items()}, 'normalization_divisor': divisor,
        'fit_design': design(xx), 'query_design': design(xv), 'query_ids_sha256': ah(vi),
        'original_p_sha256': ah(p), 'original_q_sha256': ah(q), 'baseline_sha256': ah(baseline),
        'control_model_sha256': sha(MODELS[fold]), 'control_probability_replay_exact_before_fit': True,
        'parameters': plan['spec']['parameters'], 'categorical_features': plan['spec']['categorical_features'],
        'requested_rounds': ROUNDS, 'query_target_interface_used': False}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True); model_path, metadata = d / 'model.txt', d / 'manifest.json'
    if not replay:
        assert not model_path.exists() and not metadata.exists()
        start = time.monotonic()
        model = lgb.train(plan['spec']['parameters'], lgb.Dataset(xx, label=y, weight=weights,
            categorical_feature=plan['spec']['categorical_features']), num_boost_round=ROUNDS)
        assert model.current_iteration() == model.num_trees() == ROUNDS
        first = model.predict(xv, num_threads=3); model.save_model(str(model_path))
        save(metadata, {'contract': contract, 'model_sha256': sha(model_path), 'actual_trees': model.num_trees(),
            'first_probability_sha256': ah(first), 'seconds': time.monotonic() - start})
        del model
    meta = read(metadata); assert meta['contract'] == contract and sha(model_path) == meta['model_sha256']
    model = lgb.Booster(model_file=str(model_path))
    assert model.feature_name() == plan['spec']['features'] and model.current_iteration() == model.num_trees() == ROUNDS
    weighted = old.valid_probability(model.predict(xv, num_threads=3)); assert ah(weighted) == meta['first_probability_sha256']
    if not replay: np.testing.assert_array_equal(weighted, first)
    prediction = old.final(weighted, q)
    for name, value in {**ratios, 'fit_ids': fi, 'fit_binary_labels': y, 'ids': vi, 'original_probability': p,
        'original_quantiles': q, 'weighted_probability': weighted, 'baseline': baseline, 'candidate': prediction}.items():
        old.array(d / f'{name}.npy', value, replay)
    # Persist both models' probability evidence and all density inputs before
    # accessing the query heating labels for this fixed candidate score.
    truth = raw.loc[vm, 'heating_energy'].to_numpy(float); observed = np.isfinite(truth)
    a, b = [float(abs(truth[observed] - pred[observed]).mean()) for pred in [baseline, prediction]]
    result = {'observed_rows': int(observed.sum()), 'baseline_heating_mae': a, 'candidate_heating_mae': b,
        'heating_delta': b - a, 'weighted_delta': .2 * (b - a), 'changed': int((prediction != baseline).sum())}
    save(d / 'metrics.json', result)
    if replay: save(d / 'replay.json', {'passed': True, 'lightgbm_train_forbidden': True,
        'control_and_candidate_probabilities_all_arrays_metrics_exact': True, 'model_sha256': sha(model_path)})
    if b > a or fold == 'september':
        deltas = {f: read(OUT / f / 'metrics.json')['heating_delta'] for f in FOLDS if (OUT / f / 'metrics.json').exists()}
        mean = .2 * float(np.mean(list(deltas.values())))
        save(OUT / 'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
            'completed_heating_deltas': deltas, 'mean_equal_month_weighted_delta': mean,
            'confirmation_not_run': True, 'production_eligible': False})
    print(fold, json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); a = p.parse_args()
    if a.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif a.mode == 'prepare': prepare()
    else: run(a.fold, a.mode == 'replay')
