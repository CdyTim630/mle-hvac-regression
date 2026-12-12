"""One inner-time-trained prior strength in the otherwise unchanged S11 CDF."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_conditional_confidence as s11
from experiments import v11_fan_strength_math as math

OUT = ROOT/'experiments/results/optimization_v11/fan_learned_shrink'
FOLDS = {'april': 4, 'september': 9}
PARENT = s11.parent
sha, save, array, ah = s11.sha, s11.save, s11.array, s11.ahash


def read(path):
    return json.loads(Path(path).read_text())


def pack(path, values, replay):
    if replay:
        with np.load(path) as saved:
            assert set(saved.files) == set(values)
            for name, value in values.items(): np.testing.assert_array_equal(saved[name], value)
    else:
        assert not path.exists(); np.savez(path, **values)


def store(path, value, replay):
    if replay: assert path.exists(), path
    array(path, value)


def scope(raw, fold):
    # The temporal cut uses only all supplied outer-fit timestamps, before any
    # target column is selected or its missingness is examined.
    outer = raw.loc[raw.timestamp.dt.month.lt(FOLDS[fold]), PARENT.COVARIATES]
    times = np.sort(outer.timestamp.unique()); assert len(times) >= 2
    cut = times[(2*len(times))//3]
    fit = raw.loc[outer.index, PARENT.COVARIATES+PARENT.TARGETS].reset_index(drop=True)
    finite = np.isfinite(fit[PARENT.TARGETS].to_numpy(float)).all(axis=1)
    fit = fit.loc[finite].reset_index(drop=True)
    early, late = fit.timestamp.lt(cut), fit.timestamp.ge(cut)
    return fit, fit.loc[early].reset_index(drop=True), fit.loc[late].reset_index(drop=True), cut


def fit_counts(frame):
    return math.counts(frame.household_id.to_numpy(), PARENT.contexts(frame[PARENT.COVARIATES]),
                       *[frame[t].to_numpy() for t in PARENT.TARGETS])


def selfcheck():
    check = math.selfcheck()
    raw = pd.DataFrame({'id': np.arange(12), 'household_id': [1]*12, 'Schedule': ['Home']*12,
        'timestamp': pd.to_datetime(['2017-01-01', '2017-02-01', '2017-03-01', '2017-04-01']*3, utc=True),
        **{t: np.ones(12) for t in PARENT.TARGETS}})
    fit, early, late, cut = scope(raw, 'april')
    assert str(cut).startswith('2017-03-01') and early.timestamp.max() < late.timestamp.min()
    poison = raw.copy(); poison.loc[poison.timestamp.dt.month.eq(4), PARENT.TARGETS] = [np.nan, np.inf, -1e30]
    for a, b in zip(scope(raw, 'april')[:3], scope(poison, 'april')[:3]): pd.testing.assert_frame_equal(a, b)
    missing = raw.copy(); missing.loc[0, PARENT.TARGETS] = np.nan
    assert scope(missing, 'april')[3] == cut
    return {**check, 'covariate_time_cut_precedes_joint_label_filter': True,
            'strict_inner_time_order_and_outer_query_label_poison_invariance': True}


def prepare():
    assert not (OUT/'plan.json').exists() and not list(OUT.glob('*/metrics.json'))
    review = read(OUT/'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    assert review['math_source_sha256'] == sha(math.__file__)
    files = [Path(__file__), Path(math.__file__), Path(s11.__file__), Path(PARENT.__file__), Path(PARENT.math.__file__),
        OUT/'prefit_source_review.json', ROOT/'experiments/v9_distribution_pool.py',
        ROOT/'experiments/cache/train.pkl', ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    for fold in FOLDS:
        files += s11.paths(fold)
        files += [s11.OUT/fold/name for name in ['ids.npy', 'raw_candidate.npy', 'candidate.npy', 'query_support.npy', 'query_weight.npy']]
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Train one shared hierarchy shrink strength on an internal later-time conditional-category logloss, then refit the complete outer-fit histogram with that strength.',
        'initial_strength': math.INITIAL, 'strength_bounds': list(math.BOUNDS), 'minimum_joint_rows_each_inner_side': math.MIN_INNER_ROWS,
        'objective_floor_only': math.PROBABILITY_FLOOR, 'optimizer': 'L-BFGS-B on log(s), analytic gradient, startlog128',
        'optimizer_options': math.OPT_OPTIONS, 'KKT_tolerance': math.KKT_TOLERANCE,
        'inner_cut': 'Sort unique timestamps from all supplied outer-fit covariates; cut at index floor(2*N/3). Strictly earlier timestamps innerfit, remaining innerheld. Joint finite C/H/F filtering follows the cut definition.',
        'inner_target': 'True fit-only C/H runtime mode/bin and244fan atom/residual category. Mean−log(max(p,1e−12)); floor is objective-only, never added to finalPMF.',
        'strength_scope': 'One shared s replaces128 at all active globalmode/globalbin/HHmode/HHbin and idle context/HH/context levels. Global empirical pooled priors and fallback semantics unchanged.',
        'fallback': '128 when either side has fewer672jointrows, held has fewer2categories, optimizer/KKT fails, or logloss does not improve initial by more1e−10. Flat logloss/zero gradient stays128.',
        'unchanged': 'All S11 C/H probability/quantile arrays, S10 CDF and fan heads, antirank integration, w=.5n/(n+672), median/atoms, quarter rounding, other3targets.',
        'folds': FOLDS, 'gates': {'each_fan_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'April worsening stopsSeptember; no strength grid, alternative objective, per-mode strengths or blend rescue. Devpass requires separate seasonal confirmation.',
        'limitations': 'Conditional-category logloss is not fanMAE. Single local optimizer is not a global guarantee; internal later-time season may differ from outerquery. Shareds couples all hierarchy levels/modes. Repeateddevmonths adaptive.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'scipy']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT/'plan.json', plan); print('SHRINK_FROZEN', sha(OUT/'plan.json'), flush=True)


def run(fold, replay=False):
    assert not any(n in sys.modules for n in ['lightgbm', 'torch', 'catboost', 'xgboost'])
    plan = read(OUT/'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'scipy']}
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT/name) == digest, name
    if fold == 'september':
        assert read(OUT/'april/metrics.json')['fan_delta'] <= 0 and read(OUT/'april/replay.json')['passed']
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Strength selection forbidden on replay')
        math.select_strength = forbidden
    raw = pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    fit, early, late, cut = scope(raw, fold)
    assert len(fit)
    if len(early) and len(late): assert early.timestamp.max() < late.timestamp.min()
    inner = fit_counts(early) if len(early) else None
    outer = fit_counts(fit)
    if inner is not None:
        held_table, held_cat = math.held_indices(inner['households'], late.household_id.to_numpy(),
            PARENT.contexts(late[PARENT.COVARIATES]), *[late[t].to_numpy() for t in PARENT.TARGETS])
    else:
        held_table = np.full(len(late), -1, dtype=np.int64)
        held_cat = PARENT.math.label_categories(*[late[t].to_numpy() for t in PARENT.TARGETS])[2]
    contract = {'plan_sha256': sha(OUT/'plan.json'), 'fold': fold, 'inner_time_cut': str(cut),
        'fit_ids_sha256': ah(fit.id.to_numpy()), 'fit_C_H_F_sha256': ah(fit[PARENT.TARGETS].to_numpy()),
        'early_ids_sha256': ah(early.id.to_numpy()), 'early_C_H_F_sha256': ah(early[PARENT.TARGETS].to_numpy()),
        'late_ids_sha256': ah(late.id.to_numpy()), 'late_C_H_F_sha256': ah(late[PARENT.TARGETS].to_numpy()),
        'held_table_sha256': ah(held_table), 'held_category_sha256': ah(held_cat)}
    d = OUT/fold; d.mkdir(parents=True, exist_ok=True)
    if not replay:
        strength, selection = math.select_strength(inner, held_table, held_cat, len(early))
        save(d/'strength.json', {'contract': contract, 'strength': strength, 'selection': selection})
    selected = read(d/'strength.json'); assert selected['contract'] == contract
    strength = selected['strength']; assert 1 <= strength <= 4096
    if selected['selection']['fallback']: assert strength == 128.
    else:
        loss, grad = math.objective([np.log(strength)], inner, held_table, held_cat)
        np.testing.assert_allclose(loss, selected['selection']['optimizer_inner_logloss'], rtol=0, atol=1e-14)
        assert loss < math.objective([np.log(128.)], inner, held_table, held_cat)[0]-1e-10
        pg = 0. if (strength == 1. and grad[0] > 0) or (strength == 4096. and grad[0] < 0) else abs(float(grad[0]))
        assert pg <= math.KKT_TOLERANCE
        np.testing.assert_allclose(pg, selected['selection']['projected_gradient_inf'], rtol=0, atol=1e-13)
    if inner is not None:
        inner128, _ = math.tables_from_counts(inner, 128.); inner_new, _ = math.tables_from_counts(inner, strength)
    else:
        inner128 = inner_new = {'households': np.array([], dtype=np.int64), 'pmf': np.empty((0, 244))}
        inner = {'empty_inner_fit_no_table_fitted': np.array([True])}
    original, _ = math.tables_from_counts(outer, 128.); model, _ = math.tables_from_counts(outer, strength)
    with np.load(PARENT.OUT/fold/'tables.npz') as old:
        for k in ['households', 'pmf']: np.testing.assert_array_equal(original[k], old[k])
    for name, values in [('inner_counts', inner), ('outer_counts', outer), ('inner128', inner128), ('inner_selected', inner_new), ('tables', model)]:
        pack(d/f'{name}.npz', values, replay)
    for name, values in [('fit_ids', fit.id.to_numpy()), ('early_ids', early.id.to_numpy()), ('late_ids', late.id.to_numpy()),
                          ('held_table', held_table), ('held_category', held_cat)]: store(d/f'{name}.npy', values, replay)
    with np.load(d/'tables.npz') as z: model = {k: z[k] for k in z.files}
    cov = raw.loc[raw.timestamp.dt.month.eq(FOLDS[fold]), PARENT.COVARIATES].reset_index(drop=True)
    ids = cov.id.to_numpy(); source = PARENT.OUT/fold
    for p in [source/'ids.npy', s11.OUT/fold/'ids.npy']: np.testing.assert_array_equal(ids, np.load(p))
    _, support, weight = s11.support_weights(fit, cov)
    np.testing.assert_array_equal(support, np.load(s11.OUT/fold/'query_support.npy'))
    np.testing.assert_array_equal(weight, np.load(s11.OUT/fold/'query_weight.npy'))
    energy = {t: tuple(np.load(source/f'{t}_{s}.npy') for s in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(p) for k, p in PARENT.fan_sources()[fold].items()}
    fan['p'] = np.load(s11.parity_dir(fold)/'probability.npy')
    baseline = np.load(s11.OUT/fold/'candidate.npy')
    candidate_raw, segments = s11.predict(cov, energy, fan, model, weight)
    candidate = np.rint(candidate_raw*4)/4
    if strength == 128.:
        np.testing.assert_array_equal(candidate_raw, np.load(s11.OUT/fold/'raw_candidate.npy'))
        np.testing.assert_array_equal(candidate, baseline)
    for name, values in [('ids', ids), ('support', support), ('weight', weight), ('raw_candidate', candidate_raw), ('candidate', candidate), ('baseline', baseline)]:
        store(d/f'{name}.npy', values, replay)
    save(d/'segments.json', segments)
    save(d/'manifest.json', {'contract': contract, 'strength': strength,
        'tables_sha256': sha(d/'tables.npz'), 'inner_counts_sha256': sha(d/'inner_counts.npz'),
        'inner_selected_sha256': sha(d/'inner_selected.npz'), 'outer128_exact_original_tables': True,
        'all_predictions_saved_before_query_labels': True})
    truth = raw.loc[raw.timestamp.dt.month.eq(FOLDS[fold]), 'fan_energy'].to_numpy(float)
    valid = np.isfinite(truth); a, b = [float(abs(truth[valid]-v[valid]).mean()) for v in [baseline, candidate]]
    metrics = {'baseline_fan_mae': a, 'candidate_fan_mae': b, 'fan_delta': b-a, 'weighted_delta': .2*(b-a),
               'observed_rows': int(valid.sum()), 'selected_strength': strength}
    save(d/'metrics.json', metrics)
    if replay: save(d/'replay.json', {'passed': True, 'strength_selection_forbidden': True, 'frozen_strength_all_arrays_PMF_predictions_metrics_exact': True})
    if b > a or fold == 'september':
        deltas = {f: read(OUT/f/'metrics.json')['fan_delta'] for f in FOLDS if (OUT/f/'metrics.json').exists()}
        mean = .2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
            'fan_deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
