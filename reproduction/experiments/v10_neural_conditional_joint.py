"""One adaptive .25 household-prior NN CDF + .75 confidence CDF candidate.

Pure NumPy saved-component development/winter only. No model, histogram,
training, confirmation, test prediction, or submission path.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import json
import os
import sys
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_conditional_confidence as confidence

parent, math = confidence.parent, confidence.math
OUT = ROOT / 'experiments/results/optimization_v10/neural_conditional_joint'
NN = ROOT / 'experiments/results/optimization_v10/neural_fan_hh_bias'
NN_SOURCE = ROOT / 'experiments/v10_neural_fan_hh_bias.py'
FOLDS = ['april', 'september', 'winter']
GRID = np.arange(121, dtype=float) / 4
sha, ahash, save, array = parent.sha, parent.ahash, parent.save, parent.array


def neural_functions():
    """Read only the frozen pure NumPy decoder; never import Torch."""
    tree = ast.parse(NN_SOURCE.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['quantile_cdf', 'mix_median']]
    assert len(nodes) == 2
    scope = {'np': np, 'GRID': GRID}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NN_SOURCE), 'exec'), scope)
    return scope


def neural_cdf(cumulative, values, right=True):
    values = np.asarray(values, float)
    index = (np.floor(values * 4) if right else np.ceil(values * 4) - 1).astype(np.int64)
    out = cumulative[np.arange(len(values)), index.clip(0, 120)]
    out = np.where(values < 0 if right else values <= 0, 0., out)
    return np.where(values >= 30 if right else values > 30, 1., out)


def joint_median(tables, piece, bp, bq, p, q, probability, weight, neural_weight=.25):
    """Analytic CDF + 64 bisections, retaining every distribution's atoms.

    Non-.25 neural weights are synthetic endpoint oracles, never candidates.
    """
    n = len(bp); weight = np.asarray(weight, float)
    assert weight.shape == (n,) and np.isfinite(weight).all() and ((weight >= 0) & (weight <= .5)).all()
    pn = np.asarray(probability, float).copy()
    assert pn.shape == (n, 121) and np.isfinite(pn).all() and (pn >= 0).all() and (pn.sum(axis=1) > 0).all()
    pn /= pn.sum(axis=1, keepdims=True); cumulative = pn.cumsum(axis=1)
    assert 0 <= neural_weight <= 1
    if neural_weight == 0:
        return confidence.weighted_median(tables, piece, bp, bq, p, q, weight)
    if neural_weight == 1:
        return GRID[np.argmax(cumulative >= .5, axis=1)]
    zero = weight == 0
    fallback = neural_functions()['mix_median'](bp, bq, p, q, probability, neural_weight) if zero.any() else None
    if zero.all():
        return fallback

    def cdf(values, right=True):
        prior = weight * math.mechanism_cdf(tables, piece, values, right) + (1 - weight) * math.s09_cdf(bp, bq, p, q, values, right)
        return neural_weight * neural_cdf(cumulative, values, right) + (1 - neural_weight) * prior

    low, high = np.zeros(n), np.full(n, 30.)
    for _ in range(64):
        mid = (low + high) / 2; above = cdf(mid) >= .5
        high = np.where(above, mid, high); low = np.where(above, low, mid)
    atom = np.full(n, np.nan); distance = np.full(n, np.inf)

    def propose(rows, value, valid):
        d = np.abs(value - high[rows]); chosen = valid & (d < distance[rows])
        if chosen.any():
            rr = rows[chosen]; vv = value[chosen]; dd = d[chosen]
            order = np.argsort(dd, kind='stable'); rr, vv, dd = rr[order], vv[order], dd[order]
            _, first = np.unique(rr, return_index=True); rr, vv, dd = rr[first], vv[first], dd[first]
            atom[rr] = vv; distance[rr] = dd

    rows = np.arange(n)
    for value in [np.zeros(n), np.full(n, 5.), np.full(n, 30.), *np.clip(bq, 0, 30).T, *np.clip(q, 0, 30).T]:
        propose(rows, value, np.ones(n, bool))
    ni = np.rint(high * 4).astype(np.int64).clip(0, 120)
    propose(rows, GRID[ni], pn[rows, ni] > 0)
    flat = piece['lo'] == piece['hi']; rr = piece['row'][flat]; shift = piece['lo'][flat]; tt = piece['table'][flat]
    ix = np.rint((high[rr] - shift) * 4).astype(np.int64) + 120
    valid = (ix >= 0) & (ix < 241); ix = ix.clip(0, 240)
    propose(rr, np.clip(shift + math.RESIDUAL[ix], 0, 30), valid & (tables['pmf'][tt, ix + 3] > 0))
    close = distance <= 1e-10; probe = np.where(close, atom, high)
    fl, fr = cdf(probe, False), cdf(probe, True)
    snap = close & (fl < .5) & (fr >= .5); high[snap] = atom[snap]
    high[cdf(np.zeros(n)) >= .5] = 0.
    if zero.any():
        high[zero] = fallback[zero]
    assert np.isfinite(high).all() and ((high >= 0) & (high <= 30)).all()
    return high


def scalar_oracle(pmf, piece, bp, bq, p, q, pn, weight):
    """Independent complete support/segment inversion, synthetic rows only.

    Directly sums all 244 category kernels. No prefix moments, vector CDF,
    parent inverse, or bisection is used to choose the median.
    """
    pn = np.asarray(pn, float); pn /= pn.sum()
    bq, q = [np.sort(np.clip(v, 0, 30)) for v in [bq, q]]
    bx = np.r_[0., bq, 30.]; qx = np.r_[0., q, 30.]
    knots = [*GRID, *bx, *qx]
    for table, lo, hi in zip(piece['table'], piece['lo'], piece['hi']):
        residual = math.RESIDUAL[pmf[table, 3:] > 0]
        knots.extend(np.clip(lo + residual, 0, 30)); knots.extend(np.clip(hi + residual, 0, 30))
    knots = np.unique(knots)

    def continuous(values, x, levels, right):
        result = np.zeros(len(values))
        for j, mass in enumerate(np.diff(levels)):
            a, b = x[j:j+2]
            if a == b:
                result += mass * ((values >= a) if right else (values > a))
            else:
                result += mass * ((values - a) / (b - a)).clip(0, 1)
        return result

    def cdf(values, right):
        ge = (lambda atom: values >= atom) if right else (lambda atom: values > atom)
        neural = np.sum(pn[None, :] * ge(GRID[:, None]).T, axis=1)
        base = (1 - bp) * ge(0) + bp * continuous(values, bx, [0, .1, .3, .5, 1], right)
        four = p[0] * ge(0) + p[1] * ge(5) + p[3] * ge(30) + p[2] * continuous(values, qx, [0, .1, .3, .5, .7, .9, 1], right)
        mechanism = np.zeros(len(values))
        for table, lo, hi, mass in zip(piece['table'], piece['lo'], piece['hi'], piece['weight']):
            histogram = pmf[table]
            kernel = sum(histogram[j] * ge(atom) for j, atom in enumerate([0., 5., 30.]))
            for residual, probability in zip(math.RESIDUAL, histogram[3:]):
                if probability == 0:
                    continue
                a, b = lo + residual, hi + residual
                if a == b:
                    part = ge(np.clip(a, 0, 30)).astype(float)
                else:
                    part = ((values - a) / (b - a)).clip(0, 1)
                    part = np.where(values < 0 if right else values <= 0, 0., part)
                    part = np.where(values >= 30 if right else values > 30, 1., part)
                kernel += probability * part
            mechanism += mass * kernel
        return .25 * neural + .75 * (weight * mechanism + (1 - weight) * (.25 * base + .75 * four))

    fr, fl = cdf(knots, True), cdf(knots, False)
    assert abs(fr[-1] - 1) <= 1e-12 and fl[0] == 0
    k = int(np.flatnonzero(fr >= .5)[0])
    if k == 0 or fl[k] <= .5 or fl[k] == fr[k-1]:
        return float(knots[k])
    return float(knots[k-1] + (.5 - fr[k-1]) / (fl[k] - fr[k-1]) * (knots[k] - knots[k-1]))


def selfcheck():
    rng = np.random.default_rng(11871); n = 16
    pmf = rng.dirichlet(np.ones(244), size=50)
    model = {'households': np.array([7]), 'pmf': pmf}; tables = math.compiled_tables(model)
    pc, ph, bp = rng.random((3, n)); qc, qh = rng.uniform(0, 60, (2, n, 3))
    pc[:4] = [0, 1, 0, 1]; ph[:4] = [0, 0, 1, 1]; qc[1] = 0.; qh[2] = 60.; qc[3] = qh[3] = 60.
    piece = math.segments(pc, qc, ph, qh, rng.integers(0, 2, n), rng.integers(0, 10, n))
    bq = rng.uniform(0, 30, (n, 3)); q = rng.uniform(0, 30, (n, 5)); p = rng.dirichlet(np.ones(4), n)
    bq[0] = 0.; q[0] = 30.; bq[1] = q[1] = 5.
    pn = rng.dirichlet(np.ones(121), n).astype('float32')
    w = np.resize(np.array([0., .25, .49, .5]), n)
    actual = joint_median(tables, piece, bp, bq, p, q, pn, w)
    scalar = []
    for i in range(n):
        use = piece['row'] == i; one = {k: v[use].copy() for k, v in piece.items()}; one['row'][:] = 0
        scalar.append(scalar_oracle(pmf, one, bp[i], bq[i], p[i], q[i], pn[i], w[i]))
        np.testing.assert_array_equal(joint_median(tables, one, bp[i:i+1], bq[i:i+1], p[i:i+1], q[i:i+1], pn[i:i+1], w[i:i+1]), actual[i:i+1])
    np.testing.assert_allclose(actual, scalar, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(joint_median(tables, piece, bp, bq, p, q, pn, w, 0), confidence.weighted_median(tables, piece, bp, bq, p, q, w))
    fallback = neural_functions()['mix_median'](bp, bq, p, q, pn)
    np.testing.assert_array_equal(actual[w == 0], fallback[w == 0])
    np.testing.assert_array_equal(joint_median(tables, piece, bp, bq, p, q, pn, np.zeros(n)), fallback)

    # Both non-neural components are Uniform(0,30); analytic median clamps
    # the neural point mass to [10,20], retaining exact quarter-grid atoms.
    n2 = 121; atoms = GRID.copy()
    onepmf = np.zeros((1, 244)); onepmf[0, 123] = 1.
    uni = {'row': np.arange(n2), 'table': np.zeros(n2, int), 'weight': np.ones(n2), 'lo': np.zeros(n2), 'hi': np.full(n2, 30.)}
    ut = math.compiled_tables({'households': np.array([], int), 'pmf': onepmf})
    ubp = np.ones(n2); ubq = np.tile(np.array([.1, .3, .5]) * 30, (n2, 1))
    up = np.tile([0., 0., 1., 0.], (n2, 1)); uq = np.tile(np.array([.1, .3, .5, .7, .9]) * 30, (n2, 1))
    nn = np.zeros((n2, 121)); nn[np.arange(n2), np.rint(atoms * 4).astype(int)] = 1.
    np.testing.assert_allclose(joint_median(ut, uni, ubp, ubq, up, uq, nn, np.full(n2, .4)), atoms.clip(10, 20), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(joint_median(ut, uni, ubp, ubq, up, uq, nn, np.full(n2, .4), 1), atoms)

    # Off-grid flat residual atom crosses .5 only after mixing with a neural
    # mass below it; it must remain 6.875 rather than being put on the grid.
    flat = {k: v[:1].copy() for k, v in uni.items()}; flat['lo'][:] = flat['hi'][:] = 6.875
    low_nn = np.zeros((1, 121)); low_nn[0, 0] = 1.
    high_p = np.array([[0., 0., 0., 1.]])
    off = joint_median(ut, flat, np.ones(1), np.full((1, 3), 30.), high_p, np.full((1, 5), 30.), low_nn, np.full(1, .5))
    np.testing.assert_array_equal(off, [6.875])
    np.testing.assert_allclose(off[0], scalar_oracle(onepmf, flat, 1., np.full(3, 30.), high_p[0], np.full(5, 30.), low_nn[0], .5), atol=1e-12)

    # Exactly half of a purely neural distribution is at zero: lower median0.
    half = np.zeros((n2, 121)); half[:, 0] = half[:, -1] = .5
    np.testing.assert_array_equal(joint_median(ut, uni, ubp, ubq, up, uq, half, np.full(n2, .4), 1), np.zeros(n2))
    return {'passed': True, 'synthetic_rows_complete_scalar_union_oracle': n,
        'scalar_max_abs_difference': float(np.max(np.abs(actual - scalar))),
        'all_NN_quarter_atoms': True, 'off_grid_flat_residual_atom_6_875': True,
        'vector_scalar_exact': True, 'weight_zero_exact_HHbias': True, 'NN_zero_exact_confidence': True,
        'NN_one_discrete_quantile': True, 'half_mass_lower_quantile': True,
        'clip_left0_right30': True, 'finite_energy_probability_endpoints_and_flat_quantiles': True}


def nn_dir(fold):
    return NN / ('confirmation/winter' if fold == 'winter' else fold)


def prepare():
    assert not list(OUT.glob('*/metrics.json')) and not list(OUT.glob('*/candidate.npy'))
    assert 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    checks = selfcheck()
    for p in [NN / 'replay_audit.json', NN / 'independent_development_audit.json',
              NN / 'confirmation/replay_audit.json', NN / 'confirmation/independent_audit.json']:
        assert json.loads(p.read_text())['passed']
    assert json.loads((confidence.OUT / 'initial_acceptance.json').read_text())['initial_gates_passed']
    files = [Path(__file__), Path(confidence.__file__), Path(parent.__file__), Path(math.__file__), NN_SOURCE,
        NN / 'plan.json', NN / 'selection.json', NN / 'replay_audit.json', NN / 'independent_development_audit.json',
        NN / 'confirmation/plan.json', NN / 'confirmation/acceptance.json', NN / 'confirmation/replay_audit.json',
        NN / 'confirmation/independent_audit.json', confidence.OUT / 'plan.json', confidence.OUT / 'initial_acceptance.json',
        confidence.OUT / 'contract_supplement.json', ROOT / 'experiments/v9_distribution_pool.py',
        ROOT / 'experiments/cache/train.pkl', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    for fold in FOLDS:
        assert json.loads((confidence.OUT / fold / 'replay.json').read_text())['passed']
        assert json.loads((confidence.OUT / f'independent_{fold}_audit.json').read_text())['passed']
        files += confidence.paths(fold)
        files += [confidence.OUT / fold / n for n in ['ids.npy', 'candidate.npy', 'raw_candidate.npy', 'query_support.npy', 'query_weight.npy', 'input_manifest.json', 'replay.json']]
        files += [confidence.OUT / f'independent_{fold}_audit.json']
        folder = nn_dir(fold); manifest = json.loads((folder / 'manifest.json').read_text())
        files += [folder / n for n in ['ids.npy', 'manifest.json']]
        for name, digest in manifest['artifacts'].items():
            assert sha(folder / name) == digest; files.append(folder / name)
    assert json.loads((NN / 'confirmation/acceptance.json').read_text())['production_eligible'] is False
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Fixed HH-prior NN may complement the support-shrunk conditional mechanism; distribution mixture, not averaged parent medians.',
        'candidate': '.25*NN_CDF+.75*(w*mechanism_CDF+(1-w)*S10_CDF), w=.5*n/(n+672)',
        'neural_weight': .25, 'support_prior': 672., 'components_unchanged': True,
        'support': 'Same outer-fit jointly finite C/H/F count; no validation labels in support, histograms, or neural preprocessing/prior.',
        'fallback': 'n=0 exact old HHbias+S10 raw median and rounded prediction; not S10 alone.',
        'decoder': 'Original analytic uniform/residual-segment CDF; float64-normalized121-class neural PMF;64bisections plus original atoms and nearest occupied NN-quarter atom,left/right check;clip0..30 andnearest.25.',
        'adaptive_history': 'Declared after known HHbias April/September gains and winter regression, plus confidence April/September/winter/March gains. Parents retain original status. Reused months are not untouched holdouts. No joint candidate score was read before this plan.',
        'order': FOLDS, 'development_gate': {'each_fan_delta_vs_S10_le': 0., 'mean_equal_month_weighted_delta_le': -.001},
        'winter_gate': {'fan_delta_vs_S10_le': 0.}, 'diagnostic_only': 'Also report delta versus confidence; cannot select weights or claim that S10 gates prove incremental confidence benefit.',
        'failure_policy': 'April necessary failure stops September; two-month failure stops winter; winter failure stops confirmation. No blend/support/decoder/model rescue.',
        'further_confirmation': 'Separate source/plan only after gates,replay,independent audit;new joint-owned four same-specNN fits;March/May/July/Aug>=3improve,meanweighted<0,each<=.01;Q1samewinterNN/energy/histogram,quarter<0,eachmonth<=.01,February exact.',
        'model_and_histogram_fit': False, 'test_or_submission': False, 'selfcheck': checks,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    if (OUT / 'plan.json').exists():
        plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); save(OUT / 'selfcheck.json', checks)
    print('FROZEN', sha(OUT / 'plan.json'), 'SOURCE', sha(__file__), checks, flush=True)


def predict(context, energy, fan, model, probability, weight):
    assert list(context.columns) == parent.COVARIATES
    assert probability.shape == (len(context), 121) and weight.shape == (len(context),)
    ctx = parent.contexts(context); hi = math.household_index(model['households'], context.household_id.to_numpy())
    tables = math.compiled_tables(model); prediction = np.empty(len(context)); hashes = []
    for first in range(0, len(context), parent.BATCH):
        sl = slice(first, first + parent.BATCH)
        pc, qc = [v[sl] for v in energy['cooling']]; ph, qh = [v[sl] for v in energy['heating']]
        piece = math.segments(pc, qc, ph, qh, hi[sl], ctx[sl])
        prediction[sl] = joint_median(tables, piece, *[fan[k][sl] for k in ['bp', 'bq', 'p', 'q']], probability[sl], weight[sl])
        hashes.append({'start': first, 'rows': len(prediction[sl]), 'segments': len(piece['row']), 'sha256': {k: ahash(v) for k, v in piece.items()}})
    return prediction, hashes


def score(y, temperature, baseline, previous, candidate, support):
    masks = {'overall': np.isfinite(y), 'cold_lt50': np.isfinite(y) & (temperature < 50),
        'extreme_cold_le30': np.isfinite(y) & (temperature <= 30), 'truth_zero': y == 0, 'truth_five': y == 5,
        'truth_thirty': y == 30, 'truth_other_interior': (y > 0) & (y < 30) & (y != 5),
        'unknown_support': np.isfinite(y) & (support == 0), 'known_support': np.isfinite(y) & (support > 0)}
    report = {}
    for name, mask in masks.items():
        if not mask.any(): continue
        a, b, c = [float(np.abs(y[mask] - v[mask]).mean()) for v in [baseline, previous, candidate]]
        report[name] = {'rows': int(mask.sum()), 'S10_mae': a, 'confidence_mae': b, 'candidate_mae': c,
            'fan_delta_vs_S10': c-a, 'weighted_delta_vs_S10': .2*(c-a), 'fan_delta_vs_confidence_diagnostic': c-b}
    return report


def run(fold, replay=False):
    assert fold in FOLDS and 'torch' not in sys.modules and 'lightgbm' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['versions'] == {'numpy': np.__version__, 'pandas': pd.__version__}
    for p, digest in plan['source_sha256'].items(): assert sha(ROOT / p) == digest, p
    def forbidden(*a, **k): raise AssertionError('No histogram fitting in saved-component joint branch')
    math.fit_tables = forbidden
    if fold == 'september': assert json.loads((OUT / 'april/metrics.json').read_text())['overall']['fan_delta_vs_S10'] <= 0
    if fold == 'winter':
        assert json.loads((OUT / 'development_selection.json').read_text())['passed']
        assert all(json.loads((OUT / f / 'replay.json').read_text())['passed'] for f in FOLDS[:2])
        assert json.loads((OUT / 'independent_development_audit.json').read_text())['passed']
    d = OUT / fold
    if replay:
        assert all((d / f'{n}.npy').exists() for n in ['ids', 'candidate', 'raw_candidate', 'query_support', 'query_weight', 'baseline', 'confidence'])
        assert (d / 'metrics.json').exists()
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fit = confidence.fit_rows(raw, fold); vm = raw.timestamp.dt.month.eq(parent.FOLDS[fold])
    cov = raw.loc[vm, parent.COVARIATES].reset_index(drop=True); ids = cov.id.to_numpy()
    counts, support, weight = confidence.support_weights(fit, cov)
    old = confidence.OUT / fold; component = parent.OUT / fold
    for name, values in [('ids', ids), ('query_support', support), ('query_weight', weight)]:
        np.testing.assert_array_equal(values, np.load(old / f'{name}.npy')); array(d / f'{name}.npy', values)
    save(d / 'fit_support.json', {str(k): int(v) for k, v in counts.items()})
    with np.load(component / 'tables.npz') as z: model = {k: z[k] for k in z.files}
    energy = {t: tuple(np.load(component / f'{t}_{k}.npy') for k in ['p', 'q']) for t in ['cooling', 'heating']}
    fan = {k: np.load(v) for k, v in parent.fan_sources()[fold].items()}
    fan['p'] = np.load(confidence.parity_dir(fold) / 'probability.npy')
    for key in ['ids', 'base_ids']:
        if key in fan: np.testing.assert_array_equal(fan[key], ids)
    np.testing.assert_array_equal(ids, np.load(confidence.parity_dir(fold) / 'ids.npy'))
    np.testing.assert_array_equal(ids, np.load(nn_dir(fold) / 'ids.npy'))
    probability = np.load(nn_dir(fold) / 'probability.npy')
    baseline = np.rint(parent.legacy_functions()['pooled_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']]) * 4) / 4
    np.testing.assert_array_equal(baseline, np.load(confidence.parity_dir(fold) / 'candidate.npy'))
    old_raw, old_segments = confidence.predict(cov, energy, fan, model, weight)
    np.testing.assert_array_equal(old_raw, np.load(old / 'raw_candidate.npy'))
    assert old_segments == json.loads((old / 'segments.json').read_text())
    previous = np.rint(old_raw * 4) / 4; np.testing.assert_array_equal(previous, np.load(old / 'candidate.npy'))
    prediction, pieces = predict(cov, energy, fan, model, probability, weight)
    assert pieces == old_segments
    candidate = np.rint(prediction * 4) / 4
    fallback = neural_functions()['mix_median'](*[fan[k] for k in ['bp', 'bq', 'p', 'q']], probability)
    np.testing.assert_array_equal(prediction[support == 0], fallback[support == 0])
    np.testing.assert_array_equal(np.rint(fallback * 4) / 4, np.load(nn_dir(fold) / 'candidate.npy'))
    for name, values in [('raw_candidate', prediction), ('candidate', candidate), ('baseline', baseline), ('confidence', previous)]: array(d / f'{name}.npy', values)
    save(d / 'segments.json', pieces)
    y = raw.loc[vm, 'fan_energy'].to_numpy(float); t = raw.loc[vm, 'Outdoor_Temperature'].to_numpy(float)
    report = score(y, t, baseline, previous, candidate, support); save(d / 'metrics.json', report)
    if fold == 'april' and report['overall']['fan_delta_vs_S10'] > 0:
        save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'April necessary dev gate failed; no September/winter.'})
    if fold == 'september':
        deltas = [json.loads((OUT / f / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] for f in FOLDS[:2]]
        passed = max(deltas) <= 0 and .2 * float(np.mean(deltas)) <= -.001
        save(OUT / 'development_selection.json', {'passed': passed, 'fan_deltas_vs_S10': deltas, 'mean_weighted_delta': .2 * float(np.mean(deltas))})
        if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Development gates failed; no winter.'})
    if fold == 'winter':
        passed = report['overall']['fan_delta_vs_S10'] <= 0
        save(OUT / 'initial_acceptance.json', {'initial_gates_passed': passed, 'production_eligible': False,
            'reason': 'Requires separate remaining confirmation and independent audit.' if passed else 'Winter necessary gate failed; no further confirmation.'})
        if not passed: save(OUT / 'acceptance.json', {'production_eligible': False, 'reason': 'Winter necessary gate failed.'})
    if replay: save(d / 'replay.json', {'passed': True, 'no_Torch_or_LightGBM_import': True, 'histogram_fit_forbidden': True, 'arrays_metrics_exact': True})
    print(fold, json.dumps(report['overall']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run'])
    parser.add_argument('--fold', choices=FOLDS, default='april'); parser.add_argument('--replay', action='store_true'); args = parser.parse_args()
    if args.mode == 'selfcheck': print(selfcheck())
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.replay)
