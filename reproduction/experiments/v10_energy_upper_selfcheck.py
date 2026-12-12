"""Synthetic-only independent tests for new seven-knot energy integration."""
from pathlib import Path
import hashlib
import importlib.util
import numpy as np
from experiments import v10_energy_upper_math as new
from experiments import v10_fan_conditional_math as old
from experiments import v10_conditional_confidence as conf

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / 'experiments/results/optimization_v10/fan_conditional/audit_saved.py'
ORACLE_SHA = '254305b43c96181cfb281083d7c48e65a20f5ee529f3a5e22da982e716002d31'


def scalar_pieces(pc, qc, ph, qh, household, context):
    """Independent scalar np.interp + exact bin-root intersections."""
    levels = np.array([0., .1, .3, .5, .7, .9, 1.])
    qc, qh = [np.r_[0., q, 60.] for q in [qc, qh]]
    def inv(p, q, u):
        if p == 0: return 0.
        return float(np.interp(np.clip((u-(1-p))/p, 0, 1), levels, q))
    knots = np.unique(np.r_[0., 1., (1-pc)+pc*levels, ph*(1-levels)])
    result = []
    for u0, u1 in zip(knots[:-1], knots[1:]):
        if u1 <= u0: continue
        middle = (u0+u1)/2
        mode = int(inv(pc, qc, middle) > 0)+2*int(inv(ph, qh, 1-middle) > 0)
        a = inv(pc, qc, u0)+inv(ph, qh, 1-u0); b = inv(pc, qc, u1)+inv(ph, qh, 1-u1)
        # On an idle interval both inverse curves are identically zero.
        # np.interp at the activity boundary can leave a ~1e-14 endpoint;
        # retain the exact zero atom rather than a fictitious uniform span.
        if mode == 0: a = b = 0.
        cuts = {0.: a, 1.: b}
        if b != a:
            for bound in [5., 15., 25., 30.]:
                at = (bound-a)/(b-a)
                if 0 < at < 1: cuts[at] = bound
        keys = sorted(cuts)
        for v0, v1 in zip(keys[:-1], keys[1:]):
            lo, hi = [np.clip(cuts[k], 0, 30) for k in [v0, v1]]
            bin_index = int(np.searchsorted([5., 15., 25., 30.], (lo+hi)/2, side='right'))
            table = household*25+(15+context if mode == 0 else (mode-1)*5+bin_index)
            result.append((table, (u1-u0)*(v1-v0), min(lo, hi), max(lo, hi)))
    assert abs(sum(v[1] for v in result)-1) <= 2e-14
    return result


def run():
    assert hashlib.sha256(ORACLE.read_bytes()).hexdigest() == ORACLE_SHA
    spec = importlib.util.spec_from_file_location('independent_old_scalar_cdf', ORACLE)
    oracle = importlib.util.module_from_spec(spec); spec.loader.exec_module(oracle)
    rng = np.random.default_rng(91873); n = 48
    pmf = rng.dirichlet(np.ones(244), size=50)
    tables = old.compiled_tables({'households': np.array([7]), 'pmf': pmf})
    pc, ph = rng.random((2, n)); pc[:8] = [0, 1, 0, 1, 1, 1, 1, 0]; ph[:8] = [0, 0, 1, 1, 1, 0, 0, 1]
    lc, lh = rng.uniform(-10, 70, (2, n, 3)); uc, uh = rng.uniform(-10, 70, (2, n, 2))
    lc[1], uc[1] = 0., 0.; lh[2], uh[2] = 60., 60.
    lc[3] = lh[3] = 60.; uc[3] = uh[3] = 60.
    lc[4], lh[4], uc[4], uh[4] = [5, 15, 25], [5, 15, 25], [30, 60], [30, 60]
    lc[5], uc[5] = 10.125, 10.125
    qc, qh = new.extend_quantiles(lc, uc), new.extend_quantiles(lh, uh)
    for lower, upper, q in [(lc, uc, qc), (lh, uh, qh)]:
        np.testing.assert_array_equal(q[:, :3], np.sort(np.clip(lower, 0, 60), axis=1))
        for poisoned in [np.full_like(upper, -100), np.full_like(upper, 100)]:
            np.testing.assert_array_equal(new.extend_quantiles(lower, poisoned)[:, :3], q[:, :3])
    hi = rng.integers(0, 2, n); ctx = rng.integers(0, 10, n)
    piece = new.segments(pc, qc, ph, qh, hi, ctx)
    max_cdf = 0.; max_median = 0.; cases = 0
    bp = rng.random(n); bq = rng.uniform(0, 30, (n, 3)); p = rng.dirichlet(np.ones(4), n); q = rng.uniform(0, 30, (n, 5))
    weight = np.resize(np.array([0., .1, .25, .49]), n)
    actual_median = conf.weighted_median(tables, piece, bp, bq, p, q, weight)
    scalar = [scalar_pieces(pc[i], qc[i], ph[i], qh[i], int(hi[i]), int(ctx[i])) for i in range(n)]
    for values in [np.full(n, v) for v in [0., 5., 10.125, 15., 25., 30.]]+[rng.uniform(0, 30, n) for _ in range(5)]:
        for right in [False, True]:
            actual = old.mechanism_cdf(tables, piece, values, right)
            expected = np.array([oracle.mechanism_cdf(pmf, scalar[i], values[i], right) for i in range(n)])
            max_cdf = max(max_cdf, float(abs(actual-expected).max())); cases += n
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
    for i in range(n):
        def cdf(v, right=True):
            return weight[i]*oracle.mechanism_cdf(pmf, scalar[i], v, right)+(1-weight[i])*oracle.old_cdf(bp[i], bq[i], p[i], q[i], v, right)
        lo, high = 0., 30.
        for _ in range(70):
            middle = (lo+high)/2
            if cdf(middle) >= .5: high = middle
            else: lo = middle
        max_median = max(max_median, abs(high-actual_median[i]))
        np.testing.assert_allclose(high, actual_median[i], rtol=0, atol=2e-9)
    zero = conf.weighted_median(tables, piece, bp, bq, p, q, np.zeros(n))
    np.testing.assert_array_equal(zero, conf.parent.legacy_functions()['pooled_median'](bp, bq, p, q))
    # Null curve is exactly the old distribution algebraically; extra break
    # splitting changes float arithmetic, so compare CDF and median tolerances.
    qlc, qlh = [new.extend_quantiles(v, new.linear_tail(v)) for v in [lc, lh]]
    original = old.segments(pc, lc, ph, lh, hi, ctx); inserted = new.segments(pc, qlc, ph, qlh, hi, ctx)
    null_max = 0.
    for value in [0., 5., 10.125, 15., 25., 30.]:
        for right in [False, True]:
            a, b = [old.mechanism_cdf(tables, z, np.full(n, value), right) for z in [original, inserted]]
            null_max = max(null_max, float(abs(a-b).max())); np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)
    a, b = [conf.weighted_median(tables, z, bp, bq, p, q, weight) for z in [original, inserted]]
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-9)
    np.testing.assert_array_equal(np.rint(a*4)/4, np.rint(b*4)/4)
    # Uniform positive cooling traverses all named runtime-bin roots exactly.
    uniform = np.array([[6., 18., 30., 42., 54.]])
    crossing = new.segments(np.ones(1), uniform, np.zeros(1), np.zeros((1, 5)), np.zeros(1, int), np.zeros(1, int))
    masses = np.bincount(crossing['table'], weights=crossing['weight'], minlength=25)
    np.testing.assert_allclose(masses[:5], np.array([5., 10., 10., 5., 30.])/60, rtol=0, atol=2e-15)
    assert not masses[5:].any()
    for boundary in [5., 15., 25., 30.]: assert np.any(crossing['lo'] == boundary) or np.any(crossing['hi'] == boundary)
    # Explicit non-quarter flat atom and clipping endpoints in the new curve.
    atom_pmf = np.zeros((25, 244)); atom_pmf[:, 123] = 1.
    atom_tables = old.compiled_tables({'households': np.array([], int), 'pmf': atom_pmf})
    atom_piece = new.segments(np.ones(1), np.full((1, 5), 10.125), np.zeros(1), np.zeros((1, 5)), np.zeros(1, int), np.zeros(1, int))
    atom_median = conf.weighted_median(atom_tables, atom_piece, np.ones(1), np.array([[3., 9., 15.]]),
        np.array([[0., 0., 1., 0.]]), np.array([[3., 9., 15., 21., 27.]]), np.array([.4]))
    np.testing.assert_array_equal(atom_median, [10.125])
    return {'passed': True, 'real_candidate_predictions_or_scores_computed': False, 'synthetic_rows': n,
        'lower_three_knots_unchanged_under_extreme_upper_poison': True, 'scalar_CDF_cases_both_sides': cases,
        'independent_scalar_CDF_max_abs': max_cdf, 'independent_scalar_median_max_abs': max_median,
        'legacy_linear_tail_inserted_knots_CDF_max_abs': null_max, 'legacy_null_medians_close_and_quarter_exact': True,
        'probability_zero_one_and_flat_coincident_knots': True, 'all_runtime_bin_roots_exact_mass': True,
        'off_grid_atom_10_125_exact_median': True, 'zero_support_exact_S10_raw_median': True,
        'independent_oracle_sha256': ORACLE_SHA}


if __name__ == '__main__': print(run())
