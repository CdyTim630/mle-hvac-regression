"""Training-only selection of one shared conditional-fan prior strength.

Pure array hierarchy; SciPy is imported only by the explicit inner selector.
No project data, outer predictions, calendar slicing or submission access here.
"""
import numpy as np
from experiments import v10_fan_conditional_math as original

INITIAL = 128.
BOUNDS = (1., 4096.)
PROBABILITY_FLOOR = 1e-12
MIN_INNER_ROWS = 672
OPT_OPTIONS = {'maxiter': 200, 'maxls': 40, 'ftol': 1e-12, 'gtol': 1e-8}
KKT_TOLERANCE = 2e-7


def counts(households, contexts, cooling, heating, fan):
    hh = np.asarray(households, dtype=np.int64); ctx = np.asarray(contexts, dtype=np.int64)
    assert len(hh) and hh.shape == ctx.shape and ((ctx >= 0) & (ctx < 10)).all()
    mode, bins, categories = original.label_categories(cooling, heating, fan)
    vocab, inverse = np.unique(hh, return_inverse=True); hi = inverse+1; size = len(vocab)+1
    active = mode > 0; pooled = np.bincount(categories[active], minlength=244).astype(float)
    if pooled.sum(): pooled /= pooled.sum()
    else: pooled[123] = 1.
    active_counts = []
    for m in [1, 2, 3]:
        use = mode == m
        active_counts.append(original._hist(hi[use]*5+bins[use], categories[use], size*5).reshape(size, 5, 244))
    # Idle fallback uses actual fan values from every inner-fit observation,
    # whereas pooled active fallback uses residual categories. Keep both exact.
    f = np.asarray(fan, float); idle_cat = np.rint(f*4).astype(np.int64)+123
    for j, atom in enumerate(original.ATOMS): idle_cat[f == atom] = j
    idle = ~active
    idle_counts = original._hist(hi[idle]*10+ctx[idle], idle_cat[idle], size*10).reshape(size, 10, 244)
    global_idle = np.bincount(idle_cat[idle], minlength=244).astype(float)
    if not global_idle.sum(): global_idle = np.bincount(idle_cat, minlength=244).astype(float)
    global_idle /= global_idle.sum()
    return {'households': vocab, 'pooled_active': pooled,
            'active_counts': np.stack(active_counts), 'idle_counts': idle_counts, 'global_idle': global_idle}


def smooth(n, prior, derivative, strength):
    denominator = n.sum(axis=-1, keepdims=True)+strength
    value = (n+strength*prior)/denominator
    # Derivative with respect to log(strength), including every parent level.
    slope = strength*(prior-value+derivative)/denominator
    return value, slope


def tables_from_counts(data, strength):
    assert np.isfinite(strength) and BOUNDS[0] <= strength <= BOUNDS[1]
    size = len(data['households'])+1
    tables = np.zeros((size, 25, 244)); slopes = np.zeros_like(tables)
    pooled = data['pooled_active']
    for m, hc in enumerate(data['active_counts']):
        gm, dg = smooth(hc.sum(axis=(0, 1))[None], pooled, np.zeros(244), strength)
        gm, dg = gm[0], dg[0]
        gb, db = smooth(hc.sum(axis=0), gm, dg, strength)
        gh, dh = smooth(hc.sum(axis=1), gm, dg, strength)
        local, derivative = smooth(hc, .5*gh[:, None, :]+.5*gb[None, :, :],
                                    .5*dh[:, None, :]+.5*db[None, :, :], strength)
        local[0], derivative[0] = gb, db
        tables[:, m*5:m*5+5], slopes[:, m*5:m*5+5] = local, derivative
    hc = data['idle_counts']; prior = data['global_idle']
    gc, dc = smooth(hc.sum(axis=0), prior, np.zeros(244), strength)
    gh, dh = smooth(hc.sum(axis=1), prior, np.zeros(244), strength)
    local, derivative = smooth(hc, .5*gh[:, None, :]+.5*gc[None, :, :],
                                .5*dh[:, None, :]+.5*dc[None, :, :], strength)
    local[0], derivative[0] = gc, dc
    tables[:, 15:], slopes[:, 15:] = local, derivative
    tables, slopes = tables.reshape(size*25, 244), slopes.reshape(size*25, 244)
    np.testing.assert_allclose(tables.sum(axis=1), 1., atol=2e-15, rtol=0)
    np.testing.assert_allclose(slopes.sum(axis=1), 0., atol=2e-15, rtol=0)
    assert np.isfinite(tables).all() and np.isfinite(slopes).all() and (tables >= 0).all()
    return {'households': data['households'], 'pmf': tables}, slopes


def held_indices(vocab, households, contexts, cooling, heating, fan):
    mode, bins, category = original.label_categories(cooling, heating, fan)
    hi = original.household_index(vocab, households); contexts = np.asarray(contexts, dtype=np.int64)
    assert contexts.shape == mode.shape and ((contexts >= 0) & (contexts < 10)).all()
    table = hi*25+np.where(mode == 0, 15+contexts, (mode-1)*5+bins)
    return table, category


def objective(theta, data, held_table, held_category):
    strength = float(np.exp(float(np.asarray(theta).reshape(-1)[0])))
    # Natural-log bounds can round exp(log4096) by a few ulps.
    strength = float(np.clip(strength, *BOUNDS))
    model, slopes = tables_from_counts(data, strength)
    p, dp = model['pmf'][held_table, held_category], slopes[held_table, held_category]
    use = p > PROBABILITY_FLOOR
    loss = float(-np.log(np.maximum(p, PROBABILITY_FLOOR)).mean())
    gradient = float(-np.divide(dp, p, out=np.zeros_like(dp), where=use).mean())
    return loss, np.array([gradient])


def select_strength(data, held_table, held_category, fit_rows):
    """Only inner-held labels may enter; outer query never enters this API."""
    table, category = np.asarray(held_table), np.asarray(held_category)
    assert table.shape == category.shape and table.ndim == 1
    reasons = []
    if fit_rows < MIN_INNER_ROWS: reasons.append('inner_fit_below672')
    if len(category) < MIN_INNER_ROWS: reasons.append('inner_held_below672')
    if len(np.unique(category)) < 2: reasons.append('inner_held_single_category')
    if reasons:
        return INITIAL, {'fallback': True, 'reasons': reasons, 'optimizer_run': False}
    from scipy.optimize import minimize
    x0 = np.array([np.log(INITIAL)]); low, high = np.log(BOUNDS)
    initial_loss, _ = objective(x0, data, table, category)
    trace = []
    def recorded(theta, *args):
        value, derivative = objective(theta, *args)
        trace.append({'log_strength': float(theta[0]), 'inner_logloss': value,
                      'gradient': float(derivative[0])})
        return value, derivative
    result = minimize(recorded, x0, args=(data, table, category), method='L-BFGS-B',
                      jac=True, bounds=[(float(low), float(high))], options=OPT_OPTIONS)
    loss, gradient = objective(result.x, data, table, category)
    pg = float(gradient[0])
    if result.x[0] <= low and pg > 0: pg = 0.
    if result.x[0] >= high and pg < 0: pg = 0.
    pg = abs(pg)
    success = bool(result.success and np.isfinite(result.x).all() and pg <= KKT_TOLERANCE
                   and loss < initial_loss-1e-10)
    if success:
        # Optimizer bounds live in log-space. Canonicalize an attained endpoint
        # rather than turning log4096 into4095.999999999997 through exp rounding.
        value = BOUNDS[0] if result.x[0] <= low else BOUNDS[1] if result.x[0] >= high else float(np.exp(result.x[0]))
    else:
        value = INITIAL
    model, _ = tables_from_counts(data, INITIAL)
    p = model['pmf'][table, category]
    return value, {'fallback': not success, 'optimizer_run': True,
        'initial_strength': INITIAL, 'selected_strength': value,
        'initial_inner_logloss': initial_loss, 'optimizer_inner_logloss': loss,
        'optimizer_success': bool(result.success), 'optimizer_message': str(result.message),
        'optimizer_iterations': int(result.nit), 'optimizer_log_strength': float(result.x[0]),
        'projected_gradient_inf': pg, 'initial_probability_floor_rows': int((p <= PROBABILITY_FLOOR).sum()),
        'optimizer_evaluations': trace,
        'optimizer_is_local_not_claimed_global': True}


def selfcheck():
    rng = np.random.default_rng(20261019); n = 768
    hh = rng.choice([1, 4, 7, 99], n); ctx = rng.integers(0, 10, n)
    cooling = rng.choice([0., 0., 0., 3., 10., 20., 30., 60.], n)
    heating = rng.choice([0., 0., 0., 0., 5., 15., 30.], n)
    fan = rng.choice([0., 5., 30., .25, 6., 14.25, 21.5], n)
    for c, h in [(cooling, heating), (np.zeros(n), np.zeros(n)), (np.ones(n), np.zeros(n))]:
        data = counts(hh, ctx, c, h, fan)
        model, derivative = tables_from_counts(data, INITIAL)
        reference = original.fit_tables(hh, ctx, c, h, fan)
        np.testing.assert_array_equal(model['households'], reference['households'])
        np.testing.assert_array_equal(model['pmf'], reference['pmf'])
        epsilon = 1e-5
        plus, _ = tables_from_counts(data, INITIAL*np.exp(epsilon))
        minus, _ = tables_from_counts(data, INITIAL*np.exp(-epsilon))
        np.testing.assert_allclose((plus['pmf']-minus['pmf'])/(2*epsilon), derivative, atol=2e-11, rtol=2e-6)
    data = counts(hh, ctx, cooling, heating, fan)
    hi = hh.copy(); hi[:16] = 999
    table, category = held_indices(data['households'], hi, ctx, cooling, heating, fan)
    loss, gradient = objective([np.log(INITIAL)], data, table, category)
    plus = objective([np.log(INITIAL)+1e-5], data, table, category)[0]
    minus = objective([np.log(INITIAL)-1e-5], data, table, category)[0]
    np.testing.assert_allclose(gradient[0], (plus-minus)/2e-5, atol=2e-10, rtol=2e-6)
    absent = np.tile([121, 122], n//2)
    value, slope = objective([np.log(INITIAL)], data, table, absent)
    np.testing.assert_allclose(value, -np.log(PROBABILITY_FLOOR), atol=1e-14)
    np.testing.assert_array_equal(slope, [0.])
    selected, meta = select_strength(data, table, absent, n)
    assert selected == INITIAL and meta['fallback'] and meta['optimizer_run']
    selected, meta = select_strength(data, table[:1], category[:1], n)
    assert selected == INITIAL and meta['fallback'] and not meta['optimizer_run']
    # A synthetic monotone objective forces both optimizer boundaries. This
    # exercises real L-BFGS-B projection and endpoint canonicalization without
    # project observations or an assumption about a naturally optimal strength.
    saved_objective = objective
    try:
        for direction, boundary in [(-1., BOUNDS[1]), (1., BOUNDS[0])]:
            def monotone(theta, *unused):
                return direction*float(theta[0]), np.array([direction])
            globals()['objective'] = monotone
            selected, meta = select_strength(data, table, category, n)
            assert selected == boundary and not meta['fallback'] and meta['optimizer_run']
            assert meta['projected_gradient_inf'] == 0.
    finally:
        globals()['objective'] = saved_objective
    return {'passed': True, 'synthetic_only': True, 'strength128_exact_original244_class_hierarchy': True,
        'no_active_no_idle_fallbacks_exact': True, 'analytic_log_strength_derivative_finite_difference': True,
        'scalar_logloss_gradient_and_unknown_household': True, 'zero_support_finite_fixed_floor': True,
        'minimum_rows_single_class_fallback128': True, 'both_optimizer_bounds_exact_strength_and_projected_KKT': True}


if __name__ == '__main__':
    import json
    print(json.dumps(selfcheck(), indent=2))
