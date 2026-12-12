"""Conditional fan histograms and exact integration over anti-rank HVAC curves.

Pure NumPy. No model fitting libraries, dataset I/O, or validation scoring.
"""
from __future__ import annotations
import numpy as np

RESIDUAL = np.arange(-120, 121, dtype=np.float64) / 4
LEVELS = np.array([0., .1, .3, .5, 1.])
ATOMS = np.array([0., 5., 30.])
SHRINK = 128.


def label_categories(cooling, heating, fan):
    """Only explicitly supplied fit labels may enter this function."""
    c, h, f = map(lambda a: np.asarray(a, dtype=np.float64), (cooling, heating, fan))
    assert np.isfinite(c).all() and np.isfinite(h).all() and np.isfinite(f).all()
    assert ((c >= 0) & (c <= 60) & (h >= 0) & (h <= 60) & (f >= 0) & (f <= 30)).all()
    assert all(np.array_equal(v * 4, np.rint(v * 4)) for v in [c, h, f])
    mode = (c > 0).astype(np.int64) + 2 * (h > 0)
    shift = np.minimum(c + h, 30.)
    bins = np.searchsorted([5., 15., 25., 30.], shift, side='right')
    cat = np.rint((f - shift) * 4).astype(np.int64) + 123
    for i, atom in enumerate(ATOMS): cat[f == atom] = i
    assert ((cat >= 0) & (cat < 244)).all()
    return mode, bins, cat


def _hist(index, categories, groups):
    return np.bincount(index * 244 + categories, minlength=groups * 244).reshape(groups, 244).astype(np.float64)


def _smooth(counts, prior, strength=SHRINK):
    return (counts + strength * prior) / (counts.sum(axis=-1, keepdims=True) + strength)


def fit_tables(households, contexts, cooling, heating, fan):
    """Fit one fixed histogram hierarchy; callers must supply outer-fit rows only.

    No-mode fallback: the pooled active residual distribution; when no active
    observations exist anywhere, the active residual is exactly R=0. No-idle
    fallback is the full fit empirical fan distribution. Empty fit is forbidden.
    """
    hh = np.asarray(households, dtype=np.int64); ctx = np.asarray(contexts, dtype=np.int64)
    assert len(hh) > 0 and hh.shape == ctx.shape and ((ctx >= 0) & (ctx < 10)).all()
    mode, bins, cat = label_categories(cooling, heating, fan)
    vocab, inverse = np.unique(hh, return_inverse=True); hi = inverse + 1; size = len(vocab) + 1
    active = mode > 0; idle = ~active
    # 15 active mode/bin + 10 idle Schedule/half-hour contexts per household.
    tables = np.zeros((size, 25, 244), dtype=np.float64)
    pooled = np.bincount(cat[active], minlength=244).astype(float)
    if pooled.sum(): pooled /= pooled.sum()
    else: pooled[123] = 1.  # Fixed missing-active fallback R=0, not learned equipment absence.
    for m in [1, 2, 3]:
        use = mode == m
        gm = _smooth(np.bincount(cat[use], minlength=244)[None], pooled)[0]
        gb = _smooth(_hist(bins[use], cat[use], 5), gm)
        gh = _smooth(_hist(hi[use], cat[use], size), gm)
        hc = _hist(hi[use] * 5 + bins[use], cat[use], size * 5).reshape(size, 5, 244)
        local = _smooth(hc, .5 * gh[:, None, :] + .5 * gb[None, :, :])
        local[0] = gb
        tables[:, (m - 1) * 5:m * 5] = local
    # Idle support is the complete 121-point fan PMF, represented in the same
    # atom/residual layout with shift=0. Active residual counts never enter it.
    f = np.asarray(fan, float)
    idle_cat = np.rint(f * 4).astype(np.int64) + 123
    for j, atom in enumerate(ATOMS): idle_cat[f == atom] = j
    global_idle = np.bincount(idle_cat[idle], minlength=244).astype(float)
    if not global_idle.sum(): global_idle = np.bincount(idle_cat, minlength=244).astype(float)
    global_idle /= global_idle.sum()
    gc = _smooth(_hist(ctx[idle], idle_cat[idle], 10), global_idle)
    gh = _smooth(_hist(hi[idle], idle_cat[idle], size), global_idle)
    hc = _hist(hi[idle] * 10 + ctx[idle], idle_cat[idle], size * 10).reshape(size, 10, 244)
    local = _smooth(hc, .5 * gh[:, None, :] + .5 * gc[None, :, :]); local[0] = gc
    tables[:, 15:] = local
    tables = tables.reshape(size * 25, 244)
    np.testing.assert_allclose(tables.sum(axis=1), 1., atol=2e-15, rtol=0)
    assert np.isfinite(tables).all() and (tables >= 0).all()
    return {'households': vocab, 'pmf': tables}


def compiled_tables(model):
    pmf = model['pmf']; assert pmf.ndim == 2 and pmf.shape[1] == 244
    residual = pmf[:, 3:]
    np.testing.assert_allclose(residual.sum(axis=1), 1 - pmf[:, :3].sum(axis=1), atol=2e-15, rtol=0)
    return dict(model, cumulative=np.column_stack([np.zeros(len(pmf)), np.cumsum(residual, axis=1)]),
                moment=np.column_stack([np.zeros(len(pmf)), np.cumsum(residual * RESIDUAL, axis=1)]))


def household_index(vocab, values):
    values = np.asarray(values, dtype=np.int64); at = np.searchsorted(vocab, values)
    match = (at < len(vocab)) & (vocab[np.minimum(at, len(vocab) - 1)] == values)
    return np.where(match, at + 1, 0)


def quantile_affine(p, q, at):
    """Value and slope at an interior u of an unconditional quantile segment."""
    assert p.shape == at.shape and q.shape == (len(p), 3)
    alpha = np.divide(at - (1 - p), p, out=np.zeros_like(p), where=p > 0).clip(0, 1)
    k = np.searchsorted(LEVELS, alpha, side='right').clip(1, 4) - 1
    knots = np.column_stack([np.zeros(len(p)), q, np.full(len(p), 60.)]); row = np.arange(len(p))
    delta = LEVELS[k + 1] - LEVELS[k]
    slope_alpha = (knots[row, k + 1] - knots[row, k]) / delta
    active = (p > 0) & (at > 1 - p)
    value = knots[row, k] + slope_alpha * (alpha - LEVELS[k])
    slope_u = np.divide(slope_alpha, p, out=np.zeros_like(p), where=active)
    return np.where(active, value, 0.), np.where(active, slope_u, 0.)


def segments(pc, qc, ph, qh, hi, contexts):
    """Flatten only row/table indices, u weights and shift endpoints.

    No row x histogram tensor. Exact quantile knots plus runtime-bin crossings.
    """
    pc, ph = np.asarray(pc, float), np.asarray(ph, float)
    qc, qh = [np.sort(np.clip(v, 0, 60), axis=1) for v in [qc, qh]]
    n = len(pc); assert qc.shape == qh.shape == (n, 3)
    assert all(np.isfinite(v).all() for v in [pc, ph, qc, qh])
    assert ((pc >= 0) & (pc <= 1) & (ph >= 0) & (ph <= 1)).all()
    breaks = np.sort(np.column_stack([np.zeros(n), 1 - pc, 1 - .9 * pc, 1 - .7 * pc, 1 - .5 * pc,
                                     .5 * ph, .7 * ph, .9 * ph, ph, np.ones(n)]), axis=1)
    pieces = {k: [] for k in ['row', 'table', 'weight', 'lo', 'hi']}
    for j in range(breaks.shape[1] - 1):
        u0, u1 = breaks[:, j], breaks[:, j + 1]; valid = u1 > u0
        mid = u0 + (u1 - u0) / 2
        cv, cs = quantile_affine(pc, qc, mid); hv, hs = quantile_affine(ph, qh, 1 - mid)
        mode = (cv > 0).astype(np.int64) + 2 * (hv > 0)
        total_mid = cv + hv; slope = cs - hs
        raw0 = np.clip(total_mid + slope * (u0 - mid), 0, 120)
        raw1 = np.clip(total_mid + slope * (u1 - mid), 0, 120)
        width = raw1 - raw0
        cuts = [np.zeros(n), np.ones(n)]; cut_values = [raw0, raw1]
        for bound in [5., 15., 25., 30.]:
            fraction = np.divide(bound - raw0, width, out=np.zeros(n), where=width != 0).clip(0, 1)
            cuts.append(fraction)
            # The exact intersection is the named boundary. Re-evaluating
            # raw0+t*width can turn a capped30 atom into a tiny uniform span.
            cut_values.append(np.where(fraction <= 0, raw0, np.where(fraction >= 1, raw1, bound)))
        cuts = np.column_stack(cuts); order = np.argsort(cuts, axis=1, kind='stable')
        cuts = np.take_along_axis(cuts, order, axis=1)
        cut_values = np.take_along_axis(np.column_stack(cut_values), order, axis=1)
        for k in range(5):
            a, b = cuts[:, k], cuts[:, k + 1]; use = valid & (b > a)
            if not use.any(): continue
            s0, s1 = [np.clip(cut_values[:, t], 0, 30) for t in [k, k + 1]]
            center = (s0 + s1) / 2
            bins = np.searchsorted([5., 15., 25., 30.], center, side='right')
            table = hi * 25 + np.where(mode == 0, 15 + contexts, (mode - 1) * 5 + bins)
            row = np.flatnonzero(use)
            for name, value in [('row', row), ('table', table[use]), ('weight', ((u1 - u0) * (b - a))[use]),
                                ('lo', np.minimum(s0, s1)[use]), ('hi', np.maximum(s0, s1)[use])]: pieces[name].append(value)
    out = {name: np.concatenate(value) for name, value in pieces.items()}
    np.testing.assert_allclose(np.bincount(out['row'], weights=out['weight'], minlength=n), 1., atol=2e-15, rtol=0)
    assert ((out['lo'] >= 0) & (out['hi'] <= 30) & (out['hi'] >= out['lo'])).all()
    return out


def _count_residual(t, right):
    at = (np.asarray(t) + 30) * 4
    count = np.floor(at) + 1 if right else np.ceil(at)
    return count.clip(0, 241).astype(np.int64)


def kernel_cdf(tables, table, lo, hi, values, right=True):
    """CDF or left limit of atoms plus clip(Uniform(lo,hi)+R,0,30)."""
    pmf, cum, moment = [tables[k] for k in ['pmf', 'cumulative', 'moment']]
    width = hi - lo; flat = width == 0; residual = np.empty(len(table))
    k = _count_residual(values[flat] - lo[flat], right)
    residual[flat] = cum[table[flat], k]
    moving = ~flat
    if moving.any():
        ids = table[moving]; va, a, b, span = values[moving], lo[moving], hi[moving], width[moving]
        full = _count_residual(va - b, True); upper = _count_residual(va - a, True)
        partial = upper - full; r = cum[ids, full].copy()
        one = partial == 1
        if one.any():
            index = full[one]
            fraction = ((va[one] - a[one] - RESIDUAL[index]) / span[one]).clip(0, 1)
            r[one] += pmf[ids[one], index + 3] * fraction
        many = partial > 1
        if many.any():
            total = cum[ids[many], upper[many]] - cum[ids[many], full[many]]
            first = moment[ids[many], upper[many]] - moment[ids[many], full[many]]
            r[many] += ((va[many] - a[many]) * total - first) / span[many]
        residual[moving] = r
    ge = (lambda atom: values >= atom) if right else (lambda atom: values > atom)
    out = residual + sum(pmf[table, j] * ge(atom) for j, atom in enumerate(ATOMS))
    out = np.where(values < 0 if right else values <= 0, 0., out)
    out = np.where(values >= 30 if right else values > 30, 1., out)
    assert np.isfinite(out).all() and (out >= -2e-12).all() and (out <= 1 + 2e-12).all()
    return np.clip(out, 0, 1)


def mechanism_cdf(tables, piece, values, right=True):
    row = piece['row']
    v = kernel_cdf(tables, piece['table'], piece['lo'], piece['hi'], values[row], right)
    return np.bincount(row, weights=piece['weight'] * v, minlength=len(values)).clip(0, 1)


def positive_cdf(q, levels, values, right=True):
    knots = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q, 0, 30), axis=1), np.full(len(q), 30.)])
    alpha = np.array([0., *levels, 1.]); row = np.arange(len(q))
    k = ((values[:, None] >= knots) if right else (values[:, None] > knots)).sum(axis=1) - 1
    k = k.clip(0, knots.shape[1] - 2); a, b = knots[row, k], knots[row, k + 1]
    fraction = np.divide(values - a, b - a, out=np.zeros(len(q)), where=b > a).clip(0, 1)
    result = alpha[k] + fraction * (alpha[k + 1] - alpha[k])
    result = np.where(values < 0 if right else values <= 0, 0., result)
    return np.where(values >= 30 if right else values > 30, 1., result)


def s09_cdf(bp, bq, p, q, values, right=True):
    ge = (lambda atom: values >= atom) if right else (lambda atom: values > atom)
    base = (1 - bp) * ge(0) + bp * positive_cdf(bq, [.1, .3, .5], values, right)
    four = p[:, 0] * ge(0) + p[:, 1] * ge(5) + p[:, 2] * positive_cdf(q, [.1, .3, .5, .7, .9], values, right) + p[:, 3] * ge(30)
    return .25 * base + .75 * four


def mixed_median(tables, piece, bp, bq, p, q):
    """Fixed .5/.5 distribution mixture. All flat residual atoms are retained."""
    n = len(bp)
    def cdf(values, right=True): return .5 * mechanism_cdf(tables, piece, values, right) + .5 * s09_cdf(bp, bq, p, q, values, right)
    low, high = np.zeros(n), np.full(n, 30.)
    for _ in range(64):
        mid = (low + high) / 2; above = cdf(mid) >= .5
        high = np.where(above, mid, high); low = np.where(above, low, mid)
    # Locate nearby actual atom supports without row x residual tensors.
    atom = np.full(n, np.nan); distance = np.full(n, np.inf)
    def propose(rows, value, valid):
        d = np.abs(value - high[rows]); chosen = valid & (d < distance[rows])
        if chosen.any():
            rr = rows[chosen]; vv = value[chosen]; dd = d[chosen]
            # rows may repeat for segments. Sort by distance and retain closest.
            order = np.argsort(dd, kind='stable'); rr, vv, dd = rr[order], vv[order], dd[order]
            _, first = np.unique(rr, return_index=True); rr, vv, dd = rr[first], vv[first], dd[first]
            atom[rr] = vv; distance[rr] = dd
    rows = np.arange(n)
    for value in [np.zeros(n), np.full(n, 5.), np.full(n, 30.), *np.clip(bq, 0, 30).T, *np.clip(q, 0, 30).T]:
        propose(rows, value, np.ones(n, bool))
    flat = piece['lo'] == piece['hi']; rr = piece['row'][flat]; shift = piece['lo'][flat]; tt = piece['table'][flat]
    ix = np.rint((high[rr] - shift) * 4).astype(np.int64) + 120; valid = (ix >= 0) & (ix < 241); ix = ix.clip(0, 240)
    propose(rr, np.clip(shift + RESIDUAL[ix], 0, 30), valid & (tables['pmf'][tt, ix + 3] > 0))
    close = distance <= 1e-10; probe = np.where(close, atom, high)
    fl, fr = cdf(probe, False), cdf(probe, True)
    snap = close & (fl < .5) & (fr >= .5); high[snap] = atom[snap]
    high[cdf(np.zeros(n)) >= .5] = 0.
    assert np.isfinite(high).all() and ((high >= 0) & (high <= 30)).all()
    return high
