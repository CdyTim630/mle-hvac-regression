"""Seven-knot HVAC curves; original histogram and fan-CDF kernels unchanged.

Pure NumPy. Only the positive-energy inverse and its anti-rank integration
segments differ from the frozen three-quantile implementation.
"""
import numpy as np

LEVELS = np.array([0., .1, .3, .5, .7, .9, 1.])


def extend_quantiles(lower_raw, upper_raw):
    """Preserve the old decoded lower half; project only the two new knots."""
    lower_raw, upper_raw = np.asarray(lower_raw, float), np.asarray(upper_raw, float)
    assert lower_raw.ndim == 2 and lower_raw.shape[1] == 3
    assert upper_raw.shape == (len(lower_raw), 2)
    assert np.isfinite(lower_raw).all() and np.isfinite(upper_raw).all()
    lower = np.sort(np.clip(lower_raw, 0, 60), axis=1)
    upper = np.clip(upper_raw, 0, 60)
    q70 = np.maximum(lower[:, 2], upper[:, 0])
    q90 = np.maximum(q70, upper[:, 1])
    result = np.column_stack([lower, q70, q90])
    np.testing.assert_array_equal(result[:, :3], lower)
    assert (np.diff(result, axis=1) >= 0).all()
    return result


def linear_tail(lower_raw):
    """Synthetic null: insert .7/.9 knots on the old .5-to-60 straight line."""
    lower = np.sort(np.clip(np.asarray(lower_raw, float), 0, 60), axis=1)
    return np.column_stack([lower[:, 2] + .4*(60-lower[:, 2]), lower[:, 2] + .8*(60-lower[:, 2])])


def quantile_affine(p, q, at):
    assert p.shape == at.shape and q.shape == (len(p), 5)
    alpha = np.divide(at-(1-p), p, out=np.zeros_like(p), where=p > 0).clip(0, 1)
    k = np.searchsorted(LEVELS, alpha, side='right').clip(1, len(LEVELS)-1)-1
    knots = np.column_stack([np.zeros(len(p)), q, np.full(len(p), 60.)]); row = np.arange(len(p))
    slope_alpha = (knots[row, k+1]-knots[row, k])/(LEVELS[k+1]-LEVELS[k])
    active = (p > 0) & (at > 1-p)
    value = knots[row, k] + slope_alpha*(alpha-LEVELS[k])
    slope = np.divide(slope_alpha, p, out=np.zeros_like(p), where=active)
    return np.where(active, value, 0.), np.where(active, slope, 0.)


def segments(pc, qc, ph, qh, hi, contexts):
    """Exact transport segments for Qc(U)+Qh(1-U), including every bin root.

    q must already be lower-preserving monotone; sorting all five here would
    silently alter the old lower quantiles and is deliberately forbidden.
    """
    pc, ph, qc, qh = [np.asarray(v, float) for v in [pc, ph, qc, qh]]
    n = len(pc); assert ph.shape == (n,) and qc.shape == qh.shape == (n, 5)
    assert all(np.isfinite(v).all() for v in [pc, ph, qc, qh])
    assert ((pc >= 0) & (pc <= 1) & (ph >= 0) & (ph <= 1)).all()
    assert all(((q >= 0) & (q <= 60)).all() and (np.diff(q, axis=1) >= 0).all() for q in [qc, qh])
    hi, contexts = np.asarray(hi, int), np.asarray(contexts, int)
    assert hi.shape == contexts.shape == (n,) and (hi >= 0).all() and ((contexts >= 0) & (contexts < 10)).all()
    breaks = np.sort(np.column_stack([np.zeros(n), (1-pc[:, None])+pc[:, None]*LEVELS,
        ph[:, None]*(1-LEVELS), np.ones(n)]), axis=1)
    pieces = {k: [] for k in ['row', 'table', 'weight', 'lo', 'hi']}
    for j in range(breaks.shape[1]-1):
        u0, u1 = breaks[:, j], breaks[:, j+1]; valid = u1 > u0; mid = u0+(u1-u0)/2
        cv, cs = quantile_affine(pc, qc, mid); hv, hs = quantile_affine(ph, qh, 1-mid)
        mode = (cv > 0).astype(np.int64)+2*(hv > 0)
        total_mid, slope = cv+hv, cs-hs
        raw0 = np.clip(total_mid+slope*(u0-mid), 0, 120)
        raw1 = np.clip(total_mid+slope*(u1-mid), 0, 120); width = raw1-raw0
        cuts, values = [np.zeros(n), np.ones(n)], [raw0, raw1]
        for boundary in [5., 15., 25., 30.]:
            fraction = np.divide(boundary-raw0, width, out=np.zeros(n), where=width != 0).clip(0, 1)
            cuts.append(fraction)
            values.append(np.where(fraction <= 0, raw0, np.where(fraction >= 1, raw1, boundary)))
        cuts = np.column_stack(cuts); order = np.argsort(cuts, axis=1, kind='stable')
        cuts = np.take_along_axis(cuts, order, axis=1); values = np.take_along_axis(np.column_stack(values), order, axis=1)
        for k in range(5):
            a, b = cuts[:, k], cuts[:, k+1]; use = valid & (b > a)
            if not use.any(): continue
            s0, s1 = [np.clip(values[:, t], 0, 30) for t in [k, k+1]]
            bins = np.searchsorted([5., 15., 25., 30.], (s0+s1)/2, side='right')
            table = hi*25+np.where(mode == 0, 15+contexts, (mode-1)*5+bins); row = np.flatnonzero(use)
            for name, value in [('row', row), ('table', table[use]), ('weight', ((u1-u0)*(b-a))[use]),
                ('lo', np.minimum(s0, s1)[use]), ('hi', np.maximum(s0, s1)[use])]: pieces[name].append(value)
    out = {k: np.concatenate(v) for k, v in pieces.items()}
    np.testing.assert_allclose(np.bincount(out['row'], weights=out['weight'], minlength=n), 1., atol=2e-15, rtol=0)
    assert ((out['lo'] >= 0) & (out['hi'] <= 30) & (out['hi'] >= out['lo'])).all()
    return out
