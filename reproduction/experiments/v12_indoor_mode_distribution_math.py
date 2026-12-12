"""Pure NumPy HVAC-mode weights and conditional indoor-mixture CDF inversion."""
import numpy as np

LEVELS = np.array([0., .1, .3, .5, .7, .9, 1.])
SPANS_TENTHS = np.array([1., 2., 2., 2., 2., 1.])


def mode_weights(pc, qc, ph, qh):
    """Counter-rank joint mode masses, including extra quantile-zero atoms.

    Original C/H curves have a hurdle atom and positive-quantile knots at
    alpha=0,.1,.3,.5,1, with endpoint values 0 and 60. A zero flat interval
    of the nominal positive curve also belongs to the zero-energy mode.
    """
    positive = []
    for p, q in [(pc, qc), (ph, qh)]:
        p, q = np.asarray(p, float), np.asarray(q, float)
        assert p.ndim == 1 and q.shape == (len(p), 3)
        assert np.isfinite(p).all() and np.isfinite(q).all()
        assert ((p >= 0) & (p <= 1)).all()
        q = np.sort(np.clip(q, 0., 60.), axis=1)
        zero_alpha = np.max(np.where(q == 0., [.1, .3, .5], 0.), axis=1)
        positive.append(p * (1. - zero_alpha))
    c, h = positive
    assert c.shape == h.shape
    w = np.column_stack([np.maximum(1. - c - h, 0.),
                         np.minimum(c, 1. - h),
                         np.minimum(h, 1. - c),
                         np.maximum(c + h - 1., 0.)])
    assert np.isfinite(w).all() and (w >= 0.).all()
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=4e-16, rtol=0)
    return w / w.sum(axis=1, keepdims=True)


def knots(raw, lower, upper):
    raw = np.asarray(raw, dtype=float)
    assert raw.ndim == 3 and raw.shape[1:] == (4, 5)
    assert np.isfinite(raw).all() and np.isfinite([lower, upper]).all()
    assert lower <= upper
    q = np.sort(np.clip(raw, lower, upper), axis=2)
    return np.concatenate([np.full((*q.shape[:2], 1), lower), q,
                           np.full((*q.shape[:2], 1), upper)], axis=2)


def cdf(k, weights, values, right=True):
    """CDF of a mixture of four piecewise-linear quantile pushforwards.

    Flat quantile intervals are point masses. Nonflat intervals are uniform
    distributions. Integer tenths encode the fixed probability increments.
    """
    k, w, v = np.asarray(k, float), np.asarray(weights, float), np.asarray(values, float)
    n = len(v)
    assert k.shape == (n, 4, 7) and w.shape == (n, 4)
    assert np.isfinite(k).all() and np.isfinite(w).all() and np.isfinite(v).all()
    assert (np.diff(k, axis=2) >= 0).all() and (w >= 0).all()
    result = np.zeros(n)
    for mode in range(4):
        subtotal = np.zeros(n)
        for j, mass in enumerate(SPANS_TENTHS):
            a, b = k[:, mode, j], k[:, mode, j + 1]
            width = b - a
            uniform = np.divide(v - a, width, out=np.zeros(n), where=width > 0).clip(0., 1.)
            atom = (v >= a) if right else (v > a)
            subtotal += mass * np.where(width == 0., atom, uniform)
        result += w[:, mode] * (subtotal / 10.)
    # Domain endpoints are explicit, including a completely degenerate fit.
    result = np.where(v < k[:, 0, 0] if right else v <= k[:, 0, 0], 0., result)
    result = np.where(v >= k[:, 0, -1] if right else v > k[:, 0, -1], 1., result)
    assert ((result >= -2e-15) & (result <= 1. + 2e-15)).all()
    return result.clip(0., 1.)


def median(raw, weights, lower, upper, batch_size=2048):
    """Lower generalized mixture median via all knots and linear interpolation.

    This integrates full conditional CDFs; it does not average conditional
    medians. Every atom is represented by a knot, including repeated knots.
    """
    raw, weights = np.asarray(raw, float), np.asarray(weights, float)
    assert raw.ndim == 3 and raw.shape[1:] == (4, 5)
    assert weights.shape == raw.shape[:2]
    assert np.isfinite(weights).all() and (weights >= 0.).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=5e-16, rtol=0)
    result = np.empty(len(raw))
    for first in range(0, len(raw), batch_size):
        sl = slice(first, first + batch_size)
        k, w = knots(raw[sl], lower, upper), weights[sl]
        support = np.sort(k.reshape(len(k), 28), axis=1)
        right_cdf = np.column_stack([cdf(k, w, support[:, j]) for j in range(28)])
        assert (np.diff(right_cdf, axis=1) >= -2e-15).all()
        crossing = right_cdf >= .5
        assert crossing.any(axis=1).all()
        at = np.argmax(crossing, axis=1); row = np.arange(len(k))
        hi = support[row, at]
        before = np.maximum(at - 1, 0)
        lo = support[row, before]
        f_lo = right_cdf[row, before]
        f_hi_left = cdf(k, w, hi, right=False)
        continuous = (at > 0) & (hi > lo) & (f_hi_left >= .5) & (f_hi_left > f_lo)
        fraction = np.divide(.5 - f_lo, f_hi_left - f_lo,
                             out=np.zeros(len(k)), where=continuous).clip(0., 1.)
        value = np.where(continuous, lo + fraction * (hi - lo), hi)
        assert np.isfinite(value).all()
        assert (cdf(k, w, value) >= .5 - 2e-13).all()
        assert (cdf(k, w, value, right=False) <= .5 + 2e-13).all()
        result[sl] = value
    return result
