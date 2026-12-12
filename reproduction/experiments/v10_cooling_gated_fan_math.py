"""Variable-weight pure NumPy CDF; copied from frozen joint analytic decoder.

Only neural mixture weight changes, from scalar.25 to per-row.25*pCooling.
Original source remains immutable; independent scalar support inversion kept.
"""
import numpy as np
from experiments import v10_neural_conditional_joint as original
from experiments.v10_fan_support_gate import support_median
confidence, math, GRID = original.confidence, original.math, original.GRID
neural_cdf = original.neural_cdf

def gated_median(tables, piece, bp, bq, p, q, probability, weight, neural_weight):
    """Analytic CDF + 64 bisections, retaining every distribution's atoms.

    One externally supplied neural weight per row, bounded0..25percent.
    """
    n = len(bp); weight = np.asarray(weight, float)
    assert weight.shape == (n,) and np.isfinite(weight).all() and ((weight >= 0) & (weight <= .5)).all()
    pn = np.asarray(probability, float).copy()
    assert pn.shape == (n, 121) and np.isfinite(pn).all() and (pn >= 0).all() and (pn.sum(axis=1) > 0).all()
    pn /= pn.sum(axis=1, keepdims=True); cumulative = pn.cumsum(axis=1)
    neural_weight = np.asarray(neural_weight, float)
    assert neural_weight.shape == (n,) and np.isfinite(neural_weight).all()
    assert ((neural_weight >= 0) & (neural_weight <= .25)).all()
    zero = weight == 0
    fallback = support_median(bp, bq, p, q, probability, neural_weight) if zero.any() else None
    if zero.all():
        nnzero = neural_weight == 0
        if nnzero.any():
            control = confidence.weighted_median(tables, piece, bp, bq, p, q, weight)
            fallback[nnzero] = control[nnzero]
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
    nnzero = neural_weight == 0
    if nnzero.any():
        control = confidence.weighted_median(tables, piece, bp, bq, p, q, weight)
        high[nnzero] = control[nnzero]
    assert np.isfinite(high).all() and ((high >= 0) & (high <= 30)).all()
    return high

def scalar_oracle(pmf, piece, bp, bq, p, q, pn, weight, neural_weight):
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
        return neural_weight * neural + (1-neural_weight) * (weight * mechanism + (1 - weight) * (.25 * base + .75 * four))

    fr, fl = cdf(knots, True), cdf(knots, False)
    assert abs(fr[-1] - 1) <= 1e-12 and fl[0] == 0
    k = int(np.flatnonzero(fr >= .5)[0])
    if k == 0 or fl[k] <= .5 or fl[k] == fr[k-1]:
        return float(knots[k])
    return float(knots[k-1] + (.5 - fr[k-1]) / (fl[k] - fr[k-1]) * (knots[k] - knots[k-1]))
