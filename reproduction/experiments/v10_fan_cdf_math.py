"""Pure NumPy copy of independently audited v9 neural/discrete CDF pooling.

Kept separate so non-neural models never load Torch/LightGBM runtimes.
"""
import numpy as np
GRID=np.arange(121,dtype=float)/4

def quantile_cdf(q, levels, x, right):
    # Integrate each linear quantile segment, including zero-width atoms.
    knots = np.column_stack([np.zeros(len(q)), np.sort(q.clip(0, 30), axis=1), np.full(len(q), 30.)])
    da = np.diff([0., *levels, 1.])
    result = np.zeros_like(x)
    for j, mass in enumerate(da):
        lo, hi = knots[:, j, None], knots[:, j+1, None]
        width = hi-lo
        frac = np.divide(x-lo, width, out=np.zeros_like(x), where=width > 0).clip(0, 1)
        atom = (x >= lo) if right else (x > lo)
        result += mass*np.where(width > 0, frac, atom)
    return result

def mix_median(bp, bq, p, q, neural, neural_weight=.25):
    result = np.empty(len(p))
    for start in range(0, len(p), 1500):
        sl = slice(start, start+1500)
        nbp, nbq, np4, nq, pn = bp[sl], bq[sl], p[sl], q[sl], neural[sl].astype(float)
        pn /= pn.sum(axis=1, keepdims=True)
        cum = pn.cumsum(axis=1)
        n = len(pn)
        x = np.sort(np.column_stack([np.broadcast_to(GRID, (n, 121)), nbq.clip(0, 30), nq.clip(0, 30)]), axis=1)
        rows = np.arange(n)[:, None]
        def evaluate(right):
            indicator = (lambda a: x >= a) if right else (lambda a: x > a)
            base = (1-nbp[:, None])*indicator(0)+nbp[:, None]*quantile_cdf(nbq, [.1, .3, .5], x, right)
            four = np4[:, 0, None]*indicator(0)+np4[:, 1, None]*indicator(5)+np4[:, 3, None]*indicator(30)
            four += np4[:, 2, None]*quantile_cdf(nq, [.1, .3, .5, .7, .9], x, right)
            index = (np.floor(x*4) if right else np.ceil(x*4)-1).astype(int)
            discrete = np.where(index < 0, 0., cum[rows, index.clip(0, 120)])
            return (1-neural_weight)*(.25*base+.75*four)+neural_weight*discrete
        fr, fl = evaluate(True), evaluate(False)
        assert (fr[:, -1] >= .5).all()
        ix = np.argmax(fr >= .5, axis=1); previous = np.maximum(0, ix-1); r = np.arange(n)
        lo, hi = x[r, previous], x[r, ix]
        flo, fhi = fr[r, previous], fl[r, ix]
        fraction = np.divide(.5-flo, fhi-flo, out=np.zeros(n), where=fhi > flo).clip(0, 1)
        interpolate = (ix > 0) & (fhi >= .5) & (fhi > flo)
        result[sl] = np.where(interpolate, lo+fraction*(hi-lo), hi)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 30)).all()
    return result
