"""Compact conditional6-class fan CDF; no per-segment244-way distributions.

Classes: explicit F0/F5/F30, residual R0/R.75, other. Only active segments
change. The old empirical other residual is normalized once per saved table.
"""
import numpy as np
from experiments import v10_conditional_confidence as confidence
old = confidence.math
MIX = .25
SPECIAL = np.array([0, 1, 2, 123, 126])


def labels(c, h, f):
    mode, bins, category = old.label_categories(c, h, f)
    classes = np.full(len(mode), 5, np.int64)
    for k, index in enumerate(SPECIAL): classes[category == index] = k
    return mode, bins, classes, category


def global_other(c, h, f):
    mode, _, classes, category = labels(c, h, f)
    take = (mode > 0) & (classes == 5)
    pmf = np.bincount(category[take], minlength=244).astype(float)
    if pmf.sum(): pmf /= pmf.sum()
    else: pmf[123] = 1.  # Explicit no-other-support fallback R0, not observed evidence.
    return pmf, int(take.sum())


def components(model, fallback):
    assert fallback.shape == (244,) and np.isfinite(fallback).all() and (fallback >= 0).all()
    np.testing.assert_allclose(fallback.sum(), 1., rtol=0, atol=2e-15)
    other_pmf = model['pmf'].copy(); other_pmf[:, SPECIAL] = 0.
    mass = other_pmf.sum(axis=1); positive = mass > 0
    other_pmf[positive] /= mass[positive, None]; other_pmf[~positive] = fallback
    return {'original': old.compiled_tables(model), 'other': old.compiled_tables({'pmf': other_pmf}),
        'other_original_mass': mass, 'global_other_fallback': fallback}


def point_residual_cdf(lo, hi, residual, values, right=True):
    width = hi-lo; moving = width > 0; result = np.empty(len(values))
    result[moving] = ((values[moving]-lo[moving]-residual)/width[moving]).clip(0, 1)
    atom = np.clip(lo[~moving]+residual, 0, 30)
    result[~moving] = values[~moving] >= atom if right else values[~moving] > atom
    result = np.where(values < 0 if right else values <= 0, 0., result)
    return np.where(values >= 30 if right else values > 30, 1., result)


def kernel_cdf(parts, table, lo, hi, probability, values, right=True, mixture=MIX):
    original = old.kernel_cdf(parts['original'], table, lo, hi, values, right)
    if mixture == 0: return original
    assert mixture == MIX
    active = table % 25 < 15
    if not active.any(): return original
    t, a, b, v, p = [x[active] for x in [table, lo, hi, values, probability]]
    assert p.shape == (active.sum(), 6) and np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1., rtol=0, atol=2e-12)
    ge = (lambda x: v >= x) if right else (lambda x: v > x)
    learned = p[:, 0]*ge(0)+p[:, 1]*ge(5)+p[:, 2]*ge(30)
    learned += p[:, 3]*point_residual_cdf(a, b, 0., v, right)
    learned += p[:, 4]*point_residual_cdf(a, b, .75, v, right)
    learned += p[:, 5]*old.kernel_cdf(parts['other'], t, a, b, v, right)
    original[active] = (1-mixture)*original[active]+mixture*learned
    original = np.where(values < 0 if right else values <= 0, 0., original)
    original = np.where(values >= 30 if right else values > 30, 1., original)
    assert np.isfinite(original).all() and (original >= -2e-12).all() and (original <= 1+2e-12).all()
    return original.clip(0, 1)


def mechanism_cdf(parts, piece, probability, values, right=True, mixture=MIX):
    row = piece['row']
    kernel = kernel_cdf(parts, piece['table'], piece['lo'], piece['hi'], probability, values[row], right, mixture)
    return np.bincount(row, weights=piece['weight']*kernel, minlength=len(values)).clip(0, 1)


def weighted_median(parts, piece, probability, bp, bq, p, q, weight, mixture=MIX):
    if mixture == 0: return confidence.weighted_median(parts['original'], piece, bp, bq, p, q, weight)
    assert mixture == MIX
    n = len(bp); weight = np.asarray(weight, float)
    assert weight.shape == (n,) and np.isfinite(weight).all() and ((weight >= 0) & (weight <= .5)).all()
    zero = weight == 0
    fallback = confidence.parent.legacy_functions()['pooled_median'](bp, bq, p, q) if zero.any() else None
    if zero.all(): return fallback
    def cdf(values, right=True):
        return weight*mechanism_cdf(parts, piece, probability, values, right)+(1-weight)*old.s09_cdf(bp,bq,p,q,values,right)
    low, high = np.zeros(n), np.full(n, 30.)
    for _ in range(64):
        mid=(low+high)/2; above=cdf(mid)>=.5
        high=np.where(above,mid,high); low=np.where(above,low,mid)
    atom=np.full(n,np.nan); distance=np.full(n,np.inf)
    def propose(rows,value,valid):
        d=np.abs(value-high[rows]);chosen=valid&(d<distance[rows])
        if chosen.any():
            rr,vv,dd=rows[chosen],value[chosen],d[chosen]
            order=np.argsort(dd,kind='stable');rr,vv,dd=rr[order],vv[order],dd[order]
            _,first=np.unique(rr,return_index=True);rr,vv,dd=rr[first],vv[first],dd[first]
            atom[rr]=vv;distance[rr]=dd
    rows=np.arange(n)
    for value in [np.zeros(n),np.full(n,5.),np.full(n,30.),*np.clip(bq,0,30).T,*np.clip(q,0,30).T]:
        propose(rows,value,np.ones(n,bool))
    flat=piece['lo']==piece['hi'];rr=piece['row'][flat];shift=piece['lo'][flat];tt=piece['table'][flat];pp=probability[flat]
    ix=np.rint((high[rr]-shift)*4).astype(np.int64)+120;valid=(ix>=0)&(ix<241);ix=ix.clip(0,240)
    active=tt%25<15
    support=(parts['original']['pmf'][tt,ix+3]>0)
    support|=active&(pp[:,5]>0)&(parts['other']['pmf'][tt,ix+3]>0)
    support|=active&(pp[:,3]>0)&(ix==120)
    support|=active&(pp[:,4]>0)&(ix==123)
    propose(rr,np.clip(shift+old.RESIDUAL[ix],0,30),valid&support)
    close=distance<=1e-10;probe=np.where(close,atom,high)
    fl,fr=cdf(probe,False),cdf(probe,True);snap=close&(fl<.5)&(fr>=.5);high[snap]=atom[snap]
    high[cdf(np.zeros(n))>=.5]=0.
    if zero.any(): high[zero]=fallback[zero]
    assert np.isfinite(high).all() and ((high>=0)&(high<=30)).all()
    return high
