"""Synthetic full244-PMF scalar oracle for the compact6-class CDF."""
from pathlib import Path
import hashlib
import importlib.util
import sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from experiments import v10_conditional_atoms_math as compact

ORACLE = ROOT/'experiments/results/optimization_v10/fan_conditional/audit_saved.py'
ORACLE_SHA = '254305b43c96181cfb281083d7c48e65a20f5ee529f3a5e22da982e716002d31'
assert hashlib.sha256(ORACLE.read_bytes()).hexdigest()==ORACLE_SHA
spec=importlib.util.spec_from_file_location('conditional_atoms_frozen_scalar_oracle',ORACLE)
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)


def explicit_other(pmf,fallback):
    result=pmf.copy()
    for j in [0,1,2,123,126]:result[j]=0.
    return result/result.sum() if result.sum() else fallback.copy()


def explicit_pmf(original,probability,fallback,active):
    if not active:return original.copy()
    learned=probability[5]*explicit_other(original,fallback)
    for j,k in enumerate([0,1,2,123,126]):learned[k]+=probability[j]
    return .75*original+.25*learned


def run():
    rng=np.random.default_rng(20261016);n=24
    pmf=rng.dirichlet(np.ones(244),size=50)
    for j,index in enumerate([0,1,2,123,126]):pmf[j]=0.;pmf[j,index]=1.
    fallback=np.zeros(244);fallback[135]=1.
    parts=compact.components({'pmf':pmf,'households':np.array([7])},fallback)
    for i in range(len(pmf)):
        np.testing.assert_array_equal(parts['other']['pmf'][i],explicit_other(pmf[i],fallback))
    for c,h,f,expect in [([2,5,30,6,6,6],[0]*6,[0,5,30,6,6.75,8],[0,1,2,3,4,5])]:
        _,_,classes,_=compact.labels(c,h,f);np.testing.assert_array_equal(classes,expect)
    empty,count=compact.global_other(np.array([1.]),np.array([0.]),np.array([1.]));assert count==0 and empty[123]==1 and empty.sum()==1
    provided,count=compact.global_other(np.array([1.]),np.array([0.]),np.array([3.]));assert count==1 and provided[131]==1
    pc,ph,bp=rng.random((3,n));pc[:4]=[0,1,0,1];ph[:4]=[0,0,1,1]
    qc,qh=rng.uniform(0,60,(2,n,3));qc[1]=0;qh[2]=60;qc[3]=60;qh[3]=60
    piece=compact.old.segments(pc,qc,ph,qh,rng.integers(0,2,n),rng.integers(0,10,n))
    probability=rng.dirichlet(np.ones(6),size=len(piece['row']))
    active=piece['table']%25<15
    # Expanded distributions are only a tiny synthetic oracle, never runtime.
    expanded=np.array([explicit_pmf(pmf[t],p,fallback,a) for t,p,a in zip(piece['table'],probability,active)])
    scalar_pieces=[[(j,float(piece['weight'][j]),float(piece['lo'][j]),float(piece['hi'][j])) for j in np.flatnonzero(piece['row']==i)] for i in range(n)]
    max_cdf=0.
    for value in [-1.,0.,.25,5.,6.875,15.,29.75,30.,31.]:
        v=np.full(n,value)
        for right in [False,True]:
            actual=compact.mechanism_cdf(parts,piece,probability,v,right)
            expected=np.array([oracle.mechanism_cdf(expanded,s,value,right) for s in scalar_pieces])
            max_cdf=max(max_cdf,float(abs(actual-expected).max()));np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=0)
    idle=~active
    for right in [False,True]:
        values=rng.uniform(-2,32,len(active))
        vector=compact.kernel_cdf(parts,piece['table'],piece['lo'],piece['hi'],probability,values,right)
        original=compact.old.kernel_cdf(parts['original'],piece['table'],piece['lo'],piece['hi'],values,right)
        np.testing.assert_array_equal(vector[idle],original[idle])
        np.testing.assert_array_equal(compact.kernel_cdf(parts,piece['table'],piece['lo'],piece['hi'],probability,values,right,mixture=0),original)
    bq=rng.uniform(0,30,(n,3));q=rng.uniform(0,30,(n,5));p=rng.dirichlet(np.ones(4),size=n);weight=np.resize([0.,.1,.3,.49],n)
    actual=compact.weighted_median(parts,piece,probability,bp,bq,p,q,weight)
    original=compact.confidence.weighted_median(parts['original'],piece,bp,bq,p,q,weight)
    np.testing.assert_array_equal(actual[weight==0],original[weight==0])
    np.testing.assert_array_equal(compact.weighted_median(parts,piece,probability,bp,bq,p,q,weight,mixture=0),original)
    max_median=0.;nonunique=0
    for i in range(n):
        def cdf(v,right=True):return weight[i]*oracle.mechanism_cdf(expanded,scalar_pieces[i],v,right)+(1-weight[i])*oracle.old_cdf(bp[i],bq[i],p[i],q[i],v,right)
        lo,hi=0.,30.
        for _ in range(64):
            mid=(lo+hi)/2
            if cdf(mid)>=.5:hi=mid
            else:lo=mid
        error=abs(actual[i]-hi);max_median=max(max_median,error)
        if error>2e-9:
            assert abs(cdf((hi+actual[i])/2)-.5)<=2e-12;nonunique+=1
        assert cdf(max(0.,actual[i]-2e-9),False)<=.5+2e-12 and cdf(min(30.,actual[i]+2e-9))>=.5-2e-12
    # New off-grid atom absent from original PMF: .75 residual at shift6.125.
    pm=np.zeros((25,244));pm[:,123]=1.;pa=compact.components({'pmf':pm},fallback)
    pe={'row':np.array([0]),'table':np.array([0]),'lo':np.array([6.125]),'hi':np.array([6.125]),'weight':np.array([1.])}
    pr=np.zeros((1,6));pr[0,4]=1.;bp0=np.array([1.]);bq0=np.full((1,3),30.);p0=np.array([[0.,0.,0.,1.]]);q0=np.full((1,5),30.)
    out=compact.weighted_median(pa,pe,pr,bp0,bq0,p0,q0,np.array([.5]))
    np.testing.assert_array_equal(out,[6.875])
    for right in [False,True]:
        boundary=compact.kernel_cdf(pa,np.array([0]),np.array([-3.]),np.array([35.]),pr,np.array([0. if not right else 30.]),right)
        np.testing.assert_array_equal(boundary,[0. if not right else 1.])
    return {'passed':True,'synthetic_only':True,'class_priority_and_other_fallbacks_exact':True,
        'scalar_full244_PMF_CDF_max_difference':max_cdf,'scalar_median_max_difference':max_median,'nonunique_half_intervals':nonunique,
        'idle_and_zero_new_mixture_exact_original':True,'zero_confidence_weight_exact_S10':True,
        'new_flat_offgrid_atom6_875_retained':True,'zero_left_and_30_right_exact':True,
        'p0_p1_zero_and_cap_quantiles_unknown_household_included':True,'oracle_sha256':ORACLE_SHA}


if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
