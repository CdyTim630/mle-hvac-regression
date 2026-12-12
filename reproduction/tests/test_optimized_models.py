"""Mathematical and missing-data invariants for optimization candidates."""
import unittest
import numpy as np
import pandas as pd
from experiments.hurdle import mixture_median
from experiments.global_search import thermal_anchor


class OptimizedModelTests(unittest.TestCase):
    def test_zero_inflated_uniform_distribution_median(self):
        # A positive Uniform(0,10) has quantiles [1,3,5]. The exact mixture
        # median is 0 for p<=.5, otherwise 10*(1-.5/p).
        p=np.array([0.,.25,.5,.625,1.])
        q=np.tile([1.,3.,5.],(len(p),1))
        np.testing.assert_allclose(mixture_median(p,q,[.1,.3,.5]),[0,0,0,2,5])

    def test_median_is_monotone_in_operating_probability(self):
        p=np.linspace(0,1,101)
        q=np.tile([2.,7.,14.],(len(p),1))
        result=mixture_median(p,q,[.1,.3,.5])
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((np.diff(result)>=-1e-12).all())
        self.assertTrue((result[p<=.5]==0).all())

    def test_residual_anchor_is_finite_when_state_or_setpoints_missing(self):
        features=pd.DataFrame({"thermal_tau72_gain10_state":[70.,np.nan,np.nan],
                               "Indoor_CoolSetpoint":[75.,76.,np.nan],
                               "Indoor_HeatSetpoint":[65.,66.,np.nan]})
        np.testing.assert_allclose(thermal_anchor(features),[70.,71.,72.])


if __name__=="__main__":unittest.main()
