"""Synthetic guards for immutable existing fan controls; no model fitting."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class ExistingFanFoldTests(unittest.TestCase):
    def recipes(self):
        from experiments import fan_existing_fold_check as check
        source = {"kind":"hurdle","target":"fan_energy","anchor":"none","features":["x"],
                  "categorical_features":[],"levels":[.1,.3,.5],
                  "rounds":{"classifier":5,"0.1":5,"0.3":5,"0.5":5},"parameters":{"num_leaves":4}}
        baseline={"components":{check.BASE_KEY:copy.deepcopy(source),check.THERMAL_KEY:copy.deepcopy(source)},
                  "targets":{t:{"members":[]} for t in check.runner.core.TARGETS},"energy_quantum":.25,
                  "neural":{"weights":[0,0,0,0]}}
        baseline["targets"]["fan_energy"]={"members":[{"component":check.BASE_KEY,"weight":.5},
            {"component":check.THERMAL_KEY,"weight":.5}],"cap":30}
        candidate=copy.deepcopy(baseline)
        key="fan_energy__three_mass"
        spec=copy.deepcopy(source)
        spec.update(kind="fan_three_mass",levels=check.LEVELS,
                    rounds={k:5 for k in ["classifier",*map(str,check.LEVELS)]})
        candidate["components"][key]=spec
        candidate["targets"]["fan_energy"]["members"][1]["component"]=key
        return baseline,candidate,key

    def test_candidate_scope_and_labels_are_protected(self):
        from experiments import fan_existing_fold_check as check
        baseline,candidate,key=self.recipes()
        self.assertEqual(check.validate_candidate(baseline,candidate),key)
        for field,value in [("num_class",3),("objective","multiclass")]:
            wrong=copy.deepcopy(candidate);wrong["components"][key]["parameters"][field]=value
            with self.assertRaises(AssertionError):check.validate_candidate(baseline,wrong)
        wrong=copy.deepcopy(candidate);wrong["components"][check.BASE_KEY]["rounds"]["classifier"]+=1
        with self.assertRaises(AssertionError):check.validate_candidate(baseline,wrong)
        fit=pd.DataFrame({"id":[1,2],"fan_energy":[0.,30.]})
        valid=pd.DataFrame({"id":[10,11],"household_id":[1,2],"fan_energy":[999.,-1.],"heating_energy":[4.,5.]})
        x=pd.DataFrame({"x":[1.,2.]})
        with tempfile.TemporaryDirectory() as tmp:
            def only_new(spec,fit_arg,valid_arg,xx,xv,destination,signature,threads,prior):
                self.assertEqual(spec["kind"],"fan_three_mass")
                self.assertFalse(set(check.runner.core.TARGETS)&set(valid_arg))
                self.assertEqual(prior,[])
                self.assertTrue(destination.is_relative_to(Path(tmp)))
                return np.array([0.,30.])
            with patch.object(check.check,"fit_component",side_effect=only_new) as called:
                pred=check.fit_candidate_only(key,candidate["components"][key],fit,valid,x,x,Path(tmp),{},1)
                self.assertEqual(called.call_count,1)
                np.testing.assert_array_equal(pred,[0.,30.])

    def test_modern_manifest_ids_and_reconstruction_are_enforced(self):
        from experiments import fan_existing_fold_check as check
        baseline,_,_=self.recipes();spec=baseline["components"][check.BASE_KEY]
        fit=pd.DataFrame({"id":[1,2],"fan_energy":[0.,30.]})
        valid=pd.DataFrame({"id":[10,11]});signature={"source":"test"}
        p=np.array([.3,.9]);q=np.array([[1.,2.,3.],[4.,5.,6.]])
        pred=check.runner.mixture_median(p,q,spec["levels"])
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"manifest.json").write_text(json.dumps(check.check.manifest(spec,fit,signature)))
            for name,values in [("prediction_ids",valid.id),("probability",p),("quantiles",q),("predictions",pred)]:np.save(d/f"{name}.npy",values)
            for name in ["classifier.txt","q0.1.txt","q0.3.txt","q0.5.txt"]:(d/name).write_text("synthetic model placeholder")
            with patch.object(check,"inspect_model",return_value=object()):
                actual,provenance=check.read_modern_component(d,spec,fit,valid,signature)
                np.testing.assert_array_equal(actual,pred)
                self.assertTrue(provenance["manifest_exact_match"])
                wrong=valid.copy();wrong.id+=1
                with self.assertRaises(AssertionError):check.read_modern_component(d,spec,fit,wrong,signature)
                bad=fit.copy();bad.fan_energy+=.25
                with self.assertRaises(AssertionError):check.read_modern_component(d,spec,bad,valid,signature)

    def test_postprocessing_and_training_periods(self):
        from experiments import fan_existing_fold_check as check
        baseline,candidate,key=self.recipes()
        values={check.BASE_KEY:np.array([0.,40.,.25]),check.THERMAL_KEY:np.array([0.,10.,.25]),
                key:np.array([0.,40.,0.])}
        np.testing.assert_array_equal(check.finalized(candidate,values),[0.,30.,0.])
        raw=pd.DataFrame({"id":range(1,7),"household_id":[1,1,1,1,1,1],"fan_energy":[0.,1.,2.,3.,4.,5.],
                          "timestamp":pd.to_datetime(["2017-02-01","2017-03-01","2017-04-01","2017-07-01","2017-08-01","2017-10-01"],utc=True)})
        x=pd.DataFrame({"x":np.arange(6.)})
        fit,valid,_,_=check.split(raw,x,"march")
        self.assertEqual(fit.id.tolist(),[1]);self.assertEqual(valid.id.tolist(),[2])
        fit,valid,_,_=check.split(raw,x,"august")
        self.assertEqual(fit.id.tolist(),[1,2,3,4]);self.assertEqual(valid.id.tolist(),[5])
        fit,valid,_,_=check.split(raw,x,"winter")
        self.assertEqual(fit.id.tolist(),[3,4,5]);self.assertEqual(valid.id.tolist(),[1])


if __name__=="__main__":unittest.main()
