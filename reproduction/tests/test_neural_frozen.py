"""Guard the frozen neural fit/predict boundary with small CPU fixtures."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.neural_frozen import fit_predict,ROOT
from train_hvac import TARGETS,CATEGORICAL


def fixture():
    k=np.arange(32);house=k%2+1
    raw=pd.DataFrame({'id':k+1,'timestamp':pd.Timestamp('2017-01-01',tz='UTC')+pd.to_timedelta(k//2*30,unit='min'),'household_id':house})
    x=pd.DataFrame({'Indoor_CoolSetpoint':74+k*.01,'Indoor_HeatSetpoint':64+k*.01,
                    'Outdoor_Temperature':50+k*.3,'household_id':house,'schedule_code':k%3,
                    'schedule_kind':k%3,'thermal_tau72_gain10_state':69+k*.02})
    x.loc[3,'Outdoor_Temperature']=np.nan
    raw[TARGETS[0]]=70+k*.02;raw[TARGETS[1]]=np.maximum(k*.2-3,0)
    raw[TARGETS[2]]=np.maximum(3-k*.1,0);raw[TARGETS[3]]=house+1.
    spec=json.loads((ROOT/'experiments/recipes/neural_frozen_v1.json').read_text())
    spec.update(device='cpu',epochs=2,learning_rates=[.001,.0005],batch_size=8,predict_batch_size=8,
                features=x.columns.tolist(),numeric_features=[c for c in x if c not in CATEGORICAL],
                architecture={'width':8,'depth':1,'dropout':0.})
    return raw.iloc[:24].reset_index(drop=True),raw.iloc[24:].reset_index(drop=True),x.iloc[:24].reset_index(drop=True),x.iloc[24:].reset_index(drop=True),spec


class FrozenNeuralGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.path=Path(cls.temp.name)/'model'
        cls.fit,cls.valid,cls.X,cls.XV,cls.spec=fixture()
        cls.prediction=fit_predict(cls.fit,cls.valid,cls.X,cls.XV,cls.path,cls.spec,feature_signature='fixture-v1')

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_reload_ignores_validation_labels_and_never_trains(self):
        valid=self.valid.copy();valid[TARGETS]=np.nan
        before=(self.path/'model.pt').stat().st_mtime_ns
        with patch('torch.optim.AdamW',side_effect=AssertionError('Predict-only may not train')):
            actual=fit_predict(self.fit,valid,self.X,self.XV,self.path,self.spec,True,'fixture-v1')
        np.testing.assert_allclose(actual,self.prediction,rtol=0,atol=1e-6)
        self.assertEqual(before,(self.path/'model.pt').stat().st_mtime_ns)
        self.assertTrue(np.isfinite(actual).all())
        self.assertTrue((actual[:,1:]>=0).all())

    def test_validation_covariates_do_not_affect_scaler_or_vocabulary(self):
        changed=self.XV.copy();changed['Outdoor_Temperature']=1e9
        changed[CATEGORICAL]=999
        valid=self.valid.copy();valid[TARGETS]=1e8
        destination=Path(self.temp.name)/'perturbed_valid'
        actual=fit_predict(self.fit,valid,self.X,changed,destination,self.spec,feature_signature='fixture-v1')
        with np.load(self.path/'preprocessing.npz') as a,np.load(destination/'preprocessing.npz') as b:
            np.testing.assert_array_equal(a['means'],b['means']);np.testing.assert_array_equal(a['scales'],b['scales'])
        vocabulary=json.loads((destination/'vocabulary.json').read_text())
        self.assertTrue(all(999 not in values for values in vocabulary.values()))
        self.assertTrue(np.isfinite(actual).all())

    def test_predict_only_rejects_missing_changed_or_corrupt_cache(self):
        changed=self.fit.copy();changed.loc[0,TARGETS[0]]+=1
        cases=[(self.fit,self.path/'missing',self.spec,'fixture-v1'),(changed,self.path,self.spec,'fixture-v1'),
               (self.fit,self.path,self.spec,'fixture-v2')]
        altered=copy.deepcopy(self.spec);altered['seed']+=1
        cases.append((self.fit,self.path,altered,'fixture-v1'))
        corrupt=Path(self.temp.name)/'corrupt';shutil.copytree(self.path,corrupt)
        with (corrupt/'model.pt').open('ab') as stream:stream.write(b'corruption')
        cases.append((self.fit,corrupt,self.spec,'fixture-v1'))
        with patch('torch.optim.AdamW',side_effect=AssertionError('Predict-only may not train')):
            for fit,path,spec,signature in cases:
                with self.subTest(path=str(path),signature=signature):
                    with self.assertRaises(ValueError):fit_predict(fit,self.valid,self.X,self.XV,path,spec,True,signature)

    def test_prediction_rows_preserve_requested_order(self):
        order=[7,0,3,1,6,2,5,4]
        valid=self.valid.iloc[order].reset_index(drop=True);xv=self.XV.iloc[order].reset_index(drop=True)
        actual=fit_predict(self.fit,valid,self.X,xv,self.path,self.spec,True,'fixture-v1')
        np.testing.assert_allclose(actual,self.prediction[order],rtol=0,atol=1e-6)
        with self.assertRaises(ValueError):
            fit_predict(self.fit,valid.set_axis(range(100,108)),self.X,xv,self.path,self.spec,True,'fixture-v1')


if __name__=='__main__':unittest.main()
