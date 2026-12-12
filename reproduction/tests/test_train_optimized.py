"""Small invariant tests; no competition data or long training jobs are needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import train_optimized as runner


class ComponentPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.fit = pd.DataFrame({"id": np.arange(16), "indoor_temperature": np.arange(16) / 3 + 65,
                                 "heating_energy": [0, 0, 1, 2, 0, 3, 1, 0, 2, 4, 0, 1, 3, 0, 2, 5]})
        self.valid = pd.DataFrame({"id": [101, 102, 103], "indoor_temperature": [66., 70., 73.],
                                   "heating_energy": [0., 2., 4.]})
        self.x = pd.DataFrame({"x": np.arange(16, dtype=float), "unused": np.arange(16) * 100})
        self.xv = pd.DataFrame({"x": [1., 5., 12.], "unused": [1000., -100., 0.]})
        self.signature = {"raw_data": "tiny-fixed-dataset-v1", "feature_code": "tiny-v1"}

    def tearDown(self):
        self.temp.cleanup()

    def spec(self, kind="lgb"):
        parameters = dict(objective="regression_l1", learning_rate=.1, num_leaves=3,
                          min_data_in_leaf=1, verbosity=-1, deterministic=True,
                          force_col_wise=True, seed=17, num_threads=1)
        return dict(kind=kind, target="indoor_temperature" if kind == "lgb" else "heating_energy",
                    features=["x"], parameters=parameters, anchor="none", categorical_features=[],
                    rounds=5 if kind == "lgb" else {"classifier": 5, "0.1": 4, "0.3": 4, "0.5": 4},
                    levels=[.1, .3, .5])

    def run_component(self, kind="lgb", predict_only=False, fit=None, valid=None, xv=None):
        return runner.component_prediction(self.spec(kind), self.fit if fit is None else fit,
                                           self.valid if valid is None else valid, self.x,
                                           self.xv if xv is None else xv,
                                           self.directory / kind, threads=1,
                                           predict_only=predict_only, feature_signature=self.signature)

    def test_roundtrip_reuses_models_and_does_not_consume_validation_labels(self):
        for kind in ["lgb", "hurdle"]:
            with self.subTest(kind=kind):
                first = self.run_component(kind)
                poisoned = self.valid.copy()
                poisoned[["indoor_temperature", "heating_energy"]] = [1e9, -1e9]
                reordered_features = self.xv[["unused", "x"]].copy()
                reordered_features["unused"] = np.nan
                with patch.object(runner.lgb, "train", side_effect=AssertionError("Unexpected retraining")):
                    second = self.run_component(kind, True, valid=poisoned, xv=reordered_features)
                np.testing.assert_allclose(first, second, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(np.load(self.directory / kind / "prediction_ids.npy"), self.valid.id)
                self.assertTrue(np.isfinite(second).all())
                if kind == "hurdle":
                    self.assertTrue((second >= 0).all())

    def test_changed_training_labels_reject_predict_only_cache(self):
        self.run_component()
        changed = self.fit.copy()
        changed["indoor_temperature"] += 1
        with patch.object(runner.lgb, "train", side_effect=AssertionError("Unexpected retraining")):
            with self.assertRaises(ValueError):
                self.run_component(predict_only=True, fit=changed)

    def test_thermal_residual_offset_is_restored_with_missing_covariate_fallback(self):
        fit = self.fit.copy()
        xx = self.x.copy()
        xx["thermal_tau72_gain10_state"] = 65 + np.arange(len(xx)) / 2
        xx["Indoor_CoolSetpoint"], xx["Indoor_HeatSetpoint"] = 76., 68.
        fit["indoor_temperature"] = xx["thermal_tau72_gain10_state"] + 2.5
        xv = self.xv.copy()
        xv["thermal_tau72_gain10_state"] = [61., 71., np.nan]
        xv["Indoor_CoolSetpoint"], xv["Indoor_HeatSetpoint"] = [76., 76., np.nan], [68., 68., np.nan]
        spec = self.spec()
        spec["anchor"] = "thermal"
        spec["features"] = ["x", "thermal_tau72_gain10_state", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"]
        pred = runner.component_prediction(spec, fit, self.valid, xx, xv, self.directory / "residual",
                                           threads=1, feature_signature=self.signature)
        np.testing.assert_allclose(pred, [63.5, 73.5, 74.5], rtol=0, atol=1e-10)

    def test_local_fallback_preserves_mixed_validation_row_order(self):
        fit = pd.DataFrame({"id": np.arange(1343), "household_id": [1] * 672 + [2] * 671,
                            "indoor_temperature": [70.] * 672 + [80.] * 671})
        valid = pd.DataFrame({"id": [2001, 2002, 2003, 2004], "household_id": [2, 1, 3, 1]})
        xx = pd.DataFrame({"x": np.arange(len(fit)), "household_id": fit.household_id,
                           "schedule_code": 0, "schedule_kind": 0, "year_sin": 0., "year_cos": 1.})
        xv = xx.iloc[:4].copy().reset_index(drop=True)
        xv["household_id"] = valid.household_id
        with patch.object(runner.pd, "read_pickle", return_value=xx.iloc[:0]):
            pred, available = runner.local_prediction("indoor_temperature", fit, valid, xx, xv,
                                                     self.directory / "local", False, self.signature)
            with patch.object(runner.lgb, "train", side_effect=AssertionError("Unexpected local retraining")):
                reloaded, reloaded_available = runner.local_prediction("indoor_temperature", fit, valid, xx, xv,
                                                                      self.directory / "local", True, self.signature)
        np.testing.assert_array_equal(available, [False, True, False, True])
        np.testing.assert_array_equal(pred, [0., 70., 0., 70.])
        np.testing.assert_array_equal(reloaded, pred)
        np.testing.assert_array_equal(reloaded_available, available)

    def test_predict_only_missing_lgb_file_raises_without_training(self):
        self.run_component()
        (self.directory / "lgb/model.txt").unlink()
        with patch.object(runner.lgb, "train", side_effect=AssertionError("Predict-only attempted training")):
            with self.assertRaises(ValueError):
                self.run_component(predict_only=True)

    def test_predict_only_missing_classifier_raises_without_training(self):
        self.run_component("hurdle")
        (self.directory / "hurdle/classifier.txt").unlink()
        with patch.object(runner.lgb, "train", side_effect=AssertionError("Predict-only attempted training")):
            with self.assertRaises(ValueError):
                self.run_component("hurdle", True)

    def test_predict_only_missing_quantile_raises_without_training(self):
        self.run_component("hurdle")
        (self.directory / "hurdle/q0.3.txt").unlink()
        with patch.object(runner.lgb, "train", side_effect=AssertionError("Predict-only attempted training")):
            with self.assertRaises(ValueError):
                self.run_component("hurdle", True)

    def test_failed_incompatible_refit_does_not_leave_old_valid_manifest(self):
        self.run_component()
        changed = self.fit.copy()
        changed["indoor_temperature"] += 1
        with patch.object(runner.lgb, "train", side_effect=RuntimeError("Simulated interrupted fit")):
            with self.assertRaises(RuntimeError):
                self.run_component(fit=changed)
        self.assertFalse((self.directory / "lgb/manifest.json").exists(),
                         "Old manifest must not bless files after an incompatible refit begins")


if __name__ == "__main__":
    unittest.main()
