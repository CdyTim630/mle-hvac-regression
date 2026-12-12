"""Guard frozen temporal comparisons against changed labels and extra targets."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]


class ForwardTargetCheckTests(unittest.TestCase):
    def _run_in_separate_process(self):
        # On this macOS runtime, fitting LightGBM before the CPU Torch fixtures
        # can crash in native dropout/OpenMP code. Isolate actual training;
        # do not change production libraries, models, or neural source hashes.
        if os.environ.get("HVAC_FORWARD_TEST_CHILD") != "1":
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-m", "unittest",
                 "tests.test_forward_target_check.ForwardTargetCheckTests." + self._testMethodName, "-v"],
                cwd=ROOT, env={**os.environ, "HVAC_FORWARD_TEST_CHILD": "1"},
                capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return True
        return False

    def test_new_quantile_reuses_exact_old_heads_without_refitting_them(self):
        if self._run_in_separate_process():
            return
        from experiments import forward_target_check as check
        rng = np.random.default_rng(46)
        x = pd.DataFrame({"x": np.arange(128, dtype=float), "z": rng.normal(size=128)})
        fit = pd.DataFrame({"id": np.arange(128), "fan_energy":
                            np.where(np.arange(128) % 4 == 0, 0., 1 + np.arange(128)/5 + rng.uniform(size=128))})
        valid = pd.DataFrame({"id": [1001, 1002, 1003]})
        xv = x.iloc[[1, 44, 109]].reset_index(drop=True)
        spec = {"kind": "hurdle", "source": "tiny", "target": "fan_energy", "anchor": "none",
                "features": ["x", "z"], "categorical_features": [], "levels": [.1, .3, .5],
                "rounds": {"classifier": 5, "0.1": 5, "0.3": 5, "0.5": 5},
                "parameters": {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 2,
                               "learning_rate": .1, "verbosity": -1, "num_threads": 1}}
        dense = copy.deepcopy(spec)
        dense["levels"] = [.1, .2, .3, .5]
        dense["rounds"]["0.2"] = 5
        signature = {"test": "fixed-signature"}
        with tempfile.TemporaryDirectory() as tmp:
            base, new = Path(tmp)/"base", Path(tmp)/"dense"
            check.fit_component(spec, fit, valid, x, xv, base, signature, 1, [])
            original_train = check.lgb.train
            def allow_only_new(params, *args, **kwargs):
                self.assertEqual(params.get("objective"), "quantile")
                self.assertEqual(params.get("alpha"), .2)
                return original_train(params, *args, **kwargs)
            with patch.object(check.lgb, "train", side_effect=allow_only_new) as train:
                first = check.fit_component(dense, fit, valid, x, xv, new, signature, 1, [(spec, base)])
                self.assertEqual(train.call_count, 1)
            for name in ["classifier.txt", "q0.1.txt", "q0.3.txt", "q0.5.txt"]:
                self.assertEqual((base/name).read_bytes(), (new/name).read_bytes())
            with patch.object(check.lgb, "train", side_effect=AssertionError("Unexpected refit")):
                replay = check.fit_component(dense, fit, valid, x, xv, new, signature, 1, [(spec, base)])
            np.testing.assert_array_equal(first, replay)
            changed_fit = fit.copy()
            changed_fit["fan_energy"] += 1
            with self.assertRaisesRegex(ValueError, "different training fold"):
                check.fit_component(dense, changed_fit, valid, x, xv,
                                    Path(tmp)/"changed", signature, 1, [(spec, base)])
            changed_valid = valid.copy()
            changed_valid["id"] += 2000
            with self.assertRaises(AssertionError):
                check.fit_component(dense, fit, changed_valid, x, xv,
                                    Path(tmp)/"wrong_ids", signature, 1, [(spec, base)])

    def test_three_mass_fits_correct_states_and_interior_only_then_replays(self):
        if self._run_in_separate_process():
            return
        from experiments import forward_target_check as check
        k = np.arange(128)
        x = pd.DataFrame({"x": k.astype(float), "z": k % 9})
        y = np.where(k % 4 == 0, 0., np.where(k % 4 == 1, 30., 1. + (k % 24)))
        fit = pd.DataFrame({"id": k, "fan_energy": y})
        valid = pd.DataFrame({"id": [201, 202, 203], "fan_energy": [0., 15., 30.]})
        xv = x.iloc[[4, 55, 103]].reset_index(drop=True)
        spec = {"kind": "fan_three_mass", "target": "fan_energy", "anchor": "none",
                "features": ["x", "z"], "categorical_features": [], "levels": [.1, .3, .5, .7, .9],
                "rounds": {k: 5 for k in ["classifier", "0.1", "0.3", "0.5", "0.7", "0.9"]},
                "parameters": {"num_leaves": 4, "min_data_in_leaf": 2, "verbosity": -1}}
        original_train = check.lgb.train
        def verify_label_domain(params, ds, **kwargs):
            labels = np.asarray(ds.get_label())
            if params["objective"] == "multiclass":
                np.testing.assert_array_equal(labels, np.where(y == 0, 0, np.where(y == 30, 2, 1)))
                self.assertEqual(params["num_class"], 3)
            else:
                np.testing.assert_array_equal(labels, y[(y > 0) & (y < 30)])
                self.assertIn(params["alpha"], spec["levels"])
            return original_train(params, ds, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(check.lgb, "train", side_effect=verify_label_domain) as train:
                pred = check.fit_component(spec, fit, valid, x, xv, Path(tmp), "tiny", 1, [])
                self.assertEqual(train.call_count, 6)
            valid["fan_energy"] = np.nan
            with patch.object(check.lgb, "train", side_effect=AssertionError("Unexpected refit")):
                replay = check.fit_component(spec, fit, valid, x, xv, Path(tmp), "tiny", 1, [])
            np.testing.assert_array_equal(pred, replay)
            self.assertTrue(np.isfinite(pred).all() and ((pred >= 0) & (pred <= 30)).all())

    def test_unreported_target_or_global_postprocessing_changes_are_rejected(self):
        from experiments import forward_target_check as check
        recipe = json.loads((check.ROOT / "experiments/recipes/frozen_v4.json").read_text())
        check.validate_isolated_change(recipe, copy.deepcopy(recipe), ["fan_energy"])
        for change in ["quantum", "cooling"]:
            candidate = copy.deepcopy(recipe)
            if change == "quantum":
                candidate["energy_quantum"] = 1.
            else:
                candidate["targets"]["cooling_energy"]["cap"] = 20.
            with self.assertRaises(ValueError):
                check.validate_isolated_change(recipe, candidate, ["fan_energy"])


if __name__ == "__main__":
    unittest.main()
