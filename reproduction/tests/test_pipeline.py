"""Small behavioral checks for leakage, time alignment, and the contest score.

Run from the project root: .venv/bin/python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import pandas as pd

import train_hvac as pipeline


def example_data():
    rows = []
    for step, minutes in enumerate([0, 30, 60, 180, 1440]):
        for household in [1, 2]:
            value = 10 * (step + 1) + 100 * (household - 1)
            row = {
                "id": 2 * step + household,
                "timestamp": pd.Timestamp("2017-09-29", tz="UTC")
                + pd.Timedelta(minutes=minutes),
                "household_id": household,
                "Schedule": ["Home", "Sleep", "Away", "custom_12", None][step],
                "Indoor_CoolSetpoint": 75.0,
                "Indoor_HeatSetpoint": 65.0,
                "Outdoor_Temperature": float(value),
                "Outdoor_Humidity": 50.0,
            }
            row.update(dict(zip(pipeline.TARGETS, [70.0, 1.0, 2.0, 3.0])))
            rows.append(row)
    data = pd.DataFrame(rows)
    return data.iloc[:6].copy(), data.iloc[6:].drop(columns=pipeline.TARGETS).copy()


def keyed_features(train, test):
    train_x, test_x = pipeline.make_features(train, test)
    ids = pd.concat([train.id, test.id], ignore_index=True)
    return pd.concat([train_x, test_x], ignore_index=True).set_axis(ids).sort_index()


class FeatureBehaviorTests(unittest.TestCase):
    def test_future_covariates_cannot_change_past_features(self):
        train, test = example_data()
        original = keyed_features(train, test)
        changed = test.copy()
        cutoff = changed.timestamp.min()
        future = changed.timestamp > cutoff
        changed.loc[future, pipeline.NUMERIC] = [99.0, 40.0, -30.0, 99.0]
        changed.loc[future, "Schedule"] = "custom_99999"
        altered = keyed_features(train, changed)
        past_ids = pd.concat([train, test]).loc[lambda df: df.timestamp <= cutoff, "id"]
        pd.testing.assert_frame_equal(original.loc[past_ids], altered.loc[past_ids])
        self.assertFalse(original.equals(altered), "Perturbation must actually affect future rows")

    def test_target_values_never_enter_features(self):
        train, test = example_data()
        original = keyed_features(train, test)
        changed = train.copy()
        changed[pipeline.TARGETS] = np.arange(len(train) * 4).reshape(-1, 4) * 1e6
        changed.loc[changed.index[0], pipeline.TARGETS] = np.nan
        pd.testing.assert_frame_equal(original, keyed_features(changed, test))

    def test_arbitrary_order_and_index_preserve_row_identity(self):
        train, test = example_data()
        original = keyed_features(train, test)
        shuffled_train = train.sample(frac=1, random_state=7)
        shuffled_test = test.sample(frac=1, random_state=19)
        shuffled_train.index = [100, 30, 900, 1, 40, 8]
        shuffled_test.index = [88, 12, 6, 1000]
        train_x, test_x = pipeline.make_features(shuffled_train, shuffled_test)
        self.assertEqual(train_x.household_id.tolist(), shuffled_train.household_id.tolist())
        self.assertEqual(test_x.household_id.tolist(), shuffled_test.household_id.tolist())
        pd.testing.assert_frame_equal(original, keyed_features(shuffled_train, shuffled_test))

    def test_household_history_is_isolated(self):
        train, test = example_data()
        original = keyed_features(train, test)
        changed_train, changed_test = train.copy(), test.copy()
        for frame in [changed_train, changed_test]:
            frame.loc[frame.household_id.eq(2), pipeline.NUMERIC] = 9999.0
        altered = keyed_features(changed_train, changed_test)
        first_household = pd.concat([train, test]).loc[lambda df: df.household_id.eq(1), "id"]
        pd.testing.assert_frame_equal(original.loc[first_household], altered.loc[first_household])
        self.assertEqual(original.loc[3, "Outdoor_Temperature_lag_1"], 10.0)
        self.assertEqual(original.loc[4, "Outdoor_Temperature_lag_1"], 110.0)

    def test_lags_use_elapsed_time_and_rolling_windows_expire(self):
        train, test = example_data()
        features = keyed_features(train, test)
        # At 03:00 there is no observation at 02:30; the preceding row is 01:00.
        self.assertTrue(np.isnan(features.loc[7, "Outdoor_Temperature_lag_1"]))
        self.assertEqual(features.loc[7, "Outdoor_Temperature_lag_6"], 10.0)
        # A 24-hour lag must find midnight, despite the intervening gaps.
        self.assertEqual(features.loc[9, "Outdoor_Temperature_lag_48"], 10.0)
        # Yesterday's observations must expire from a 6-hour rolling window.
        self.assertEqual(features.loc[9, "Outdoor_Temperature_mean_12"], 50.0)
        self.assertTrue(np.isnan(features.loc[1, "Outdoor_Temperature_lag_1"]))

    def test_unseen_schedule_codes_are_stable_and_model_compatible(self):
        train, test = example_data()
        train.loc[train.index[0], "Schedule"] = "custom_12"
        test["Schedule"] = ["custom_99999", "unrecognized_label", None, "Home"]
        _, original = pipeline.make_features(train, test)
        changed = train.copy()
        changed["Schedule"] = "custom_555"
        _, altered = pipeline.make_features(changed, test)
        pd.testing.assert_frame_equal(original[pipeline.CATEGORICAL], altered[pipeline.CATEGORICAL])
        for column in pipeline.CATEGORICAL:
            self.assertTrue(pd.api.types.is_integer_dtype(original[column]))
            self.assertTrue(np.isfinite(original[column]).all())
        self.assertNotEqual(original.loc[0, "schedule_code"], original.loc[3, "schedule_code"])
        self.assertNotEqual(original.loc[1, "schedule_kind"], original.loc[2, "schedule_kind"])


class ScoreTests(unittest.TestCase):
    def test_raw_units_weighted_mae(self):
        truth = pd.DataFrame([[70, 100, 10, 20], [74, 200, 30, 40]], columns=pipeline.TARGETS)
        prediction = np.array([[72, 110, 13, 21], [72, 190, 33, 39]])
        result = pipeline.score(truth, prediction)
        self.assertEqual(list(result["mae"].values()), [2.0, 10.0, 3.0, 1.0])
        self.assertAlmostEqual(result["weighted_mae"], 3.6)

    def test_mask_and_missing_targets_have_per_target_denominators(self):
        truth = pd.DataFrame(
            [[10, np.nan, 30, 40], [np.nan, 20, 32, 44], [999, 999, 999, 999]],
            columns=pipeline.TARGETS,
        )
        prediction = np.array([[8, 9999, 31, 43], [9999, 24, 35, 43], [-999, -999, -999, -999]])
        result = pipeline.score(truth, prediction, [True, True, False])
        self.assertEqual(list(result["mae"].values()), [2.0, 4.0, 2.0, 2.0])
        self.assertEqual(list(result["observed_rows"].values()), [1, 1, 2, 2])
        self.assertAlmostEqual(result["weighted_mae"], 2.4)
        empty = pipeline.score(truth, prediction, [False, False, False])
        self.assertIsNone(empty["weighted_mae"])
        self.assertTrue(all(value is None for value in empty["mae"].values()))


if __name__ == "__main__":
    unittest.main()
