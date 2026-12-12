"""Read-only prediction sanity checks; no test labels, model reads, or fitting."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/error_analysis/final_submission_sanity"
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
EXPECTED = {"submission_optimized.csv": "94b9091ae0e852dfecb1c0b91999e179b2fe98e4b887a661bd23d211121d0fd4",
            "submission.csv": "ef4c2976bbb43895fcb875c77a0970f2b297f5976cf0cca54716663a53a8505c"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def summary(values):
    return {"rows": len(values), "minimum": float(np.min(values)), "p01": float(np.quantile(values, .01)),
            "median": float(np.median(values)), "mean": float(np.mean(values)),
            "p99": float(np.quantile(values, .99)), "maximum": float(np.max(values)),
            "zero_fraction": float(np.mean(values == 0))}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED.items():
        assert digest(ROOT / name) == expected, name
    test = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/test.csv")
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    frames = {name: pd.read_csv(ROOT / filename) for name, filename in
              [("optimized", "submission_optimized.csv"), ("baseline", "submission.csv")]}
    assert test.id.is_unique
    for name, frame in frames.items():
        assert frame.id.is_unique and len(frame) == len(test) == 883200
        np.testing.assert_array_equal(frame.id.to_numpy(), test.id.to_numpy())
        assert list(frame.columns) == ["id", *TARGETS]
        assert np.isfinite(frame[TARGETS].to_numpy()).all()
        assert frame[TARGETS[1:]].ge(0).all().all()
    month = pd.to_datetime(test.timestamp, utc=True).dt.strftime("%Y-%m")
    weather = pd.cut(test.Outdoor_Temperature, [-np.inf, 30, 50, 70, 90, np.inf], right=False,
                     labels=["below30F", "30_to50F", "50_to70F", "70_to90F", "90F_or_more"]).astype(object).fillna("missing")
    grouped = []
    for grouping, labels in [("all", pd.Series("all", index=test.index)), ("month", month), ("weather", weather)]:
        for value in sorted(labels.unique()):
            mask = labels.eq(value).to_numpy()
            for name, frame in frames.items():
                for target in TARGETS:
                    grouped.append({"grouping": grouping, "group": value, "model": name, "target": target,
                                    **summary(frame.loc[mask, target].to_numpy())})
    pd.DataFrame(grouped).to_csv(OUT / "prediction_distributions.csv", index=False)

    temperature = {}
    valid_band = test.Indoor_CoolSetpoint.notna() & test.Indoor_HeatSetpoint.notna() & test.Indoor_CoolSetpoint.ge(test.Indoor_HeatSetpoint)
    indoor_min, indoor_max = train.indoor_temperature.min(), train.indoor_temperature.max()
    for name, frame in frames.items():
        indoor = frame.indoor_temperature
        distance = np.maximum(test.Indoor_HeatSetpoint - indoor, indoor - test.Indoor_CoolSetpoint).clip(lower=0)
        temperature[name] = {**summary(indoor.to_numpy()),
                             "below32F_rows": int(indoor.lt(32).sum()), "above100F_rows": int(indoor.gt(100).sum()),
                             "outside_training_temperature_range_rows": int((indoor.lt(indoor_min) | indoor.gt(indoor_max)).sum()),
                             "valid_setpoint_band_rows": int(valid_band.sum()),
                             "more_than5F_outside_setpoint_band_rows": int((valid_band & distance.gt(5)).sum()),
                             "more_than10F_outside_setpoint_band_rows": int((valid_band & distance.gt(10)).sum())}
    indoor = frames["optimized"].indoor_temperature
    extremes = pd.concat([indoor.nsmallest(12), indoor.nlargest(12)]).index.unique()
    detailed = test.loc[extremes].copy()
    for target in TARGETS:
        detailed["pred_" + target] = frames["optimized"].loc[extremes, target]
    detailed["baseline_indoor_temperature"] = frames["baseline"].loc[extremes, "indoor_temperature"]
    detailed.to_csv(OUT / "indoor_extreme_rows.csv", index=False)

    train["observed_heat"] = train.heating_energy.notna()
    train["positive_heat"] = train.heating_energy.gt(0)
    train["observed_cold"] = train.observed_heat & train.Outdoor_Temperature.lt(50)
    history = train.groupby("household_id").agg(observed_labels=("observed_heat", "sum"),
                    positive_labels=("positive_heat", "sum"), observed_below50F_rows=("observed_cold", "sum"),
                    minimum_training_outdoor=("Outdoor_Temperature", "min"))
    never_heat = history.index[history.positive_labels.eq(0)].to_numpy()
    assert len(never_heat) == 67
    households = []
    for household in never_heat:
        mask = test.household_id.eq(household)
        item = {"household_id": int(household), **history.loc[household].to_dict()}
        for name, frame in frames.items():
            energy = frame.loc[mask, "heating_energy"]
            item.update({name + "_test_mean_heat": float(energy.mean()), name + "_test_max_heat": float(energy.max()),
                         name + "_test_positive_rows": int(energy.gt(0).sum()),
                         name + "_test_zero_fraction": float(energy.eq(0).mean())})
        households.append(item)
    household_frame = pd.DataFrame(households)
    household_frame.to_csv(OUT / "historically_no_heat_households.csv", index=False)
    cohort = test.household_id.isin(never_heat)
    cohort_summary = {"households": len(never_heat), "test_rows": int(cohort.sum()),
                      "household_ids": never_heat.tolist(),
                      "households_with_no_observed_training_weather_below50F": int(history.loc[never_heat].observed_below50F_rows.eq(0).sum())}
    for name, frame in frames.items():
        cohort_summary[name] = {**summary(frame.loc[cohort, "heating_energy"].to_numpy()),
                               "households_with_positive_test_heat": int(household_frame[name + "_test_positive_rows"].gt(0).sum()),
                               "all_zero_household_ids": household_frame.loc[household_frame[name + "_test_positive_rows"].eq(0), "household_id"].tolist()}
    for period in sorted(month.unique()):
        values = frames["optimized"].loc[cohort & month.eq(period), "heating_energy"].to_numpy()
        cohort_summary[period] = summary(values)
    report = {"test_labels_available": False, "accuracy_can_be_assessed": False,
              "input_submission_sha256": EXPECTED, "rows": len(test), "all_ids_match_test_order": True,
              "all_targets_finite": True, "hvac_nonnegative": True,
              "training_indoor_temperature_range": [float(indoor_min), float(indoor_max)],
              "temperature": temperature, "historically_no_heat_cohort": cohort_summary,
              "scope": "Only input CSVs and training cache read; no models/predictions.npy accessed, no fitting or submission edits."}
    # Verify source submissions were not modified while collecting diagnostics.
    for name, expected in EXPECTED.items():
        assert digest(ROOT / name) == expected, name
    (OUT / "sanity.json").write_text(json.dumps(report, indent=2))
    selected = pd.DataFrame(grouped)
    print(selected.query("model == 'optimized' and grouping in ['all', 'month']").to_string(index=False))
    print(json.dumps({"temperature": temperature, "no_heat_cohort": cohort_summary}, indent=2))


if __name__ == "__main__":
    run()
