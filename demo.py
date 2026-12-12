"""Compare forward and winter validation on synthetic heating data."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from threadpoolctl import threadpool_limits


def make_data():
    rng = np.random.default_rng(42)
    month, home, hour = np.indices((12, 24, 24)).reshape(3, -1)
    month += 1
    monthly_temperature = np.array([2, 4, 9, 16, 20, 24, 27, 26, 22, 16, 9, 4])
    home_offset = rng.normal(0, 1.5, 24)
    outside = (
        monthly_temperature[month - 1]
        + home_offset[home]
        + 4 * np.cos(2 * np.pi * (hour - 15) / 24)
        + rng.normal(0, 0.8, month.size)
    )
    occupied = (hour >= 7) & (hour <= 22)
    setpoint = np.where(occupied, 20.0, 17.0)
    heating_degree = np.maximum(setpoint - outside, 0)

    # The synthetic simulator includes a cold-weather load and an evening boost.
    evening_boost = np.where((hour >= 18) & (heating_degree > 0), 0.7, 0)
    load = np.maximum(
        0.55 * heating_degree + evening_boost + rng.normal(0, 0.2, month.size),
        0,
    )
    features = np.column_stack((outside, setpoint, hour))
    return month, features, heating_degree, load


def evaluate(features, baseline, load, train, validation):
    # With a zero baseline the model predicts load directly. With a heating
    # baseline it only learns residuals. Both use the same rows and settings.
    model = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=70, max_leaf_nodes=12, random_state=42
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        model.fit(features[train], load[train] - baseline[train])
        residual = model.predict(features[validation])
    estimates = np.maximum(baseline[validation] + residual, 0)
    return mean_absolute_error(load[validation], estimates)


def main():
    month, features, heating_degree, load = make_data()
    splits = [
        ("Forward: Apr", month < 4, month == 4),
        ("Forward: Sep", month < 9, month == 9),
        (
            "Winter backtest",
            (month >= 4) & (month <= 9),
            month <= 3,
        ),
    ]
    # Fixed prior assumption for the demo, deliberately different from the
    # simulator's slope. It does not use data from the validation months.
    heating_baseline = 0.60 * heating_degree
    zero_baseline = np.zeros_like(load)
    print("Synthetic heating load · lower MAE is better")
    print(f"{'Validation':<20} {'Direct tree':>12} {'Baseline + tree':>17}")
    for name, train, validation in splits:
        direct = evaluate(features, zero_baseline, load, train, validation)
        residual = evaluate(features, heating_baseline, load, train, validation)
        print(f"{name:<20} {direct:12.3f} {residual:17.3f}")


if __name__ == "__main__":
    main()
