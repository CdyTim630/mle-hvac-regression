"""Read-only diagnostics and bounded postprocessing experiments on OOF predictions."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/error_analysis"
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
WEIGHTS = np.array([0.4, 0.2, 0.2, 0.2])


def metric(y, pred):
    mae = np.nanmean(np.abs(y - pred), axis=0)
    return {"weighted_mae": float(mae @ WEIGHTS), **dict(zip(TARGETS, map(float, mae)))}


def group_report(frame, key):
    result = []
    for group, rows in frame.groupby(key, observed=True, dropna=False):
        item = {key: str(group), "rows": len(rows)}
        for target, weight in zip(TARGETS, WEIGHTS):
            residual = rows[target] - rows["pred_" + target]
            item.update({target + "_mae": residual.abs().mean(),
                         target + "_median_residual": residual.median(),
                         target + "_mean_residual": residual.mean(),
                         target + "_true_mean": rows[target].mean(),
                         target + "_true_zero_fraction": rows[target].eq(0).mean()})
        item["weighted_mae"] = sum(item[t + "_mae"] * w for t, w in zip(TARGETS, WEIGHTS))
        item["weighted_error_sum"] = item["weighted_mae"] * len(rows)
        result.append(item)
    return pd.DataFrame(result).sort_values("weighted_error_sum", ascending=False)


def add_candidates(y, pred, name, candidates):
    score = metric(y, pred)
    candidates.append({"candidate": name, **score})


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/train.csv")
    train["timestamp"] = pd.to_datetime(train.timestamp, utc=True)
    folds, summary = {}, {}
    for fold in ["april", "september"]:
        valid = pd.read_csv(ROOT / f"artifacts/validation_{fold}.csv.gz")
        valid["timestamp"] = pd.to_datetime(valid.timestamp, utc=True)
        valid = valid.merge(train.drop(columns=["timestamp", "household_id"] + TARGETS), on="id", validate="one_to_one")
        prior = train.loc[train.timestamp < valid.timestamp.min()]
        counts = prior.groupby("household_id").size()
        valid["prior_rows"] = valid.household_id.map(counts).fillna(0)
        valid["history_size"] = pd.cut(valid.prior_rows, [-1, 0, 336, 1440, 4320, np.inf])
        valid["weather"] = pd.cut(valid.Outdoor_Temperature, [-np.inf, 30, 40, 50, 60, 70, 80, 90, np.inf])
        valid["hour"] = valid.timestamp.dt.hour
        valid["setpoint_gap"] = pd.cut(valid.Indoor_CoolSetpoint - valid.Indoor_HeatSetpoint, [-np.inf, 0, 2, 5, 10, 20, np.inf])
        for key in ["household_id", "Schedule", "history_size", "weather", "hour", "setpoint_gap"]:
            group_report(valid, key).to_csv(OUT / f"{fold}_{key}.csv", index=False)
        y, pred = valid[TARGETS].to_numpy(), valid[["pred_" + t for t in TARGETS]].to_numpy()
        candidates = []
        add_candidates(y, pred, "baseline", candidates)
        for step in [0.25, 0.5, 1.0]:
            p = pred.copy(); p[:, 1:] = np.round(p[:, 1:] / step) * step
            add_candidates(y, p, f"round_energy_{step}", candidates)
        for threshold in [0.125, 0.25, 0.5, 1., 2.]:
            p = pred.copy(); p[:, 1:] = np.where(p[:, 1:] < threshold, 0, p[:, 1:])
            add_candidates(y, p, f"energy_zero_below_{threshold}", candidates)
        for step in [1 / 6, 1 / 3, 0.5, 1.0]:
            p = pred.copy(); p[:, 0] = np.round(p[:, 0] / step) * step
            add_candidates(y, p, f"round_temperature_{step}", candidates)
        p = pred.copy(); p[:, 1:] = np.clip(p[:, 1:], 0, [60, 60, 30])
        add_candidates(y, p, "clip_train_observed_bounds", candidates)
        p = pred.copy(); p[:, 3] = np.maximum(p[:, 3], p[:, 1] / 2)
        add_candidates(y, p, "fan_at_least_half_cooling", candidates)
        p = pred.copy(); p[:, 1] = np.minimum(p[:, 1], 2 * p[:, 3])
        add_candidates(y, p, "cooling_at_most_double_fan", candidates)
        for days in [7, 14, 30]:
            recent = prior.loc[prior.timestamp >= valid.timestamp.min() - pd.Timedelta(days=days)]
            fan = recent.groupby("household_id").fan_energy.agg(["count", "median"])
            fraction = recent.assign(at_30=recent.fan_energy.eq(30)).groupby("household_id").at_30.mean()
            for threshold in [0.8, 0.9, 0.95, 0.99]:
                constant = fan.index[(fan["count"] >= 48) & (fraction >= threshold)]
                p = pred.copy(); p[valid.household_id.isin(constant), 3] = 30
                add_candidates(y, p, f"constant_fan_30_prior_{days}d_fraction_{threshold}_households_{len(constant)}", candidates)
        for scale in [0.8, 0.9, 0.95, 1.05, 1.1, 1.2]:
            for j in [1, 2, 3]:
                p = pred.copy(); p[:, j] *= scale
                add_candidates(y, p, f"scale_{TARGETS[j]}_{scale}", candidates)
        pd.DataFrame(candidates).sort_values("weighted_mae").to_csv(OUT / f"{fold}_postprocessing.csv", index=False)

        # This is an explicitly prospective diagnostic: earlier validation labels
        # calibrate only later dates, never the rows used to estimate corrections.
        mid = valid.timestamp.min() + pd.Timedelta(days=14)
        first, last = valid.timestamp.lt(mid), valid.timestamp.ge(mid)
        calibration = valid.loc[first, ["household_id"]].copy()
        for t in TARGETS:
            calibration[t] = valid.loc[first, t] - valid.loc[first, "pred_" + t]
        offsets = calibration.groupby("household_id")[TARGETS].median()
        last_pred = pred[last].copy()
        corrections = offsets.reindex(valid.loc[last, "household_id"]).fillna(0).to_numpy()
        temporal_calibration = []
        add_candidates(y[last], last_pred, "baseline_last_half", temporal_calibration)
        for scale in [0.25, 0.5, 0.75, 1.0]:
            p = last_pred.copy(); p[:, 0] += scale * corrections[:, 0]
            add_candidates(y[last], p, f"past_half_temperature_household_offset_{scale}", temporal_calibration)
            p = last_pred + scale * corrections; p[:, 1:] = p[:, 1:].clip(min=0)
            add_candidates(y[last], p, f"past_half_all_household_offsets_{scale}", temporal_calibration)
        pd.DataFrame(temporal_calibration).to_csv(OUT / f"{fold}_prospective_calibration.csv", index=False)
        folds[fold] = valid
        summary[fold] = {"baseline": metric(y, pred), "top_postprocessing": sorted(candidates, key=lambda x:x["weighted_mae"])[:8],
                         "prospective_calibration": temporal_calibration}

    # Transfer corrections estimated on April OOF to September OOF. Model/fold
    # mismatch makes this a diagnostic of bias persistence, not a final recipe.
    april, september = folds["april"], folds["september"]
    residuals = april[["household_id"]].copy()
    for target in TARGETS:
        residuals[target] = april[target] - april["pred_" + target]
    offsets = residuals.groupby("household_id")[TARGETS].median()
    corrections = offsets.reindex(september.household_id).fillna(0).to_numpy()
    y = september[TARGETS].to_numpy()
    pred = september[["pred_" + t for t in TARGETS]].to_numpy()
    transfers = []
    for scale in [0, 0.25, 0.5, 0.75, 1.0]:
        p = pred.copy(); p[:, 0] += scale * corrections[:, 0]
        add_candidates(y, p, f"april_temperature_offset_to_september_{scale}", transfers)
    pd.DataFrame(transfers).to_csv(OUT / "april_to_september_calibration.csv", index=False)
    summary["april_to_september"] = transfers
    summary["observed_relationships"] = {
        "fan_below_half_cooling_count": int(((train.cooling_energy / 2 - train.fan_energy) > 1e-5).sum()),
        "fan_below_half_heating_count": int(((train.heating_energy / 2 - train.fan_energy) > 1e-5).sum()),
        "fan_maximum": float(train.fan_energy.max()),
        "cooling_maximum": float(train.cooling_energy.max()),
        "heating_maximum": float(train.heating_energy.max()),
    }
    # Auxiliary sweeps remain exploratory. Their output is deliberately kept
    # separate from the core fold scores and from any model-selection manifest.
    thresholds, climate_rows = [], []
    test = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/test.csv", usecols=["Outdoor_Temperature"])
    bins = [-np.inf, 30, 40, 50, 60, 70, 80, 90, np.inf]
    climate_weights = pd.cut(test.Outdoor_Temperature, bins).value_counts(normalize=True, sort=False)
    for fold, valid in folds.items():
        y = valid[TARGETS].to_numpy()
        pred = valid[["pred_" + t for t in TARGETS]].to_numpy()
        cold = valid.Outdoor_Temperature.lt(50).to_numpy()
        first = valid.timestamp.lt(valid.timestamp.min() + pd.Timedelta(days=14)).to_numpy()
        for j, target in enumerate(TARGETS[1:], start=1):
            for threshold in [0, .25, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]:
                p = np.where(pred[:, j] < threshold, 0, pred[:, j])
                errors = np.abs(y[:, j] - p)
                thresholds.append({"fold": fold, "target": target, "threshold": threshold,
                                   "mae": np.nanmean(errors), "cold_mae": np.nanmean(errors[cold]),
                                   "first_half_mae": np.nanmean(errors[first]),
                                   "last_half_mae": np.nanmean(errors[~first]),
                                   "zeroed_fraction": np.mean(pred[:, j] < threshold)})
        for name in ["baseline", "threshold2_fan4", "threshold2_fan4_clip30"]:
            p = pred.copy()
            if name != "baseline":
                p[:, 1:] = np.where(p[:, 1:] < np.array([2, 2, 4]), 0, p[:, 1:])
            if name.endswith("clip30"):
                p[:, 3] = p[:, 3].clip(0, 30)
            errors = pd.DataFrame(np.abs(y - p), columns=TARGETS)
            errors["bin"] = pd.cut(valid.Outdoor_Temperature, bins)
            groups = errors.groupby("bin", observed=True)
            counts = groups.size()
            supported = counts.index[counts >= 100]
            means = groups[TARGETS].mean()
            coverage = float(climate_weights.loc[supported].sum())
            score = means.loc[supported].mul(climate_weights.loc[supported], axis=0).sum().to_numpy() / coverage
            climate_rows.append({"fold": fold, "variant": name,
                                 "weighted_mae_test_climate_proxy": float(score @ WEIGHTS),
                                 "test_climate_coverage": coverage,
                                 "standard_weighted_mae": metric(y, p)["weighted_mae"],
                                 **dict(zip(TARGETS, map(float, score)))})
    pd.DataFrame(thresholds).to_csv(OUT / "threshold_sweep.csv", index=False)
    pd.DataFrame(climate_rows).to_csv(OUT / "climate_reweighted_proxy.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    for fold in ["april", "september"]:
        print(fold, json.dumps(summary[fold], indent=2))
    print("transfer", transfers)


if __name__ == "__main__":
    analyze()
