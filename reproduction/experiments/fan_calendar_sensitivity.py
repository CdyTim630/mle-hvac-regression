"""Frozen fan models: perturb ONLY year_sin, keeping February covariates fixed."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median


def summarize(first, second):
    return {"original_mean": float(first.mean()), "December_sin_mean": float(second.mean()),
            "relative_mean_change": float(second.mean()/first.mean()-1),
            "mean_absolute_prediction_change": float(np.abs(second-first).mean()),
            "p95_absolute_prediction_change": float(np.quantile(np.abs(second-first), .95)),
            "original_positive_fraction": float(np.mean(first > 0)),
            "December_sin_positive_fraction": float(np.mean(second > 0))}


def run():
    cache = ROOT / "experiments/cache"
    raw = pd.read_pickle(cache / "train.pkl")
    mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    valid = raw.loc[mask]
    base = pd.read_pickle(cache / "train_features.pkl").loc[mask].copy()
    extra = pd.read_pickle(cache / "extra_features_train.pkl").loc[mask].copy()
    thermal = pd.read_pickle(cache / "thermal_features_train.pkl").loc[mask].copy()
    thermal_x = pd.concat([base, extra.loc[:, ~extra.columns.str.startswith("future_")], thermal], axis=1)
    new_sin = np.sin(2*np.pi*(334+valid.timestamp.dt.day.to_numpy())/365).astype("float32")
    report = {"interpretation": "Frozen-model feature-encoding sensitivity, NOT December MAE or observed December performance. Only year_sin is changed; year_cos and every weather, setpoint, schedule, time-of-day and thermal-state covariate remain fixed.",
              "rows": len(valid), "source_fit_period": "April through September", "source_covariates": "February"}
    predictions = {}
    gains, household_rows = [], []
    for name, tag, x in [("base", "cold_transfer", base), ("thermal", "thermal_cold_transfer", thermal_x)]:
        out = ROOT / "experiments/results/hurdle" / tag
        assert np.array_equal(np.load(out / "cold_transfer_id.npy"), valid.id.to_numpy())
        altered = x.copy(); altered["year_sin"] = new_sin
        pd.testing.assert_frame_equal(x.drop(columns="year_sin"), altered.drop(columns="year_sin"))
        pred = []
        probabilities = []
        loaded = {}
        for model_name in ["classifier", "q0.1", "q0.3", "q0.5"]:
            model = lgb.Booster(model_file=str(out / "models/cold_transfer" / f"fan_energy_{model_name}.txt"))
            assert model.feature_name() == list(x.columns)
            loaded[model_name] = model
            importance = pd.Series(model.feature_importance("gain"), index=model.feature_name())
            gains.append({"variant": name, "model": model_name,
                          "year_sin_gain_fraction": float(importance.year_sin/importance.sum()),
                          "year_sin_gain_rank": int(importance.rank(ascending=False, method="min").year_sin),
                          "year_cos_gain_fraction": float(importance.year_cos/importance.sum()),
                          "feature_count": len(x.columns)})
        for frame in [x, altered]:
            p = loaded["classifier"].predict(frame, num_threads=2)
            q = np.column_stack([loaded[f"q{alpha}"].predict(frame, num_threads=2) for alpha in [.1, .3, .5]])
            probabilities.append(p)
            pred.append(mixture_median(p, q, [.1, .3, .5]))
        saved = np.load(out / "cold_transfer_prediction.npy")[:, 3]
        assert np.allclose(pred[0], saved, atol=1e-5, rtol=1e-7)
        report[name] = {"raw": summarize(*pred), "cap30": summarize(pred[0].clip(0, 30), pred[1].clip(0, 30)),
                        "original_mean_probability": float(probabilities[0].mean()),
                        "December_sin_mean_probability": float(probabilities[1].mean())}
        predictions[name] = pred
        group_frame = valid[["household_id"]].copy()
        group_frame["original"] = pred[0]
        group_frame["altered"] = pred[1]
        group_frame["absolute_change"] = np.abs(pred[1]-pred[0])
        for hh, group in group_frame.groupby("household_id"):
            household_rows.append({"variant": name, "household_id": int(hh), "rows": len(group),
                                   "original_mean": group.original.mean(), "December_sin_mean": group.altered.mean(),
                                   "mean_absolute_change": group.absolute_change.mean()})
    original = .5*predictions["base"][0]+.5*predictions["thermal"][0]
    altered = .5*predictions["base"][1]+.5*predictions["thermal"][1]
    report["equal_blend_cap30"] = summarize(original.clip(0, 30), altered.clip(0, 30))
    report["feature_gain"] = gains
    out = ROOT / "experiments/results/error_analysis"
    (out / "fan_calendar_sensitivity.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(household_rows).to_csv(out / "fan_calendar_sensitivity_households.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
