"""Assess predeclared fan/heating blends; keep winter backcast scores separate."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
OUT = RESULTS / "error_analysis"


def cold_fair_651():
    """The fixed 700-tree run contains the independently April-selected prefix."""
    path = RESULTS / "cold_transfer/fair_noseason_heating_energy_651_predictions.npy"
    if path.exists():
        return np.load(path)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    mask = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    x = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl").loc[mask].drop(columns=["year_sin", "year_cos"])
    model = lgb.Booster(model_file=str(RESULTS / "cold_transfer/fair_noseason_heating_energy.txt"))
    assert model.num_trees() >= 651
    prediction = np.maximum(model.predict(x, num_iteration=651, num_threads=1), 0)
    np.save(path, prediction)
    metadata = {"rounds": 651, "selection": "September/April global metadata: April heating best_iteration=651, independent of February",
                "source": "First651 trees of predeclared700-tree Apr-Sep fit; no refitting or February early stopping"}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return prediction


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, bootstrap = [], []
    rng = np.random.default_rng(20261008)
    for fold in ["april", "september", "cold_transfer"]:
        if fold == "cold_transfer":
            valid = pd.read_csv(RESULTS / "cold_transfer/february_rows.csv.gz")
            hurdle_path = RESULTS / "hurdle/cold_transfer/cold_transfer_prediction.npy"
            ids = np.load(RESULTS / "hurdle/cold_transfer/cold_transfer_id.npy")
            strong_fan = np.load(RESULTS / "cold_transfer/strong_l1_fan_energy_predictions.npy")
            fair_heat = cold_fair_651()
            thermal_path = RESULTS / "hurdle/thermal_cold_transfer/cold_transfer_prediction.npy"
        else:
            valid = pd.read_csv(ROOT / f"artifacts/validation_{fold}.csv.gz")
            hurdle_path = RESULTS / f"hurdle/base/{fold}_prediction.npy"
            ids = np.load(RESULTS / f"hurdle/base/{fold}_id.npy")
            strong_fan = np.load(RESULTS / f"global/strong_l1/{fold}_fan_energy.npy")
            fair_heat = np.load(RESULTS / f"global/fair_noseason/{fold}_heating_energy.npy")
            thermal_path = RESULTS / f"hurdle/thermal/{fold}_prediction.npy"
        assert ids.tolist() == valid.id.tolist()
        hurdle = np.load(hurdle_path)
        for target, column, regression, thresholds in [("fan_energy", 3, strong_fan, [0, 2]),
                                                         ("heating_energy", 2, fair_heat, [0, 2, 3])]:
            candidates = {"pure_hurdle": hurdle[:, column],
                          "25pct_regressor_75pct_hurdle": .25 * regression + .75 * hurdle[:, column]}
            thermal_report_path = thermal_path.parent / "metrics.json"
            thermal_report = json.loads(thermal_report_path.read_text()) if thermal_report_path.exists() else {}
            if thermal_path.exists() and target in thermal_report.get(fold, {}).get("rounds", {}):
                thermal = np.load(thermal_path)[:, column]
                candidates["pure_thermal_hurdle"] = thermal
                candidates["50pct_base_50pct_thermal_hurdle"] = .5 * hurdle[:, column] + .5 * thermal
                if target == "heating_energy":
                    candidates["25pct_base_75pct_thermal_hurdle"] = .25 * hurdle[:, column] + .75 * thermal
            y = valid[target].to_numpy()
            for name, prediction in candidates.items():
                for threshold in thresholds:
                    p = np.where(prediction < threshold, 0, prediction)
                    # Match the development recipe's empirical observed bounds.
                    p = p.clip(0, 30 if target == "fan_energy" else 60)
                    item = {"fold": fold, "target": target, "candidate": name, "zero_threshold": threshold,
                            "mae": float(np.nanmean(np.abs(y-p)))}
                    if "Outdoor_Temperature" in valid:
                        cold = valid.Outdoor_Temperature.le(30)
                        item["le30_mae"] = float(np.nanmean(np.abs(y[cold]-p[cold])))
                    rows.append(item)
        if fold == "cold_transfer":
            continue
        strong = np.load(RESULTS / f"global/strong_l1/{fold}_cooling_energy.npy")
        strong = np.where(strong < 2, 0, strong).clip(0, 60)
        valid["delta"] = np.abs(valid.cooling_energy-hurdle[:, 1].clip(0, 60))-np.abs(valid.cooling_energy-strong)
        valid["n"] = valid.cooling_energy.notna().astype(int)
        for blocking in ["household", "household_week"]:
            keys = ["household_id"]
            if blocking == "household_week":
                valid["week"] = (pd.to_datetime(valid.timestamp, utc=True).dt.day-1)//7
                keys.append("week")
            clusters = valid.groupby(keys).agg(delta=("delta", "sum"), n=("n", "sum"))
            index = rng.integers(0, len(clusters), (2000, len(clusters)))
            sample = clusters.delta.to_numpy()[index].sum(axis=1)/clusters.n.to_numpy()[index].sum(axis=1)
            bootstrap.append({"fold": fold, "blocking": blocking, "clusters": len(clusters),
                              "mean_mae_delta_hurdle_minus_strong": valid.delta.mean(),
                              "ci025": np.quantile(sample, .025), "ci975": np.quantile(sample, .975),
                              "bootstrap_fraction_better": np.mean(sample < 0)})
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "provisional_recipe_assessment.csv", index=False)
    pd.DataFrame(bootstrap).to_csv(OUT / "cooling_hurdle_bootstrap.csv", index=False)
    print(result.to_string(index=False))
    print("Bootstrap intervals are descriptive after model development; they do not correct for model/threshold selection.")


if __name__ == "__main__":
    run()
