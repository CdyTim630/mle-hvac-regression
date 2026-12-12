"""Read-only logit-bias sensitivity on development folds and winter backcast.

This script does not read March/August confirmation labels, fit any model,
modify saved predictions, or change the frozen recipe.
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.hurdle import mixture_median

RESULTS = ROOT / "experiments/results/hurdle"
BIASES = [-.15, -.075, 0., .075, .15]
MEMBERS = {"cooling_energy": [("thermal", 1.)],
           "heating_energy": [("thermal_noannual", 1.)],
           "fan_energy": [("base", .5), ("thermal", .5)]}
WINTER_DIRECTORIES = {"base": "cold_transfer", "thermal": "thermal_cold_transfer",
                      "thermal_noannual": "thermal_noannual_cold_transfer"}


def shifted_probability(probability, bias):
    if bias == 0:
        return probability.copy()
    # Exact endpoints remain exact. Work only on the interior to avoid logs of 0.
    result = probability.copy()
    interior = (probability > 0) & (probability < 1)
    p = probability[interior]
    odds = np.log(p) - np.log1p(-p) + bias
    result[interior] = 1 / (1 + np.exp(-odds.clip(-700, 700)))
    return result


def main():
    output = ROOT / "experiments/results/calibration_probe"
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    frames = {}
    for name, month in [("april", 4), ("september", 9)]:
        frames[name] = train.loc[train.timestamp.dt.month.eq(month)].reset_index(drop=True)
    frames["february_winter"] = pd.read_csv(ROOT / "experiments/results/cold_transfer/february_rows.csv.gz")
    records, unsupported = [], []
    for fold, valid in frames.items():
        prefix = "cold_transfer" if fold == "february_winter" else fold
        for target, members in MEMBERS.items():
            components = []
            for variant, weight in members:
                directory = RESULTS / (WINTER_DIRECTORIES[variant] if fold == "february_winter" else variant)
                probability_path = directory / f"{prefix}_{target}_probability.npy"
                quantile_path = directory / f"{prefix}_{target}_quantiles.npy"
                if not probability_path.exists() or not quantile_path.exists() or target not in valid:
                    unsupported.append(dict(fold=fold, target=target, reason="No preexisting probability/quantile predictions for this backcast"))
                    break
                ids = np.load(directory / f"{prefix}_id.npy")
                np.testing.assert_array_equal(ids, valid.id.to_numpy())
                probability, quantiles = np.load(probability_path), np.load(quantile_path)
                assert probability.shape == (len(valid),) and quantiles.shape == (len(valid), 3)
                components.append((weight, probability, quantiles))
            if len(components) != len(members):
                continue
            truth = valid[target].to_numpy()
            observed = np.isfinite(truth)
            cold = observed & valid.Outdoor_Temperature.lt(50).to_numpy()
            cap = 30 if target == "fan_energy" else 60
            base_mae = None
            target_records = []
            for bias in BIASES:
                prediction = sum(weight * mixture_median(shifted_probability(p, bias), q, [.1, .3, .5])
                                 for weight, p, q in components)
                prediction = np.clip(prediction, 0, cap)
                mae = float(np.abs(truth[observed] - prediction[observed]).mean())
                if bias == 0:
                    base_mae = mae
                target_records.append(dict(fold=fold, target=target, logit_bias=bias, observed_rows=int(observed.sum()),
                                           mae=mae, cold_mae=float(np.abs(truth[cold] - prediction[cold]).mean()),
                                           mean_prediction=float(prediction[observed].mean()),
                                           positive_fraction=float((prediction[observed] > 0).mean())))
            for record in target_records:
                record["mae_delta_vs_zero"] = record["mae"] - base_mae
            records.extend(target_records)
    table = pd.DataFrame(records)
    table.to_csv(output / "metrics.csv", index=False)
    summary = {"interpretation": "Exploratory MAE sensitivity, not an unbiased calibration estimate. No March/August data, new training, or recipe changes.",
               "biases": BIASES, "members": MEMBERS, "unsupported": unsupported, "targets": {}}
    required = {"april", "september", "february_winter"}
    for target in MEMBERS:
        result = {}
        subset = table.loc[table.target.eq(target)]
        eligible = []
        for bias in BIASES:
            if bias == 0:
                continue
            rows = subset.loc[subset.logit_bias.eq(bias)]
            if set(rows.fold) == required and rows.mae_delta_vs_zero.lt(-1e-8).all():
                eligible.append(bias)
        result["nonzero_biases_improving_all_three_folds"] = eligible
        result["zero_bias_mae"] = subset.loc[subset.logit_bias.eq(0)].set_index("fold").mae.to_dict()
        result["delta_table"] = subset.pivot(index="logit_bias", columns="fold", values="mae_delta_vs_zero").to_dict()
        summary["targets"][target] = result
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(table.pivot_table(index=["target", "logit_bias"], columns="fold", values="mae_delta_vs_zero").to_string())
    print("Passing nonzero shifts:", {t: r["nonzero_biases_improving_all_three_folds"] for t, r in summary["targets"].items()})


if __name__ == "__main__":
    main()
