"""One predeclared quarter-unit rounding diagnostic on development/backcast only.

Reads saved selected-v2 HVAC components; never uses March/August holdout labels.
Winter is an Apr-Sep-fit / February-evaluation retrospective stress diagnostic.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"
OUT = RESULTS / "error_analysis"


def predictions(tag, fold, ids, target):
    directory = RESULTS / "hurdle" / tag
    metadata = json.loads((directory / "metrics.json").read_text())
    assert target in metadata[fold]["rounds"], (tag, fold, target)
    assert np.array_equal(np.load(directory / f"{fold}_id.npy"), ids)
    column = {"cooling_energy": 1, "heating_energy": 2, "fan_energy": 3}[target]
    return np.load(directory / f"{fold}_prediction.npy")[:, column]


def run():
    output = []
    for fold in ["april", "september", "cold_transfer"]:
        cold = fold == "cold_transfer"
        valid = pd.read_csv(RESULTS / "cold_transfer/february_rows.csv.gz" if cold
                            else ROOT / f"artifacts/validation_{fold}.csv.gz")
        ids = valid.id.to_numpy()
        base = "cold_transfer" if cold else "base"
        thermal = "thermal_cold_transfer" if cold else "thermal"
        noannual = "thermal_noannual_cold_transfer" if cold else "thermal_noannual"
        selected = {
            "heating_energy": predictions(noannual, fold, ids, "heating_energy"),
            "fan_energy": .5 * predictions(base, fold, ids, "fan_energy")
                          + .5 * predictions(thermal, fold, ids, "fan_energy"),
        }
        if not cold:
            selected["cooling_energy"] = predictions(thermal, fold, ids, "cooling_energy")
        for target, prediction in selected.items():
            y = valid[target].to_numpy()
            mask = np.isfinite(y)
            p = prediction.clip(0, 30 if target == "fan_energy" else 60)
            rounded = np.round(p * 4) / 4  # Nearest quarter; NumPy ties-to-even.
            assert np.isfinite(p).all() and np.isfinite(rounded).all()
            observed_quantized = np.isclose(y[mask] * 4, np.round(y[mask] * 4)).all()
            continuous_mae = float(np.mean(np.abs(y[mask] - p[mask])))
            rounded_mae = float(np.mean(np.abs(y[mask] - rounded[mask])))
            output.append({"fold": fold, "target": target, "rows": int(mask.sum()),
                           "labels_on_quarter_grid": bool(observed_quantized),
                           "continuous_mae": continuous_mae, "rounded_mae": rounded_mae,
                           "mae_delta_rounded_minus_continuous": rounded_mae - continuous_mae,
                           "weighted_score_delta": .2 * (rounded_mae - continuous_mae),
                           "mean_prediction_change": float(np.mean(np.abs(rounded - p))),
                           "changed_fraction": float(np.mean(rounded != p))})
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(output)
    frame.to_csv(OUT / "energy_quantization.csv", index=False)
    gains = frame.groupby("target").mae_delta_rounded_minus_continuous.agg(["min", "max"])
    notes = ["# Quarter-unit energy rounding diagnostic", "",
             "Selected v2 HVAC components, with the declared empirical caps, compared once against nearest 0.25 rounding. No March/August evaluation, threshold search, or model fitting.", "",
             "April and September are development folds; February is a retrospective seasonal backcast, not forward validation. Winter cooling was not fitted/evaluated and is omitted. Training counts differ by development fold; the winter hurdle counts were frozen from April before February scoring.", "",
             frame.to_csv(index=False), "",
             "Consistent improvement by target (all available folds must have negative MAE delta):",
             gains.to_csv(), "",
             "These small development effects do not establish performance on unseen Q4 targets. The observed label grid does not guarantee that rounding an estimated conditional median improves MAE.", ""]
    (OUT / "energy_quantization.md").write_text("\n".join(notes))
    print(frame.to_string(index=False))


if __name__ == "__main__":
    run()
