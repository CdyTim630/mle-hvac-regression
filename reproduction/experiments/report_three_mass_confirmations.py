"""Descriptive uncertainty and target-state slices for completed fixed folds."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/optimization_v5"


def report():
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl").set_index("id")
    rows = {}
    for fold in ["may", "july", "march", "august", "winter"]:
        new = fold in {"may", "july"}
        family = "new_forward_three_mass" if new else "existing_folds_three_mass"
        folder = OUT / family / fold
        if not (folder / "metrics.json").is_file():
            continue
        ids = np.load(folder / "ids.npy")
        valid = raw.loc[ids]
        suffix = "fan_energy" if new else "fan"
        a = np.load(folder / f"baseline_{suffix}.npy")
        b = np.load(folder / f"candidate_{suffix}.npy")
        y = valid.fan_energy.to_numpy()
        observed = np.isfinite(y)
        assert len(np.unique(ids)) == len(ids) == len(a) == len(b)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        delta = np.abs(b[observed]-y[observed])-np.abs(a[observed]-y[observed])
        grouped = pd.DataFrame({"household": valid.household_id.to_numpy()[observed],
                                "delta": delta}).groupby("household").delta.agg(["sum", "count"])
        rng = np.random.default_rng(20261008)
        sample = rng.integers(0, len(grouped), (4000, len(grouped)))
        boot = grouped["sum"].to_numpy()[sample].sum(1) / grouped["count"].to_numpy()[sample].sum(1)
        slices = {}
        for name, mask in {"truth_zero": y == 0, "truth_interior": (y > 0) & (y < 30),
                           "truth_thirty": y == 30}.items():
            take = observed & mask
            first = float(np.abs(a[take]-y[take]).mean()) if take.any() else None
            second = float(np.abs(b[take]-y[take]).mean()) if take.any() else None
            slices[name] = {"rows": int(take.sum()), "baseline_mae": first,
                            "candidate_mae": second, "fan_mae_delta": second-first if take.any() else None}
        rows[fold] = {"fan_mae_delta": float(delta.mean()), "weighted_score_delta": float(.2*delta.mean()),
                      "fan_delta_95pct": np.quantile(boot, [.025, .975]).tolist(),
                      "households": len(grouped), "households_improved": int(grouped["sum"].lt(0).sum()),
                      "households_worsened": int(grouped["sum"].gt(0).sum()), "truth_slices": slices,
                      "metrics_sha256": hashlib.sha256((folder / "metrics.json").read_bytes()).hexdigest()}
    result = {"replicates": 4000, "seed": 20261008,
              "interpretation": "Paired household resampling conditional on fixed predictions; does not remove repeated-selection uncertainty. Truth slices are diagnostic, never prediction gates.",
              "folds": rows}
    target = OUT / "confirmation_uncertainty.json"
    tmp = target.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    for fold, value in rows.items():
        print(fold, value["fan_mae_delta"], value["fan_delta_95pct"])


if __name__ == "__main__":
    report()
