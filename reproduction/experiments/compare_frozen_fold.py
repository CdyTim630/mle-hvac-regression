"""Compare two already-frozen validation predictions; no fitting or selection.

Uses paired cluster bootstrap for descriptive uncertainty, separately by household
and date. These axes quantify different dependence structures, not full future risk.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
WEIGHTS = np.array([.4, .2, .2, .2])
FOLDS = {"march": ("2017-03-01", "2017-04-01"),
         "august": ("2017-08-01", "2017-09-01")}


def scores(y, prediction, mask):
    error = np.abs(y[mask] - prediction[mask])
    counts = np.isfinite(error).sum(axis=0)
    mae = np.divide(np.nansum(error, axis=0), counts,
                    out=np.full(4, np.nan), where=counts > 0)
    return dict(zip(TARGETS, mae.tolist())) | {"weighted_mae": float(mae @ WEIGHTS),
                                              "rows": int(mask.sum()),
                                              "labeled_rows": int(np.isfinite(y[mask]).all(axis=1).sum())}


def run(args):
    baseline_dir, candidate_dir = args.baseline / args.fold, args.candidate / args.fold
    ids = np.load(baseline_dir / "ids.npy")
    assert len(ids) == len(np.unique(ids))
    assert np.array_equal(ids, np.load(candidate_dir / "ids.npy"))
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    valid = raw.set_index("id", drop=False).loc[ids].reset_index(drop=True)
    start, end = (pd.Timestamp(x, tz="UTC") for x in FOLDS[args.fold])
    assert valid.timestamp.ge(start).all() and valid.timestamp.lt(end).all()
    fit = raw.loc[raw.timestamp.lt(start)]
    y = valid[TARGETS].to_numpy()
    baseline, candidate = (np.load(d / "predictions.npy") for d in [baseline_dir, candidate_dir])
    assert baseline.shape == candidate.shape == y.shape
    assert np.isfinite(baseline).all() and np.isfinite(candidate).all()
    for directory, prediction in [(baseline_dir, baseline), (candidate_dir, candidate)]:
        saved = json.loads((directory / "metrics.json").read_text())
        assert saved["fixed_rounds_no_validation_selection"] is True
        check = scores(y, prediction, np.ones(len(valid), dtype=bool))
        assert abs(check["weighted_mae"] - saved["overall"]["weighted_mae"]) < 1e-9
        for target in TARGETS:
            assert abs(check[target] - saved["overall"]["mae"][target]) < 1e-9
    seen = valid.household_id.isin(fit.household_id.unique()).to_numpy()
    outdoor = valid.Outdoor_Temperature
    slices = {"all": np.ones(len(valid), dtype=bool), "known_households": seen,
              "new_households": ~seen, "outdoor_lt50": outdoor.lt(50).to_numpy(),
              "outdoor_50_to70": (outdoor.ge(50) & outdoor.lt(70)).to_numpy(),
              "outdoor_ge70": outdoor.ge(70).to_numpy(),
              "outdoor_missing": outdoor.isna().to_numpy()}
    report = []
    for name, mask in slices.items():
        if not mask.any():
            continue
        b, c = scores(y, baseline, mask), scores(y, candidate, mask)
        item = {"fold": args.fold, "slice": name, "rows": b["rows"],
                "labeled_rows": b["labeled_rows"], "households": int(valid.loc[mask].household_id.nunique())}
        for target in [*TARGETS, "weighted_mae"]:
            item.update({f"baseline_{target}": b[target], f"candidate_{target}": c[target],
                         f"delta_{target}": c[target] - b[target]})
        report.append(item)
    destination = ROOT / "experiments/results/error_analysis"
    destination.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(report)
    stem = f"{args.fold}_{args.report_tag}"
    comparison.to_csv(destination / f"{stem}_comparison.csv", index=False)

    # Aggregate numerator and observed denominator per target before resampling.
    delta = np.abs(candidate - y) - np.abs(baseline - y)
    delta_frame = pd.DataFrame(np.nan_to_num(delta), columns=TARGETS)
    for j, target in enumerate(TARGETS):
        delta_frame[target + "_n"] = np.isfinite(y[:, j]).astype(int)
    rng = np.random.default_rng(20261008)
    intervals = []
    for blocking, keys in [("household", valid.household_id),
                            ("day", valid.timestamp.dt.date),
                            ("household_day", valid.household_id.astype(str) + ":" + valid.timestamp.dt.date.astype(str))]:
        groups = delta_frame.groupby(keys.to_numpy()).sum()
        g, values = len(groups), groups.to_numpy()
        samples = []
        # Batches keep memory bounded for household-day resampling.
        for first in range(0, args.replicates, 100):
            draws = rng.integers(0, g, size=(min(100, args.replicates-first), g))
            sums = values[draws].sum(axis=1)
            samples.append(sums[:, :4] / sums[:, 4:])
        boot = np.concatenate(samples)
        for j, target in enumerate([*TARGETS, "weighted_mae"]):
            values = boot[:, j] if j < 4 else boot @ WEIGHTS
            intervals.append({"fold": args.fold, "blocking": blocking, "clusters": g,
                              "target": target, "replicates": args.replicates,
                              "delta_candidate_minus_baseline": float(np.nanmean(delta, axis=0)[j] if j < 4 else np.nanmean(delta, axis=0) @ WEIGHTS),
                              "ci025": float(np.quantile(values, .025)),
                              "ci975": float(np.quantile(values, .975)),
                              "bootstrap_fraction_candidate_better": float(np.mean(values < 0))})
    pd.DataFrame(intervals).to_csv(destination / f"{stem}_bootstrap.csv", index=False)
    metadata = {"fold": args.fold, "baseline": str(args.baseline), "candidate": str(args.candidate),
                "baseline_recipe_sha256": json.loads((baseline_dir / "metrics.json").read_text())["recipe_sha256"],
                "candidate_recipe_sha256": json.loads((candidate_dir / "metrics.json").read_text())["recipe_sha256"],
                "paired_ids_verified": True, "strict_forward_cutoff": str(start),
                "no_tuning": True,
                "validation_scope": "Additional fixed-recipe forward evaluation after April/September development. Hyperparameters were frozen before these scores; this is not an external holdout independent of all earlier model development.",
                "prior_march_diagnostics": "March was used in earlier feature diagnostics; treat March as a robustness check, not a pristine untouched holdout." if args.fold == "march" else None,
                "uncertainty_note": "Separate household/day/household-day paired bootstrap intervals are descriptive within this observed month. They are not guarantees across seasons or latent household regime changes."}
    (destination / f"{stem}_comparison.json").write_text(json.dumps(metadata, indent=2))
    print(comparison[["slice", "rows", "labeled_rows", "households", "baseline_weighted_mae",
                      "candidate_weighted_mae", "delta_weighted_mae"]].to_string(index=False))
    print(pd.DataFrame([{"target": target,
                         "baseline": report[0][f"baseline_{target}"],
                         "candidate": report[0][f"candidate_{target}"],
                         "delta": report[0][f"delta_{target}"]} for target in TARGETS]).to_string(index=False))
    print(pd.DataFrame(intervals).query("target == 'weighted_mae'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=list(FOLDS), default="august")
    parser.add_argument("--baseline", type=Path, default=ROOT / "optimized/baseline")
    parser.add_argument("--candidate", type=Path, default=ROOT / "optimized/frozen_v2")
    parser.add_argument("--report-tag", default="frozen", help="Distinct report stem; use a new tag to preserve earlier comparisons")
    parser.add_argument("--replicates", type=int, default=2000)
    run(parser.parse_args())
