"""Apply the predeclared five-fold acceptance rule without tuning any model."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/optimization_v5"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess():
    selection = read(OUT / "selection.json")
    candidate = ROOT / selection["candidate_path"]
    assert sha(candidate) == selection["candidate_file_sha256"]
    # Match train_optimized.digest, including its default JSON separators.
    canonical = hashlib.sha256(json.dumps(read(candidate), sort_keys=True,
                               allow_nan=False).encode()).hexdigest()
    baseline_path = ROOT / "experiments/recipes/frozen_v4.json"
    assert sha(baseline_path) == read(OUT / "plan.json")["protected_sha256"][str(baseline_path.relative_to(ROOT))]
    baseline_digest = hashlib.sha256(json.dumps(read(baseline_path), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()
    checks, declarations = {}, {}
    for fold in ["may", "july", "march", "august", "winter"]:
        new = fold in {"may", "july"}
        family = "new_forward_three_mass" if new else "existing_folds_three_mass"
        folder = OUT / family
        declaration = read(folder / "declaration.json")
        assert declaration["candidate_sha256"] == canonical
        assert declaration["baseline_sha256"] == baseline_digest
        declarations[family] = sha(folder / "declaration.json")
        path = folder / fold / "metrics.json"
        metrics = read(path)  # Missing any fold is an error; never a pass.
        if new:
            overall = metrics["targets"]["fan_energy"]["overall"]
            baseline, predicted = overall["baseline_mae"], overall["candidate_mae"]
            recorded_weighted = overall["weighted_score_delta"]
        else:
            overall = metrics["slices"]["overall"]
            baseline, predicted = overall["baseline_fan_mae"], overall["candidate_fan_mae"]
            recorded_weighted = overall["weighted_delta"]
            assert metrics["immutable_control_sources_unchanged"]
        delta = predicted - baseline
        assert abs(.2 * delta - recorded_weighted) < 1e-12
        passed = delta < 0 if new else delta <= .01
        checks[fold] = {"metrics_path": str(path.relative_to(ROOT)), "metrics_sha256": sha(path),
                        "passed": passed, "baseline_fan_mae": baseline, "candidate_fan_mae": predicted,
                        "fan_mae_delta": delta, "weighted_score_delta": .2*delta,
                        "rule": "delta < 0" if new else "delta <= 0.01"}
    result = {"status": "accepted_for_full_data_candidate" if all(c["passed"] for c in checks.values()) else "rejected",
              "recorded_utc": datetime.now(timezone.utc).isoformat(),
              "candidate_file_sha256": sha(candidate), "candidate_path": str(candidate.relative_to(ROOT)),
              "selection_sha256": sha(OUT / "selection.json"),
              "policy_sha256": sha(OUT / "three_mass_confirmation_policy.json"),
              "declaration_sha256": declarations, "checks": checks,
              "interpretation": "Offline fixed-candidate decision only; no new Public score or claim of optimality."}
    destination = OUT / "acceptance.json"
    if destination.exists():
        previous = read(destination)
        without_time = lambda value: {k: v for k, v in value.items() if k != "recorded_utc"}
        if without_time(previous) != without_time(result):
            raise ValueError("Frozen acceptance evidence differs; refusing to overwrite the model contract input")
        print(json.dumps(previous, indent=2))
        return previous
    temporary = destination.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    assess()
