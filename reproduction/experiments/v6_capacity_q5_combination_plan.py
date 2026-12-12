"""Freeze a conditional, array-only capacity-classifier + q5 interaction check.

This declarer never loads prediction/label arrays, fits models, runs inference,
computes a score, or exports a production candidate. It freezes the hypothesis
before classifier confirmation outcomes exist. A later evaluator must bind its
own immutable source and every completed confirmation artifact before scoring.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/optimization_v6/capacity_q5_combination"
CAP = ROOT / "experiments/results/optimization_v6/fan_classifier_capacity"
EXT = ROOT / "experiments/results/optimization_v6/fan_extension"
Q5 = ROOT / "experiments/results/optimization_v6/fan75_q5_combo"
FAN75 = ROOT / "experiments/results/optimization_v6/distribution_blend"
FORWARD = ["march", "may", "july", "august"]
CONFIRM = [*FORWARD, "winter"]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def prepare():
    cap_plan = read(CAP / "plan.json")
    q5_plan = read(Q5 / "plan.json")
    extension = read(EXT / "fixed_confirmation/declaration.json")
    cap_selected = read(CAP / "september/classifier.json")
    assert cap_selected["selected_rounds"] == 241
    assert cap_selected["contract"]["parameters"] == cap_plan["classifier_parameters"]
    assert read(CAP / "selection.json")["development_passed"]
    assert extension["changed_heads"] == ["0.5"]
    assert extension["new_spec"]["rounds"]["0.5"] == 4140
    assert q5_plan["fixed_weights"] == {"base": .25, "three_mass": .75}
    assert cap_plan["features"] == extension["new_spec"]["features"]

    paths = [Path(__file__), ROOT / "experiments/v6_fan_classifier_capacity.py",
        ROOT / "experiments/v6_fan75_q5_combo.py", ROOT / "experiments/v6_distribution_blend.py",
        ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py",
        ROOT / "experiments/cache/train.pkl", ROOT / "experiments/cache/frozen_runner_cache_manifest.json",
        CAP / "plan.json", CAP / "selection.json", Q5 / "plan.json", Q5 / "candidate_recipe.json",
        FAN75 / "plan.json", FAN75 / "candidate_recipe.json",
        EXT / "serialized_prefix_v2/declaration.json", EXT / "serialized_prefix_v2/selection.json",
        EXT / "serialized_prefix_v2/candidate_recipe.json", EXT / "fixed_confirmation/declaration.json",
        EXT / "fixed_confirmation/acceptance.json", EXT / "fixed_confirmation/prefix_tree_audit.json"]
    for fold in ["april", "september"]:
        paths += [CAP / fold / name for name in
            ["classifier.txt", "classifier.json", "ids.npy", "probability.npy", "baseline_fan.npy", "candidate_fan.npy", "metrics.json"]]
        paths += [EXT / "serialized_prefix_v2" / fold / name for name in ["ids.npy", "q5_only_quantiles.npy"]]
        paths += [EXT / "serialized_prefix_v2" / fold / "models" / name for name in
            ["q0.5.txt", "q0.5.json", "q0.5_prediction.npy"]]
        paths += [ROOT / "experiments/results/fan_three_mass" / fold / name for name in
            ["id.npy", "probability.npy", "quantiles.npy"]]
        paths += [ROOT / "experiments/results/hurdle/base" / f"{fold}_{name}.npy" for name in
            ["id", "prediction", "fan_energy_probability", "fan_energy_quantiles"]]
    for fold in CONFIRM:
        paths += [EXT / "fixed_confirmation" / fold / name for name in
            ["ids.npy", "metrics.json", "baseline_fan.npy", "candidate_fan.npy"]]
        paths += [EXT / "fixed_confirmation" / fold / "new_component" / name for name in
            ["manifest.json", "prediction_ids.npy", "probability.npy", "quantiles.npy", "predictions.npy",
             "first_fit_provenance.json", "classifier.txt", "q0.1.txt", "q0.3.txt", "q0.5.txt", "q0.7.txt", "q0.9.txt"]]
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(set(paths))}
    plan = {
        "hypothesis": "Do the independently confirmed larger fan-state classifier and extended interior q5 complement each other at fixed fan75 weights? Do not assume additive gains.",
        "variant_count": 1,
        "fixed_weights": {"base": .25, "three_mass": .75},
        "changed_heads": ["classifier", "0.5"],
        "classifier_parameters": cap_plan["classifier_parameters"],
        "fixed_confirmation_classifier_rounds": 241,
        "fixed_confirmation_q05_rounds": 4140,
        "unchanged_heads": ["base_classifier", "base_q0.1", "base_q0.3", "base_q0.5", "interior_q0.1", "interior_q0.3", "interior_q0.7", "interior_q0.9"],
        "comparators": ["capacity_only_fan75", "q5_only_fan75"],
        "development_folds": ["april", "september"],
        "development_counts": "Reuse the exact original development arrays: each family's April-selected head and September-selected head. April q5 is unchanged from its prior model; do not force 4140 into development April.",
        "development_gate_per_comparator": {"each_month_fan_delta_max": 0., "at_least_one_month_strictly_negative": True},
        "confirmation_forward_folds": FORWARD,
        "confirmation_retrospective_fold": "winter",
        "confirmation_gate_per_comparator": {"mean_forward_fan_delta_lt": 0., "minimum_forward_improving": 3, "maximum_each_forward_fan_delta_le": .01, "winter_fan_delta_le": .01},
        "acceptance": "Both independent families must pass their own fixed confirmations before any combined score is evaluated. Then both development gates and both confirmation gates must pass. No threshold, count, weight, family or subgroup rescue after scores.",
        "required_family_acceptances": {
            "capacity": "experiments/results/optimization_v6/fan_classifier_capacity/confirmation/acceptance.json",
            "q5_fan75": "experiments/results/optimization_v6/fan75_q5_combo/confirmation/acceptance.json",
            "q5_original_half_blend": "experiments/results/optimization_v6/fan_extension/fixed_confirmation/acceptance.json"},
        "future_capacity_artifacts": {"root": "experiments/results/optimization_v6/fan_classifier_capacity/confirmation", "folds": CONFIRM,
            "required_per_fold": ["classifier.txt", "classifier.json", "ids.npy", "probability.npy", "quantiles.npy", "component.npy", "baseline_fan.npy", "candidate_fan.npy", "metrics.json"]},
        "operation_order": "Three-mass median with capacity p and q5-extension quantiles; .25 original base median + .75 new three-mass median; clip0..30 then nearest.25. All other targets unchanged.",
        "array_guards": ["Exact validation IDs and ordered lengths; fit IDs, complete labels, observed labels/classes and feature signature/parameters for the corresponding fold.",
            "Capacity saved q equals original same-fold q; q5 saved p equals original p; q5 columns.1/.3/.7/.9 equal original q exactly.",
            "Check head/source bytes against immutable manifests and file inventory; no imported full-data prediction can enter a validation fold.",
            "Reconstruct both comparator final fan arrays bitwise before computing any combined score.",
            "Use the same legacy April-count winter base raw array for both controls and combined median; no re-fitting base or relabeling this as an exact all-September-count backcast."],
        "scoring": "Observed finite fan labels only; raw-unit MAE and weighted delta=.2*fan_delta; equal-weight mean of four forward-month deltas. February is separate, not included in this mean.",
        "reporting": "Record all outcomes including failures; weather/history slices and paired-household bootstrap are descriptive only and cannot select a variant. Reused folds are robustness checks, not untouched independent holdouts.",
        "evaluator_contract": "Before any combined scores: freeze evaluator source and a second immutable inventory of both completed confirmation families, their accepted policies/metrics, all p/q/control arrays/IDs/manifests/models. Recheck source hashes before and after evaluation. If either family rejects, record SKIPPED_DEPENDENCY_REJECTED without computing combined scores.",
        "export_policy": "This declaration exports no production recipe, no full-data arrays and no CSV. A combined production candidate may be exposed only after all gates pass; root owns any subsequent full fit/test inference/submission.",
        "no_training": True, "no_booster_inference": True, "no_test_inference": True,
        "no_public_score_selection": True, "june_excluded": True,
        "source_sha256": source_hashes,
    }
    destination = OUT / "plan.json"
    if destination.exists():
        plan["declared_utc"] = read(destination)["declared_utc"]
        assert plan == read(destination), "Refusing to alter frozen combination plan"
    else:
        assert not (CAP / "confirmation/acceptance.json").exists(), "Freeze before capacity confirmation outcomes"
        assert not any((CAP / "confirmation" / f / "metrics.json").exists() for f in CONFIRM), "Capacity confirmation already scored"
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        OUT.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        shutil.copy2(Path(__file__), OUT / "declarer_source.py")
    print(json.dumps({"plan": str(destination.relative_to(ROOT)), "sha256": sha(destination),
        "files_fingerprinted": len(source_hashes), "scores_computed": False, "production_candidate_exported": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", required=True)
    parser.parse_args()
    prepare()
