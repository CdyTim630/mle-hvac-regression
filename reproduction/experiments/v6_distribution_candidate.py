"""Build/replay the accepted fan75 candidate entirely from audited saved arrays.

No fit or Booster inference. No overwrite of any prior submission or model.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.v6_distribution_blend import sha, array_sha, write_json, processed
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import mixture_median

RESULT = ROOT / "experiments/results/optimization_v6/distribution_blend"
CONFIRM = RESULT / "confirmation"
OUT = RESULT / "candidate_build"
V5 = ROOT / "optimized/three_mass_candidate"
V4 = ROOT / "optimized/frozen_v4"
BASE_KEY = "fan_energy__hurdle_base"
MASS_KEY = "fan_energy__fan_three_mass_thermal"
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
COLUMNS = ["id", *TARGETS]
SUBMISSION = ROOT / "submission_v6_fan75.csv"


def read(path):
    return json.loads(Path(path).read_text())


def check_hashes(mapping, base=ROOT):
    for name, expected in mapping.items():
        if sha(base / name) != expected:
            raise ValueError(f"Changed or corrupt source: {base / name}")


def gate():
    plan, acceptance = read(CONFIRM / "plan.json"), read(CONFIRM / "acceptance.json")
    assert acceptance["plan_sha256"] == sha(CONFIRM / "plan.json")
    assert plan["fan_acceptance"] == {"mean_forward_fan_delta_lt": 0., "maximum_each_forward_fan_delta_le": .01,
        "winter_fan_delta_le": .01, "minimum_forward_folds_strictly_improved": 3}
    assert plan["forward_folds"] == ["march", "may", "july", "august"]
    check_hashes(plan["source_sha256"])
    metrics = read(CONFIRM / "fan_metrics.json")
    assert set(metrics) == {"march", "may", "july", "august", "winter"}
    deltas = {}
    for fold, result in metrics.items():
        assert read(CONFIRM / fold / "fan_metrics.json") == result
        delta = result["candidate"]["overall"]["mae"] - result["baseline"]["overall"]["mae"]
        assert abs(delta - result["fan_mae_delta"]) < 1e-12
        assert abs(.2 * delta - result["weighted_score_delta"]) < 1e-12
        assert acceptance["fan_deltas"][fold] == delta
        assert result["control_bitwise_reconstructed"]
        deltas[fold] = delta
    forward = [deltas[f] for f in plan["forward_folds"]]
    tests = {"mean_forward_lt0": float(np.mean(forward)) < 0,
             "all_forward_le0.01": all(d <= .01 for d in forward),
             "winter_le0.01": deltas["winter"] <= .01,
             "at_least3of4_forward_improve": sum(d < 0 for d in forward) >= 3}
    assert tests == acceptance["fan_tests"] and all(tests.values()) and acceptance["fan_passed"]
    assert not any(acceptance["bias_passed"].values()), "This builder supports fan-only replacement"
    return deltas


def source_contract():
    prior_audit = read(V5 / "full_audit.json")
    assert prior_audit["status"] == "passed" and prior_audit["rows"] == 883200
    for key in ["byte_for_byte_equal_to_independent_predict_only_replay", "p_q_and_final_fan_reconstruction_exact", "full_fit_ids_and_fan_labels_manifest_exact"]:
        assert prior_audit[key]
    assert sha(ROOT / prior_audit["submission"]) == prior_audit["submission_sha256"]
    assert sha(ROOT / prior_audit["replay_submission"]) == prior_audit["replay_submission_sha256"] == prior_audit["submission_sha256"]
    check_hashes(prior_audit["all_checkpoint_files_unchanged_by_replay"], V5)
    contract = read(V5 / "pipeline_contract.json")
    check_hashes(contract["sources"])
    check_hashes(contract["protected_files"])
    # Feature matrices are not consumed: verify raw ID/fit-label inputs and sample.
    for key in ["experiments/cache/train.pkl", "experiments/cache/test.pkl", "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv"]:
        check_hashes({key: contract["inputs"][key]})
    audit4 = read(V4 / "test/final_audit.json")
    base_hashes = {name: value for name, value in audit4["model_artifact_sha256"].items() if f"/{BASE_KEY}/" in name}
    assert len(base_hashes) == 9
    check_hashes(base_hashes, V4)
    recipe = read(RESULT / "candidate_recipe.json")
    original = read(V5 / "recipe.json")
    assert recipe["components"] == original["components"]
    assert recipe["targets"]["fan_energy"]["members"] == [{"component": BASE_KEY, "weight": .25}, {"component": MASS_KEY, "weight": .75}]
    comparable = copy.deepcopy(recipe)
    comparable["description"] = original["description"]
    comparable["targets"]["fan_energy"]["members"] = original["targets"]["fan_energy"]["members"]
    assert comparable == original, "Recipe changed beyond selected fan weights and description"
    paths = [Path(__file__), ROOT / "experiments/v6_distribution_blend.py", RESULT / "candidate_recipe.json", RESULT / "selection.json",
             CONFIRM / "plan.json", CONFIRM / "acceptance.json", CONFIRM / "fan_metrics.json", CONFIRM / "provenance_erratum.json",
             V5 / "full_audit.json", V5 / "pipeline_contract.json", V5 / "recipe.json", V4 / "test/final_audit.json",
             ROOT / prior_audit["submission"], ROOT / prior_audit["replay_submission"]]
    paths += [CONFIRM / fold / "fan_metrics.json" for fold in ["march", "may", "july", "august", "winter"]]
    sources = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    sources.update({str((V5 / name).relative_to(ROOT)): value for name, value in prior_audit["all_checkpoint_files_unchanged_by_replay"].items()})
    sources.update({str((V4 / name).relative_to(ROOT)): value for name, value in base_hashes.items()})
    return {"source_sha256": sources, "prior_pipeline_contract_sha256": sha(V5 / "pipeline_contract.json"),
            "recipe_sha256": sha(RESULT / "candidate_recipe.json"), "acceptance_sha256": sha(CONFIRM / "acceptance.json"),
            "mode": "Audited-array replay only; no new fit or Booster inference", "numpy": np.__version__, "pandas": pd.__version__}, recipe, contract


def read_component(directory, spec, train, test, feature_signature):
    meta = read(directory / "manifest.json")
    assert meta["spec"] == spec
    assert meta["fit_ids_sha256"] == array_sha(train.id.to_numpy())
    assert meta["fit_labels_sha256"] == array_sha(train.fan_energy.to_numpy())
    assert meta["feature_signature"] == feature_signature
    np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), test.id.to_numpy())
    p, q = np.load(directory / "probability.npy"), np.load(directory / "quantiles.npy")
    values = three_mass_median(p, q) if spec["kind"] == "fan_three_mass" else mixture_median(p, q, spec["levels"])
    np.testing.assert_array_equal(values, np.load(directory / "predictions.npy"))
    assert np.isfinite(values).all()
    return values


def write_checked_csv(frame, destination, original):
    assert destination == SUBMISSION or destination == OUT / "submission_replay.csv"
    tmp = destination.with_suffix(".tmp.csv")
    if tmp.exists():
        raise ValueError(f"Unexpected existing temporary file: {tmp}")
    frame.to_csv(tmp, index=False, float_format="%.17g")
    replay = pd.read_csv(tmp, float_precision="round_trip")
    assert list(replay.columns) == COLUMNS
    np.testing.assert_array_equal(replay.id.to_numpy(), frame.id.to_numpy())
    np.testing.assert_array_equal(replay[TARGETS].to_numpy(), frame[TARGETS].to_numpy())
    np.testing.assert_array_equal(replay[TARGETS[:3]].to_numpy(), original)
    values = replay[TARGETS].to_numpy()
    assert np.isfinite(values).all() and (values[:, 1:] >= 0).all()
    assert (values[:, 1:3] <= 60).all() and (values[:, 3] <= 30).all()
    assert np.equal(values[:, 1:] * 4, np.round(values[:, 1:] * 4)).all()
    digest = sha(tmp)
    if destination.exists():
        assert sha(destination) == digest, "Refusing to overwrite a different existing CSV"
        tmp.unlink()
    else:
        tmp.replace(destination)
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Separate invocation must reproduce existing candidate byte-for-byte")
    args = parser.parse_args()
    deltas = gate()
    current, recipe, prior_contract = source_contract()
    OUT.mkdir(parents=True, exist_ok=True)
    marker = OUT / "build_contract.json"
    if marker.exists():
        assert read(marker) == current, "Builder contract changed"
    elif args.replay:
        raise ValueError("Replay requires an existing successful build")
    else:
        write_json(marker, current)
        shutil.copy2(Path(__file__), OUT / "v6_distribution_candidate_source.py")
        shutil.copy2(RESULT / "candidate_recipe.json", OUT / "recipe.json")
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    assert len(test) == 883200 and test.id.is_unique
    base = read_component(V4 / "test/models/fan_energy" / BASE_KEY, recipe["components"][BASE_KEY], train, test, prior_contract["feature_signature"])
    mass = read_component(V5 / "test/models/fan_energy" / MASS_KEY, recipe["components"][MASS_KEY], train, test, prior_contract["feature_signature"])
    original_fan = processed(.5 * base + .5 * mass)
    candidate_fan = processed(.25 * base + .75 * mass)
    baseline = pd.read_csv(ROOT / "submission_three_mass_candidate.csv", float_precision="round_trip")
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv")
    assert list(baseline.columns) == list(sample.columns) == COLUMNS
    assert len(baseline) == len(sample) == 883200 and baseline.id.is_unique and sample.id.is_unique
    assert set(test.id) == set(baseline.id) == set(sample.id)
    baseline = baseline.set_index("id").loc[sample.id].reset_index()
    original_aligned = pd.Series(original_fan, index=test.id).loc[sample.id].to_numpy()
    np.testing.assert_array_equal(original_aligned, baseline.fan_energy.to_numpy())
    original = baseline[TARGETS[:3]].to_numpy().copy()
    baseline["fan_energy"] = pd.Series(candidate_fan, index=test.id).loc[sample.id].to_numpy()
    destination = OUT / "submission_replay.csv" if args.replay else SUBMISSION
    if args.replay:
        assert sha(SUBMISSION) == read(OUT / "candidate_audit.json")["submission_sha256"]
    digest = write_checked_csv(baseline, destination, original)
    check_hashes(current["source_sha256"])
    audit = {"status": "passed", "mode": "array_replay" if args.replay else "array_build", "rows": len(baseline),
             "submission": str(destination.relative_to(ROOT)), "submission_sha256": digest,
             "recipe_sha256": current["recipe_sha256"], "source_contract_sha256": sha(marker),
             "acceptance_sha256": current["acceptance_sha256"], "confirmation_fan_deltas": deltas,
             "other_three_columns_round_trip_bitwise_unchanged": True, "original_fan_half_mix_reconstructed_exactly": True,
             "raw_component_ids_match_test_exactly": True, "sample_id_order_exact": True,
             "all_finite_nonnegative_energy": True, "energy_caps_and_quarter_grid": True,
             "all_source_checkpoint_and_artifact_hashes_match_prior_audits": True,
             "no_model_training_or_booster_inference": True,
             "changed_fan_rows": int(np.count_nonzero(candidate_fan != original_fan)),
             "mean_absolute_fan_change": float(np.abs(candidate_fan - original_fan).mean()),
             "other_three_values_sha256": array_sha(original),
             "winter_provenance_erratum": read(CONFIRM / "provenance_erratum.json"),
             "test_accuracy_unknown": True}
    if args.replay:
        assert digest == sha(SUBMISSION)
        audit["byte_for_byte_equal_to_separate_build"] = True
    else:
        np.save(OUT / "test_ids.npy", test.id.to_numpy())
        np.save(OUT / "candidate_fan.npy", candidate_fan)
    write_json(OUT / ("replay_audit.json" if args.replay else "candidate_audit.json"), audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
