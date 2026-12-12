"""Read-only final CSV/checkpoint audit; --capture snapshots before replay."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v6_capacity_candidate as build

OUT, MODEL = build.OUT, build.MODEL
RECORD = OUT / "before_replay_inventory.json"


def inventory():
    return {str(p.relative_to(OUT)): build.sha(p) for p in sorted(MODEL.rglob("*")) if p.is_file()}


def capture():
    assert build.read(OUT / "fit_audit.json")["status"] == "passed"
    value = {"files": inventory(), "submission_sha256": build.sha(build.SUBMISSION),
             "fit_audit_sha256": build.sha(OUT / "fit_audit.json"), "source_sha256": build.sha(Path(__file__))}
    build.immutable_json(RECORD, value)
    print("Captured complete checkpoint filename set and bytes before predict-only replay")


def audit():
    before = build.read(RECORD)
    assert before["source_sha256"] == build.sha(Path(__file__))
    assert before["files"] == inventory(), "Checkpoint file set or bytes changed during replay"
    assert before["fit_audit_sha256"] == build.sha(OUT / "fit_audit.json")
    fit, replay = [build.read(OUT / name) for name in ["fit_audit.json", "replay_audit.json"]]
    assert fit["status"] == replay["status"] == "passed" and replay["independent_replay_CSV_byte_equal"]
    a, b = build.SUBMISSION, OUT / "submission_replay.csv"
    assert build.sha(a) == build.sha(b) == before["submission_sha256"] == fit["submission_sha256"] == replay["submission_sha256"]
    plan = build.read(OUT / "production_plan.json")
    build.verify(plan["source_sha256"])
    assert build.acceptance_contract(plan) == build.read(OUT / "pipeline_contract.json")
    actual, duplicate, original = [pd.read_csv(p, float_precision="round_trip") for p in [a, b, build.SOURCE_CSV]]
    assert list(actual.columns) == build.COLUMNS and len(actual) == 883200 and actual.id.is_unique
    np.testing.assert_array_equal(actual.to_numpy(), duplicate.to_numpy())
    np.testing.assert_array_equal(actual[build.COLUMNS[:4]], original[build.COLUMNS[:4]])
    with a.open("rb") as result, build.SOURCE_CSV.open("rb") as source:
        assert result.readline() == source.readline()
        for x, y in zip(result, source, strict=True): assert x.rsplit(b",", 1)[0] == y.rsplit(b",", 1)[0]
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv", usecols=["id"])
    np.testing.assert_array_equal(actual.id, sample.id)
    aligned = actual.set_index("id").loc[test.id]
    values = actual[build.TARGETS].to_numpy()
    assert np.isfinite(values).all() and (values[:,1:] >= 0).all()
    assert (values[:,3] <= 30).all() and np.equal(values[:,3]*4, np.round(values[:,3]*4)).all()
    p, q = np.load(MODEL / "probability.npy"), np.load(MODEL / "quantiles.npy")
    np.testing.assert_array_equal(np.load(MODEL / "prediction_ids.npy"), test.id)
    np.testing.assert_array_equal(q, np.load(build.OLD_MODEL / "quantiles.npy"))
    component = build.three_mass_median(p, q)
    np.testing.assert_array_equal(component, np.load(MODEL / "predictions.npy"))
    base_dir = build.V4 / "test/models/fan_energy" / build.BASE_KEY
    np.testing.assert_array_equal(np.load(base_dir / "prediction_ids.npy"), test.id)
    base = np.load(base_dir / "predictions.npy")
    np.testing.assert_array_equal(build.processed(.25*base+.75*component), aligned.fan_energy)
    heads = {}
    for head in build.HEADS:
        path = MODEL / build.filename(head)
        trees = sum(line.startswith("Tree=") for line in path.open())
        expected = plan["new_spec"]["rounds"][head] * (3 if head == "classifier" else 1)
        assert trees == expected
        if head != "classifier": assert build.sha(path) == build.sha(build.OLD_MODEL / build.filename(head))
        heads[head] = {"trees": trees, "sha256": build.sha(path), "newly_trained": head == "classifier"}
    old = original.set_index("id").loc[test.id].fan_energy.to_numpy()
    new = aligned.fan_energy.to_numpy()
    monthly = {}
    for month in [10,11,12]:
        mask = test.timestamp.dt.month.eq(month).to_numpy()
        monthly[str(month)] = {"rows": int(mask.sum()), "prior_mean": float(old[mask].mean()), "new_mean": float(new[mask].mean()),
            "changed_rows": int((old[mask] != new[mask]).sum()), "new_zero_fraction": float((new[mask] == 0).mean()),
            "new_thirty_fraction": float((new[mask] == 30).mean()), "minimum": float(new[mask].min()), "maximum": float(new[mask].max())}
    result = {"status":"passed", "auditor_source_sha256":build.sha(Path(__file__)), "rows":len(actual),
        "submission_sha256":build.sha(a), "replay_submission_sha256":build.sha(b), "CSV_bytes_and_numeric_values_exact":True,
        "other_three_fields_and_ID_bytes_and_numeric_values_unchanged":True, "complete_checkpoint_set_and_bytes_unchanged":True,
        "protected_source_hashes_unchanged":True, "original_quantiles_and_base_unchanged":True,
        "model_count":len(heads), "total_trees":sum(x["trees"] for x in heads.values()), "new_classifier_trees":723,
        "head_inventory":heads, "monthly_fan_sanity":monthly, "test_accuracy_unknown_without_test_labels":True,
        "fit_audit_sha256":build.sha(OUT/"fit_audit.json"), "replay_audit_sha256":build.sha(OUT/"replay_audit.json"),
        "complete_checkpoint_inventory":inventory()}
    build.immutable_json(OUT / "full_audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--capture", action="store_true")
    group.add_argument("--audit", action="store_true")
    args=parser.parse_args()
    if args.capture: capture()
    else: audit()
