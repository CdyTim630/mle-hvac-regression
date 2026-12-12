"""Build/replay the accepted capacity+q5 CSV from audited full-data arrays.

No model fitting or Booster prediction. Both upstream fit and independent
predict-only audits must pass. --prepare-only freezes sources without loading
test arrays; --build freezes completed upstream bytes before array assembly.
Only a new submission_v6_capacity_q5.csv and isolated artifacts are written.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.v6_distribution_blend import sha, array_sha, processed, write_json
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import mixture_median
from experiments import v6_capacity_q5_combination as comparison

OUT = ROOT / "optimized/capacity_q5_candidate"
RESULT = comparison.OUT
CAP = ROOT / "optimized/fan75_capacity_candidate"
Q5 = ROOT / "optimized/fan75_q5_candidate"
BASE = ROOT / "optimized/frozen_v4/test/models/fan_energy/fan_energy__hurdle_base"
OLD = ROOT / "optimized/three_mass_candidate/test/models/fan_energy/fan_energy__fan_three_mass_thermal"
CAPKEY = "fan_energy__fan_three_mass_capacity241"
Q5KEY = "fan_energy__fan_three_mass_thermal_v6_fan75_q5"
NEWKEY = comparison.NEW_KEY
CM = CAP / "test/models/fan_energy" / CAPKEY
QM = Q5 / "test/models/fan_energy" / Q5KEY
MODEL = OUT / "test/derived_component"
SUBMISSION = ROOT / "submission_v6_capacity_q5.csv"
SOURCE_CSV = ROOT / "submission_v6_fan75.csv"
Q5_AUDIT = ROOT / "experiments/results/optimization_v6/fan75_q5_independent_audit.json"
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
COLUMNS = ["id", *TARGETS]
HEADS = ["classifier", "0.1", "0.3", "0.5", "0.7", "0.9"]


def read(path):
    return json.loads(Path(path).read_text())


def verify(mapping, root=ROOT):
    for name, expected in mapping.items():
        assert sha(root / name) == expected, f"Missing/changed required source: {name}"


def immutable(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Refusing to replace existing artifact: {path}"
    elif path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value)
    else: write_json(path, value)


def accepted_combo():
    acceptance = read(RESULT / "acceptance.json")
    assert acceptance["accepted"] is True and acceptance["both_independent_families_passed"] is True
    assert acceptance["policy_sha256"] == comparison.POLICY_SHA == sha(RESULT / "plan.json")
    assert acceptance["candidate_recipe_sha256"] == sha(RESULT / "candidate_recipe.json")
    assert acceptance["evaluator_contract_sha256"] == sha(RESULT / "evaluator_contract.json")
    assert acceptance["completed_input_inventory_sha256"] == sha(RESULT / "completed_input_inventory.json")
    verify(read(RESULT / "completed_input_inventory.json")["files_sha256"])
    for name in comparison.COMPARATORS:
        record = acceptance["gates"][name]
        assert comparison.development_gates(record["development_deltas"]) == record["development"]
        assert comparison.forward_gates(record["confirmation_deltas"]) == record["confirmation"]
        assert all(record["development"].values()) and all(record["confirmation"].values())
        for stage, deltas in [("development", record["development_deltas"]), ("confirmation", record["confirmation_deltas"])]:
            for fold, delta in deltas.items():
                path = RESULT / stage / fold / "metrics.json"
                assert sha(path) == acceptance["metric_sha256"][f"{stage}/{fold}"]
                metrics = read(path)
                result = metrics["comparisons"][name]
                assert metrics["candidate"]["overall"]["mae"] - result["baseline"]["overall"]["mae"] == delta == result["fan_delta"]
    return acceptance


def prepare():
    accepted_combo()
    recipe = read(RESULT / "candidate_recipe.json")
    spec = recipe["components"][NEWKEY]
    assert spec["rounds"]["classifier"] == 241 and spec["rounds"]["0.5"] == 4140
    assert recipe["targets"]["fan_energy"]["members"] == [
        {"component": "fan_energy__hurdle_base", "weight": .25}, {"component": NEWKEY, "weight": .75}]
    paths = [Path(__file__), ROOT / "experiments/v6_capacity_q5_combination.py",
        ROOT / "experiments/v6_capacity_candidate.py", ROOT / "experiments/v6_fan75_q5_candidate.py",
        ROOT / "experiments/v6_audit_capacity_candidate.py",
        ROOT / "experiments/results/optimization_v6/audit_fan75_q5.py",
        ROOT / "experiments/results/optimization_v6/audit_fan75.py",
        ROOT / "experiments/v6_distribution_blend.py", ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py",
        RESULT / "plan.json", RESULT / "evaluator_contract.json", RESULT / "acceptance.json", RESULT / "candidate_recipe.json",
        RESULT / "completed_input_inventory.json", SOURCE_CSV,
        ROOT / "experiments/cache/train.pkl", ROOT / "experiments/cache/test.pkl",
        ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv"]
    for upstream in [CAP, Q5]:
        paths += [upstream / name for name in ["production_plan.json", "pipeline_contract.json", "recipe.json", "builder_source.py"]]
    paths += [p for folder in [BASE, OLD] for p in folder.iterdir() if p.is_file()]
    mapping = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}
    plan = {"purpose": "Assemble accepted fixed .25base+.75three-mass using independently replayed capacity p and q5-extended q; no new fits or inference.",
        "candidate_recipe_sha256": sha(RESULT / "candidate_recipe.json"), "combined_spec": spec,
        "required_upstream_audits": [str((upstream / name).relative_to(ROOT)) for upstream in [CAP, Q5] for name in ["fit_audit.json", "replay_audit.json"]]
            + [str((CAP / "full_audit.json").relative_to(ROOT)), str(Q5_AUDIT.relative_to(ROOT))],
        "upstream_model_directories": {"capacity": str(CM.relative_to(ROOT)), "q5": str(QM.relative_to(ROOT)), "base": str(BASE.relative_to(ROOT))},
        "required_counts": {"classifier": 241, "classifier_trees": 723, "0.1": 448, "0.3": 1063, "0.5": 4140, "0.7": 2000, "0.9": 1599},
        "operation_order": "three_mass_median(capacity probability, q5 quantiles); .25*original base+.75*median; clip0..30 then nearest.25",
        "first_three_targets": "Retain original source fan75 CSV ID and indoor/cooling/heating raw bytes and round-trip values exactly.",
        "input_inventory": "Before loading full-data arrays require all upstream audits PASS, validate their complete model/source manifests, then freeze every model/support/array/ID byte. Every build/replay checks them unchanged.",
        "replay": "Separate process array-only reconstruction from immutable audited upstream bundles; save identical CSV bytes and do not change any existing derived or source arrays.",
        "submission": str(SUBMISSION.relative_to(ROOT)), "source_submission": str(SOURCE_CSV.relative_to(ROOT)),
        "no_training": True, "no_booster_prediction": True, "no_submission_action": True,
        "source_sha256": mapping, "numpy": np.__version__, "pandas": pd.__version__}
    path = OUT / "production_plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert plan == read(path)
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, plan)
        shutil.copy2(Path(__file__), OUT / "builder_source.py")
        shutil.copy2(RESULT / "candidate_recipe.json", OUT / "recipe.json")
    print(json.dumps({"production_plan_sha256": sha(path), "source_sha256": sha(Path(__file__)), "arrays_loaded": False}))


def require_audits(paths):
    for path in paths:
        assert read(path)["status"] == "passed", f"Upstream audit not passed: {path}"


def inventory(plan, replay):
    require_audits([ROOT / name for name in plan["required_upstream_audits"]])
    files = dict(plan["source_sha256"])
    for upstream, folder in [(CAP, CM), (Q5, QM)]:
        production = read(upstream / "production_plan.json")
        verify(production["source_sha256"])
        for name, value in production["source_sha256"].items():
            if name in files: assert files[name] == value
            files[name] = value
        fit, repeat = [read(upstream / name) for name in ["fit_audit.json", "replay_audit.json"]]
        assert repeat["independent_replay_CSV_byte_equal"] is True
        assert fit["pipeline_contract_sha256"] == repeat["pipeline_contract_sha256"] == sha(upstream / "pipeline_contract.json")
        assert fit["recipe_sha256"] == repeat["recipe_sha256"] == sha(upstream / "recipe.json")
        csv_path = ROOT / fit["submission"]
        assert sha(csv_path) == sha(upstream / "submission_replay.csv") == fit["submission_sha256"] == repeat["submission_sha256"]
        integrity = read(folder / "model_integrity.json")
        assert integrity == fit["new_model_sha256"] == repeat["new_model_sha256"], "Model/support integrity must match both completed upstream audits"
        assert integrity["manifest_sha256"] == sha(folder / "manifest.json")
        for name, value in {**integrity["model_sha256"], **integrity["support_sha256"]}.items(): assert sha(folder / name) == value
        required = ["manifest.json", "prediction_ids.npy", "probability.npy", "quantiles.npy", "predictions.npy", "model_integrity.json"]
        assert all((folder / name).is_file() for name in required)
        paths = [p for p in folder.rglob("*") if p.is_file()]
        paths += [upstream / name for name in ["fit_audit.json", "replay_audit.json", "submission_replay.csv"]] + [csv_path]
        files.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    full = read(CAP / "full_audit.json")
    current = {str(p.relative_to(CAP)): sha(p) for p in CM.rglob("*") if p.is_file()}
    assert current == full["complete_checkpoint_inventory"]
    assert full["submission_sha256"] == read(CAP / "fit_audit.json")["submission_sha256"]
    assert read(Q5_AUDIT)["submission_sha256"] == read(Q5 / "fit_audit.json")["submission_sha256"]
    files.update({name: sha(ROOT / name) for name in plan["required_upstream_audits"]})
    verify(files)
    path = OUT / "completed_input_inventory.json"
    value = {"production_plan_sha256": sha(OUT / "production_plan.json"), "upstream_fit_and_independent_replay_audits_passed": True, "files_sha256": files}
    if replay: assert path.is_file(), "Replay requires a completed build inventory"
    immutable(path, value)
    return files


def assert_ids(ids, expected):
    assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(ids, expected)


def manifest(folder, train, test, spec=None):
    record = read(folder / "manifest.json")
    if spec is not None: assert record["spec"] == spec
    assert record["fit_ids_sha256"] == array_sha(train.id.to_numpy())
    assert record["fit_labels_sha256"] == array_sha(train.fan_energy.to_numpy())
    assert_ids(np.load(folder / "prediction_ids.npy"), test.id.to_numpy())
    return record


def assemble(plan, train, test):
    recipe = read(OUT / "recipe.json")
    cs, qs = read(CAP / "recipe.json")["components"][CAPKEY], read(Q5 / "recipe.json")["components"][Q5KEY]
    cm, qm = manifest(CM, train, test, cs), manifest(QM, train, test, qs)
    bm = manifest(BASE, train, test, recipe["components"]["fan_energy__hurdle_base"])
    om = manifest(OLD, train, test)
    assert cm["feature_signature"] == qm["feature_signature"] == bm["feature_signature"] == om["feature_signature"]
    spec = plan["combined_spec"]
    restored = copy.deepcopy(spec)
    restored["source"], restored["rounds"]["0.5"] = cs["source"], cs["rounds"]["0.5"]
    assert restored == cs
    for key in ["features", "categorical_features", "parameters", "levels", "mass_values", "target"]: assert cs[key] == qs[key] == spec[key]
    assert cs["rounds"]["classifier"] == 241 and qs["rounds"]["0.5"] == 4140
    for h in ["0.1", "0.3", "0.7", "0.9"]: assert cs["rounds"][h] == qs["rounds"][h] == spec["rounds"][h]
    p, q = np.load(CM / "probability.npy"), np.load(QM / "quantiles.npy")
    np.testing.assert_array_equal(p, np.load(CM / "classifier_first_probability.npy"))
    np.testing.assert_array_equal(q[:, 2], np.load(QM / "q05_first_prediction.npy"))
    old_p, old_q = np.load(OLD / "probability.npy"), np.load(OLD / "quantiles.npy")
    np.testing.assert_array_equal(np.load(CM / "quantiles.npy"), old_q)
    np.testing.assert_array_equal(np.load(QM / "probability.npy"), old_p)
    np.testing.assert_array_equal(q[:, [0, 1, 3, 4]], old_q[:, [0, 1, 3, 4]])
    assert p.shape == (len(test), 3) and q.shape == (len(test), 5)
    assert np.isfinite(p).all() and np.isfinite(q).all() and (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-14)
    for folder, pv, qv in [(CM, p, old_q), (QM, old_p, q), (OLD, old_p, old_q)]:
        np.testing.assert_array_equal(three_mass_median(pv, qv), np.load(folder / "predictions.npy"))
    base = np.load(BASE / "predictions.npy")
    np.testing.assert_array_equal(base, mixture_median(np.load(BASE / "probability.npy"), np.load(BASE / "quantiles.npy"), [.1, .3, .5]))
    heads = {}
    for head in HEADS:
        filename = "classifier.txt" if head == "classifier" else f"q{head}.txt"
        path = (CM if head == "classifier" else QM) / filename
        trees = sum(line.startswith("Tree=") for line in path.open())
        assert trees == spec["rounds"][head] * (3 if head == "classifier" else 1)
        if head not in ["classifier", "0.5"]: assert sha(path) == sha(OLD / filename) == sha(CM / filename)
        heads[head] = {"path": str(path.relative_to(ROOT)), "sha256": sha(path), "trees": trees}
    component = three_mass_median(p, q)
    values = {"combined": processed(.25 * base + .75 * component),
        "fan75": processed(.25 * base + .75 * three_mass_median(old_p, old_q)),
        "capacity": processed(.25 * base + .75 * three_mass_median(p, old_q)),
        "q5": processed(.25 * base + .75 * three_mass_median(old_p, q))}
    for key, path in [("fan75", SOURCE_CSV), ("capacity", ROOT / read(CAP / "fit_audit.json")["submission"]),
                      ("q5", ROOT / read(Q5 / "fit_audit.json")["submission"])]:
        frame = pd.read_csv(path, float_precision="round_trip")
        assert frame.id.is_unique and set(frame.id) == set(test.id)
        np.testing.assert_array_equal(frame.set_index("id").loc[test.id, "fan_energy"].to_numpy(), values[key])
    for name, value in [("prediction_ids", test.id.to_numpy()), ("probability", p), ("quantiles", q),
                        ("component", component), ("fan_energy", values["combined"])]:
        immutable(MODEL / f"{name}.npy", value)
    immutable(MODEL / "provenance.json", {"kind": "derived_from_independently_replayed_heads", "spec": spec,
        "fit_ids_sha256": cm["fit_ids_sha256"], "fit_labels_sha256": cm["fit_labels_sha256"],
        "feature_signature": cm["feature_signature"], "head_sources": heads,
        "completed_input_inventory_sha256": sha(OUT / "completed_input_inventory.json"), "new_training_or_inference": False})
    return values, heads


def write_csv(source_path, sample_path, test_ids, oldfan, newfan, destination, expected_rows):
    source = pd.read_csv(source_path, float_precision="round_trip")
    sample = pd.read_csv(sample_path)
    assert list(source) == list(sample) == COLUMNS
    assert len(source) == len(sample) == len(test_ids) == expected_rows
    assert source.id.is_unique and sample.id.is_unique and len(np.unique(test_ids)) == len(test_ids)
    assert_ids(source.id.to_numpy(), sample.id.to_numpy())
    assert set(test_ids) == set(sample.id)
    old = pd.Series(oldfan, index=test_ids).loc[sample.id].to_numpy()
    new = pd.Series(newfan, index=test_ids).loc[sample.id].to_numpy()
    np.testing.assert_array_equal(old, source.fan_energy.to_numpy())
    tmp = destination.with_suffix(".tmp.csv")
    assert not tmp.exists(), "Inspect unexpected partial CSV before resuming"
    with source_path.open("rb") as first, tmp.open("wb") as output:
        header = first.readline()
        assert header.rstrip(b"\r\n").decode() == ",".join(COLUMNS)
        output.write(header)
        count = 0
        for count, (line, value) in enumerate(zip(first, new, strict=True), 1):
            prefix = line.rstrip(b"\r\n").rsplit(b",", 1)[0]
            assert prefix.count(b",") == 3
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            output.write(prefix + b"," + format(float(value), ".17g").encode() + ending)
        assert count == expected_rows
    frame = pd.read_csv(tmp, float_precision="round_trip")
    np.testing.assert_array_equal(frame[COLUMNS[:4]].to_numpy(), source[COLUMNS[:4]].to_numpy())
    np.testing.assert_array_equal(frame.fan_energy.to_numpy(), new)
    with source_path.open("rb") as first, tmp.open("rb") as output:
        assert first.readline() == output.readline()
        for a, b in zip(first, output, strict=True): assert a.rsplit(b",", 1)[0] == b.rsplit(b",", 1)[0]
    values = frame[TARGETS].to_numpy()
    assert np.isfinite(values).all() and (values[:, 1:] >= 0).all()
    assert (values[:, 1:3] <= 60).all() and (values[:, 3] <= 30).all()
    np.testing.assert_array_equal(values[:, 1:] * 4, np.round(values[:, 1:] * 4))
    if destination.exists():
        assert sha(destination) == sha(tmp), "Refusing to overwrite different existing CSV"
        tmp.unlink()
    else: tmp.replace(destination)


def run(replay):
    plan = read(OUT / "production_plan.json")
    verify(plan["source_sha256"])
    accepted_combo()
    if replay:
        prior = read(OUT / "build_audit.json")
        assert prior["status"] == "passed"
        current = {str(p.relative_to(OUT)): sha(p) for p in MODEL.rglob("*") if p.is_file()}
        assert current == prior["derived_artifact_sha256"], "Replay rejects missing, added or changed derived artifacts"
        assert sha(SUBMISSION) == prior["submission_sha256"], "Replay rejects changed or missing original output"
    files = inventory(plan, replay)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    values, heads = assemble(plan, train, test)
    destination = OUT / "submission_replay.csv" if replay else SUBMISSION
    write_csv(SOURCE_CSV, ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv",
        test.id.to_numpy(), values["fan75"], values["combined"], destination, 883200)
    if replay: assert sha(destination) == sha(SUBMISSION)
    monthly = {}
    for month in [10, 11, 12]:
        take = test.timestamp.dt.month.eq(month).to_numpy()
        new = values["combined"][take]
        monthly[str(month)] = {"rows": int(take.sum()), "means": {k: float(v[take].mean()) for k, v in values.items()},
            "changed_rows_vs_fan75": int(np.count_nonzero(new != values["fan75"][take])),
            "mean_absolute_change_vs_fan75": float(np.abs(new - values["fan75"][take]).mean()),
            "zero_fraction": float((new == 0).mean()), "thirty_fraction": float((new == 30).mean()),
            "minimum": float(new.min()), "maximum": float(new.max())}
    verify(files)
    model_files = {str(p.relative_to(OUT)): sha(p) for p in MODEL.rglob("*") if p.is_file()}
    if replay: assert model_files == read(OUT / "build_audit.json")["derived_artifact_sha256"]
    audit = {"status": "passed", "mode": "array_only_replay" if replay else "array_only_build", "rows": len(test),
        "submission_sha256": sha(destination), "submission": str(destination.relative_to(ROOT)),
        "production_plan_sha256": sha(OUT / "production_plan.json"), "recipe_sha256": sha(OUT / "recipe.json"),
        "completed_input_inventory_sha256": sha(OUT / "completed_input_inventory.json"),
        "all_upstream_fit_and_independent_predict_only_audits_passed": True,
        "test_ID_order_and_fit_label_manifests_exact": True, "all_source_model_and_array_bytes_unchanged": True,
        "source_fan75_and_both_upstream_CSV_fans_reconstructed_exact": True,
        "other_three_fields_and_ID_raw_bytes_and_roundtrip_values_exact": True,
        "finite_nonnegative_caps_quarter_grid_passed": True, "head_sources": heads,
        "derived_artifact_sha256": model_files, "monthly_fan_sanity": monthly,
        "no_training_or_booster_prediction": True, "test_accuracy_unknown": True}
    if replay: audit["independent_array_replay_CSV_bytes_exact"] = True
    immutable(OUT / ("replay_audit.json" if replay else "build_audit.json"), audit)
    print(json.dumps(audit, indent=2), flush=True)


def selfcheck():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.csv"
        source.write_bytes((",".join(COLUMNS) + "\n13,7.01e1,2.250000,0.0000,0\n10,70.000000000000000,0,1.2500,1\n11,69.500000,0.250000,0,30\n").encode())
        sample = root / "sample.csv"
        pd.DataFrame({"id": [13, 10, 11], **{t: [0, 0, 0] for t in TARGETS}}).to_csv(sample, index=False)
        ids, old, new = np.array([10, 11, 13]), np.array([1., 30., 0.]), np.array([1.25, 29.75, .25])
        a, b = root / "a.csv", root / "b.csv"
        write_csv(source, sample, ids, old, new, a, 3)
        write_csv(source, sample, ids, old, new, b, 3)
        assert sha(a) == sha(b)
        try: assert_ids(ids[[1, 0, 2]], ids)
        except AssertionError: pass
        else: raise AssertionError("Misordered bundle IDs were accepted")
        record = root / "audit.json"
        try: require_audits([record])
        except FileNotFoundError: pass
        else: raise AssertionError("Missing audit accepted")
        write_json(record, {"status": "failed"})
        try: require_audits([record])
        except AssertionError: pass
        else: raise AssertionError("Failed audit accepted")
        write_json(record, {"status": "passed"})
        require_audits([record])
        mapping = {"audit.json": sha(record)}
        record.write_text("corrupt")
        try: verify(mapping, root)
        except AssertionError: pass
        else: raise AssertionError("Corrupt input accepted")
        record.unlink()
        try: verify(mapping, root)
        except FileNotFoundError: pass
        else: raise AssertionError("Missing input accepted")
        try: write_csv(source, sample, ids, old, new + .25, a, 3)
        except AssertionError: pass
        else: raise AssertionError("Different existing CSV overwritten")
    print("PASS: shuffled output-ID alignment, bundle-ID mismatch, missing/failed audit, corrupt/missing bytes, raw other3 CSV fields, replay bytes, overwrite refusal; no fit/inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    group.add_argument("--build", action="store_true")
    group.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.prepare_only: prepare()
    elif args.selfcheck: selfcheck()
    else: run(replay=args.replay)
