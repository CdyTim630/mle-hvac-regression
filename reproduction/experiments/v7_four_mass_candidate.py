"""Gated full-data four-state fan builder; current-best files stay immutable.

Prepare is allowed only after development, five-fold, and whole-Q1 gates pass.
Fit trains six fixed heads. Predict-only rejects incomplete/corrupt bundles and
replays saved models with training disabled. No Kaggle/network operations.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v7_fan_four_mass as four
from experiments import v7_confirm_four_mass as confirmation
from experiments import v6_fan75_q5_candidate as best

OUT = ROOT / "optimized/four_mass_candidate"
MODEL = OUT / "test/models/fan_energy" / four.KEY
SOURCE_CSV = ROOT / "submission_v6_fan75_q5.csv"
SUBMISSION = ROOT / "submission_v7_four_mass.csv"
Q1 = four.OUT / "whole_q1"
REVIEW = ROOT / "experiments/results/optimization_v7/independent_review"
HEADS = ["classifier", *map(str, four.LEVELS)]
TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
COLUMNS = ["id", *TARGETS]


def gates():
    """Recompute numerical gates; flags alone do not authorize production."""
    confirmation.development_passed()
    accepted = four.read(confirmation.OUT / "acceptance.json")
    assert accepted["passed"] and all(accepted["gates"].values())
    assert accepted["confirmation_plan_sha256"] == four.sha(confirmation.OUT / "plan.json")
    four.verify(accepted["result_sha256"])
    deltas = {}
    for fold in confirmation.FOLDS:
        report = four.read(confirmation.OUT / fold / "metrics.json")
        four.verify(four.read(confirmation.OUT / fold / "integrity.json")["files_sha256"])
        delta = report["candidate"]["overall"]["mae"] - report["baseline"]["overall"]["mae"]
        assert delta == report["fan_delta"] == accepted["deltas"][fold]
        deltas[fold] = delta
    forward = [deltas[name] for name in confirmation.FORWARD]
    assert np.mean(forward) < 0 and sum(x < 0 for x in forward) >= 3
    assert max(forward) <= .01 and deltas["winter"] <= 0
    independent = four.read(REVIEW / "confirmation_arrays_audit.json")
    assert independent["status"] == "passed" and independent["audit_mode"] == "all_five_final"
    assert independent["decision_sha256"] == four.sha(confirmation.OUT / "acceptance.json")
    assert all(independent["gates_recomputed"].values()) and independent["all_protected_unchanged"]
    assert independent["contract_sha256"] == four.sha(REVIEW / "confirmation_audit_contract.json")
    assert independent["audit_source_sha256"] == four.sha(REVIEW / "audit_confirmation_arrays.py")
    for fold in confirmation.FOLDS:
        assert independent["folds"][fold]["metrics_sha256"] == four.sha(confirmation.OUT / fold / "metrics.json")
        assert independent["folds"][fold]["integrity_sha256"] == four.sha(confirmation.OUT / fold / "integrity.json")
        owner = "model_review" if fold in ["winter", "march", "may"] else "feature_search"
        replay = four.read(confirmation.OUT / f"replay_{fold}_{owner}.json")
        assert replay["passed"] and replay["training_calls"] == 0 and replay["model_prediction_metrics_bytes_unchanged"]
        assert replay["integrity_sha256"] == four.sha(confirmation.OUT / fold / "integrity.json")
    q1 = four.read(Q1 / "acceptance.json")
    qp = four.read(Q1 / "plan.json")
    qm = four.read(Q1 / "metrics.json")
    assert q1["passed"] and all(q1["gates"].values())
    assert q1["five_fold_acceptance_sha256"] == four.sha(confirmation.OUT / "acceptance.json")
    assert q1["plan_sha256"] == four.sha(Q1 / "plan.json")
    assert q1["Q1_metrics_sha256"] == four.sha(Q1 / "metrics.json")
    assert q1["February_replay_sha256"] == four.sha(Q1 / "february_replay_audit.json")
    assert four.sha(ROOT / "experiments/v7_four_mass_q1.py") == four.sha(Q1 / "source.py")
    four.verify(qp["source_sha256"])
    four.verify(four.read(Q1 / "integrity.json")["files_sha256"])
    replay = four.read(Q1 / "replay_audit.json")
    assert replay["all_arrays_metrics_acceptance_exact"] and replay["training_calls"] == 0
    assert replay["acceptance_sha256"] == four.sha(Q1 / "acceptance.json")
    for name, item in [("quarter", qm["quarter"]), *qm["monthly"].items()]:
        delta = item["candidate_mae"] - item["baseline_mae"]
        assert delta == item["fan_delta"] and abs(.2 * delta - item["weighted_delta"]) < 1e-12
        assert delta < 0 if name == "quarter" else delta <= .01
    assert set(qm["monthly"]) == {"1", "2", "3"}
    return {"five_fold_acceptance_sha256": four.sha(confirmation.OUT / "acceptance.json"),
            "five_fold_independent_audit_sha256": four.sha(REVIEW / "confirmation_arrays_audit.json"),
            "Q1_acceptance_sha256": four.sha(Q1 / "acceptance.json"),
            "Q1_integrity_sha256": four.sha(Q1 / "integrity.json"),
            "Q1_replay_sha256": four.sha(Q1 / "replay_audit.json")}


def upstream_files():
    plan = four.read(best.OUT / "production_plan.json")
    mapping = dict(plan["source_sha256"])
    fit, replay = [four.read(best.OUT / name) for name in ["fit_audit.json", "replay_audit.json"]]
    assert fit["status"] == replay["status"] == "passed"
    assert replay["independent_replay_CSV_byte_equal"]
    assert four.sha(SOURCE_CSV) == fit["submission_sha256"] == replay["submission_sha256"]
    for field, name in [("pipeline_contract_sha256", "pipeline_contract.json"), ("recipe_sha256", "recipe.json")]:
        assert fit[field] == replay[field] == four.sha(best.OUT / name)
    integrity = four.read(best.MODEL / "model_integrity.json")
    assert integrity == fit["new_model_sha256"] == replay["new_model_sha256"]
    assert integrity["manifest_sha256"] == four.sha(best.MODEL / "manifest.json")
    for group in ["model_sha256", "support_sha256"]:
        for name, digest in integrity[group].items():
            assert four.sha(best.MODEL / name) == digest
    independent = ROOT / "experiments/results/optimization_v6/fan75_q5_independent_audit.json"
    audit = four.read(independent)
    assert audit["status"] == "passed" and audit["submission_sha256"] == four.sha(SOURCE_CSV)
    paths = [Path(__file__), ROOT / "experiments/v6_fan75_q5_candidate.py", independent, SOURCE_CSV,
             best.OUT / "fit_audit.json", best.OUT / "replay_audit.json", best.OUT / "production_plan.json",
             best.OUT / "pipeline_contract.json", best.OUT / "recipe.json", four.OUT / "plan.json",
             four.OUT / "development/selection.json", confirmation.OUT / "plan.json", confirmation.OUT / "acceptance.json"]
    paths += [p for p in best.MODEL.rglob("*") if p.is_file()]
    paths += [p for p in Q1.rglob("*") if p.is_file()]
    paths += [REVIEW / name for name in ["confirmation_arrays_audit.json", "confirmation_audit_contract.json", "audit_confirmation_arrays.py"]]
    paths += list(confirmation.OUT.glob("replay_*_*.json"))
    mapping.update(four.read(four.OUT / "plan.json")["source_sha256"])
    mapping.update(four.read(confirmation.OUT / "plan.json")["source_sha256"])
    mapping.update(four.read(confirmation.OUT / "acceptance.json")["result_sha256"])
    for fold in confirmation.FOLDS:
        mapping.update(four.read(confirmation.OUT / fold / "integrity.json")["files_sha256"])
    mapping.update({str(p.relative_to(ROOT)): four.sha(p) for p in paths})
    four.verify(mapping)
    return mapping


def candidate_recipe():
    recipe = copy.deepcopy(four.read(best.OUT / "recipe.json"))
    old = recipe["components"].pop(best.NEW_KEY)
    new = dict(old, kind="fan_four_mass", source="experiments/v7_four_mass_candidate.py",
               class_labels={"zero": 0, "five": 1, "other_interior": 2, "thirty": 3},
               mass_values=[0, 5, 30],
               conditional_labels="Observed 0<fan_energy<30 excluding fan_energy=5")
    dev = four.read(four.OUT / "plan.json")
    for name in ["features", "categorical_features", "parameters", "levels"]:
        assert new[name] == dev[name]
    assert new["rounds"] == four.COUNTS["september"]
    assert recipe["targets"]["fan_energy"] == {"members": [
        {"component": best.BASE_KEY, "weight": .25}, {"component": best.NEW_KEY, "weight": .75}],
        "local_weight": 0, "zero_threshold": 0, "cap": 30}
    recipe["components"][four.KEY] = new
    for member in recipe["targets"]["fan_energy"]["members"]:
        if member["component"] == best.NEW_KEY:
            member["component"] = four.KEY
    recipe["description"] = "Fixed four-state fan replacement; dedicated v7 builder; unchanged other three targets."
    return recipe


def prepare():
    contract = gates()
    recipe = candidate_recipe()
    sources = upstream_files()
    dev = four.read(four.OUT / "plan.json")
    assert recipe["components"][four.KEY]["features"] == dev["features"]
    plan = {"gates": contract, "source_sha256": sources, "recipe": recipe,
            "fixed_counts": four.COUNTS["september"], "threads": 3,
            "training": "All observed training rows for classifier; only 0<Y<30 excluding5 for five quantiles; no validation dataset or early stopping",
            "prediction": "Four normalized class probabilities, sorted/clipped conditional quantiles, full-mixture median; .25 existing audited base+.75 candidate; clip0..30 then nearest.25",
            "csv": "Only last field replaced; preserve ID and other three target raw bytes; never overwrite different CSV",
            "predict_only": "Requires complete inventory before features load; lgb.train disabled; exact first-prediction and CSV replay",
            "feature_signature": four.read(best.OUT / "production_plan.json")["feature_signature"],
            "versions": dev["versions"]}
    path = OUT / "production_plan.json"
    if path.exists():
        plan["declared_utc"] = four.read(path)["declared_utc"]
        assert plan == four.read(path)
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        four.immutable(path, plan)
        shutil.copy2(Path(__file__), OUT / "builder_source.py")
        four.immutable(OUT / "recipe.json", recipe)
    print(path, flush=True)


def verify_complete():
    inventory = four.read(OUT / "test/integrity.json")
    paths = {str(p.relative_to(ROOT)) for p in (OUT / "test").rglob("*") if p.is_file() and p != OUT / "test/integrity.json"}
    assert paths == set(inventory["files_sha256"]), "Changed complete checkpoint inventory"
    for name, digest in inventory["files_sha256"].items():
        assert four.sha(ROOT / name) == digest, f"Missing or corrupt checkpoint: {name}"
    assert inventory["production_plan_sha256"] == four.sha(OUT / "production_plan.json")
    return inventory


def baseline(train, test, plan):
    oldspec = four.read(best.OUT / "recipe.json")["components"][best.NEW_KEY]
    assert four.read(best.MODEL / "manifest.json") == best.expected_manifest(oldspec, train, plan["feature_signature"])
    np.testing.assert_array_equal(np.load(best.MODEL / "prediction_ids.npy"), test.id.to_numpy())
    p, q = [np.load(best.MODEL / (name + ".npy")) for name in ["probability", "quantiles"]]
    np.testing.assert_array_equal(p, np.load(best.OLD_MODEL / "probability.npy"))
    np.testing.assert_array_equal(q[:, [0, 1, 3, 4]], np.load(best.OLD_MODEL / "quantiles.npy")[:, [0, 1, 3, 4]])
    np.testing.assert_array_equal(q[:, 2], np.load(best.MODEL / "q05_first_prediction.npy"))
    old = four.three_mass_median(p, q)
    np.testing.assert_array_equal(old, np.load(best.MODEL / "predictions.npy"))
    folder = best.V4 / "test/models/fan_energy" / best.BASE_KEY
    spec = plan["recipe"]["components"][best.BASE_KEY]
    assert four.read(folder / "manifest.json") == best.expected_manifest(spec, train, plan["feature_signature"])
    np.testing.assert_array_equal(np.load(folder / "prediction_ids.npy"), test.id.to_numpy())
    base = np.load(folder / "predictions.npy")
    np.testing.assert_array_equal(base, four.mixture_median(np.load(folder / "probability.npy"), np.load(folder / "quantiles.npy"), [.1, .3, .5]))
    return base, four.processed(.25 * base + .75 * old)


def write_csv(test, fan, oldfan, replay, expected_rows=883200):
    source = pd.read_csv(SOURCE_CSV, float_precision="round_trip")
    sample = pd.read_csv(ROOT / "ntu-115-1-ml-learning-tech-reg-game/sample_submission.csv")
    assert list(source.columns) == list(sample.columns) == COLUMNS
    assert len(test) == len(source) == len(sample) == expected_rows
    assert test.id.is_unique and sample.id.is_unique and source.id.is_unique
    np.testing.assert_array_equal(source.id.to_numpy(), sample.id.to_numpy())
    assert set(test.id) == set(sample.id)
    arranged = pd.Series(fan, index=test.id).loc[sample.id].to_numpy()
    np.testing.assert_array_equal(pd.Series(oldfan, index=test.id).loc[sample.id].to_numpy(), source.fan_energy.to_numpy())
    destination = OUT / "submission_replay.csv" if replay else SUBMISSION
    tmp = destination.with_suffix(".tmp.csv")
    assert not tmp.exists(), "Preserve unexpected partial CSV"
    with SOURCE_CSV.open("rb") as old, tmp.open("xb") as new:
        header = old.readline()
        assert header.rstrip(b"\r\n").decode() == ",".join(COLUMNS)
        new.write(header)
        count = 0
        for count, (line, value) in enumerate(zip(old, arranged, strict=True), 1):
            prefix = line.rstrip(b"\r\n").rsplit(b",", 1)[0]
            assert prefix.count(b",") == 3
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            new.write(prefix + b"," + format(float(value), ".17g").encode() + ending)
        assert count == expected_rows
    result = pd.read_csv(tmp, float_precision="round_trip")
    np.testing.assert_array_equal(result.id.to_numpy(), sample.id.to_numpy())
    np.testing.assert_array_equal(result[TARGETS[:3]].to_numpy(), source[TARGETS[:3]].to_numpy())
    np.testing.assert_array_equal(result.fan_energy.to_numpy(), arranged)
    with SOURCE_CSV.open("rb") as old, tmp.open("rb") as new:
        assert old.readline() == new.readline()
        for a, b in zip(old, new, strict=True):
            assert a.rsplit(b",", 1)[0] == b.rsplit(b",", 1)[0]
    values = result[TARGETS].to_numpy()
    assert np.isfinite(values).all() and (values[:, 1:] >= 0).all()
    assert (values[:, 1:3] <= 60).all() and (values[:, 3] <= 30).all()
    assert np.equal(values[:, 1:] * 4, np.round(values[:, 1:] * 4)).all()
    if destination.exists():
        assert four.sha(tmp) == four.sha(destination), "Different existing CSV is protected"
        tmp.unlink()
    else:
        tmp.replace(destination)
    if replay:
        assert four.sha(destination) == four.sha(SUBMISSION)
    return destination


def forbidden(*args, **kwargs):
    raise RuntimeError("Predict-only forbids training")


def execute(replay=False):
    plan = four.read(OUT / "production_plan.json")
    four.verify(plan["source_sha256"])
    assert four.sha(Path(__file__)) == four.sha(OUT / "builder_source.py")
    assert gates() == plan["gates"]
    assert four.read(OUT / "recipe.json") == plan["recipe"]
    assert plan["fixed_counts"] == four.COUNTS["september"]
    assert plan["versions"] == {"lightgbm": four.lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    if replay:
        before = verify_complete()
        four.lgb.train = forbidden
    elif (OUT / "test/integrity.json").exists():
        verify_complete()
    train, test = [pd.read_pickle(ROOT / f"experiments/cache/{name}.pkl") for name in ["train", "test"]]
    assert len(test) == 883200 and test.id.is_unique and not set(TARGETS).intersection(test.columns)
    base, oldfan = baseline(train, test, plan)
    dev = four.read(four.OUT / "plan.json")
    X, XV = [four.load_features(name, "thermal") for name in ["train", "test"]]
    assert train.index.equals(X.index) and test.index.equals(XV.index)
    assert list(X.columns) == list(XV.columns) == dev["features"]
    observed = train.fan_energy.notna().to_numpy()
    inside = observed & train.fan_energy.gt(0) & train.fan_energy.lt(30) & train.fan_energy.ne(5)
    p, _ = four.fit_head("classifier", train, test.id.to_numpy(), X, XV, observed,
                        four.classes(train.loc[observed, "fan_energy"]), plan["fixed_counts"]["classifier"], MODEL, dev, replay)
    quantiles = []
    for alpha in four.LEVELS:
        pred, _ = four.fit_head(str(alpha), train, test.id.to_numpy(), X, XV, inside,
                               train.loc[inside, "fan_energy"].to_numpy(), plan["fixed_counts"][str(alpha)], MODEL, dev, replay)
        quantiles.append(pred)
    q = np.column_stack(quantiles)
    component = four.four_mass_median(p, q)
    fan = four.processed(.25 * base + .75 * component)
    for name, values in [("prediction_ids", test.id.to_numpy()), ("probability", p), ("quantiles", q),
                         ("component", component), ("base", base), ("baseline_fan", oldfan), ("candidate_fan", fan)]:
        four.immutable(OUT / "test" / (name + ".npy"), values)
    four.immutable(OUT / "test/manifest.json", {
        "production_plan_sha256": four.sha(OUT / "production_plan.json"), "gates": plan["gates"],
        "recipe_sha256": four.sha(OUT / "recipe.json"), "fit_ids_sha256": four.array_sha(train.id.to_numpy()),
        "fit_labels_sha256": four.array_sha(train.fan_energy.to_numpy()), "evaluation_ids_sha256": four.array_sha(test.id.to_numpy()),
        "feature_signature": plan["feature_signature"], "classifier_class_counts": np.bincount(four.classes(train.loc[observed, "fan_energy"]), minlength=4).tolist(),
        "conditional_rows": int(inside.sum()), "fixed_counts": plan["fixed_counts"], "early_stopping": False})
    files = sorted(p for p in (OUT / "test").rglob("*") if p.is_file() and p.name != "integrity.json")
    four.immutable(OUT / "test/integrity.json", {"production_plan_sha256": four.sha(OUT / "production_plan.json"),
        "files_sha256": {str(p.relative_to(ROOT)): four.sha(p) for p in files}})
    complete = verify_complete()
    if replay:
        assert complete == before
    destination = write_csv(test, fan, oldfan, replay)
    four.verify(plan["source_sha256"])
    assert gates() == plan["gates"]
    audit = {"status": "passed", "mode": "predict_only" if replay else "fixed_six_head_fit", "rows": len(test),
             "production_plan_sha256": four.sha(OUT / "production_plan.json"), "integrity_sha256": four.sha(OUT / "test/integrity.json"),
             "submission": str(destination.relative_to(ROOT)), "submission_sha256": four.sha(destination),
             "other_three_fields_bytes_and_round_trip_values_exact": True, "audited_base_reconstructed_exact": True,
             "baseline_best_q5_fan75_reconstructed_exact": True, "finite_caps_quarter_grid": True,
             "sample_ID_order_exact": True, "all_six_first_predictions_exact": True, "test_accuracy_unknown": True}
    if replay:
        audit.update(training_calls=0, all_checkpoint_bytes_unchanged=True, separate_CSV_byte_equal=True)
    four.immutable(OUT / ("replay_audit.json" if replay else "fit_audit.json"), audit)
    print(audit, flush=True)
    del X, XV
    gc.collect()


def selfcheck():
    """Small local fixture only; no fits, real test inference, or real CSV writes."""
    global ROOT, OUT, SOURCE_CSV, SUBMISSION
    before = ROOT, OUT, SOURCE_CSV, SUBMISSION
    try:
        with tempfile.TemporaryDirectory(prefix="four_mass_csv_test_") as tmp:
            ROOT = Path(tmp); OUT = ROOT / "out"; OUT.mkdir()
            SOURCE_CSV = ROOT / "source.csv"; SUBMISSION = ROOT / "new.csv"
            SOURCE_CSV.write_text(",".join(COLUMNS) + "\n13,7.01e1,2.2500,0,0\n10,70.0000,0,1.250000,1\n11,69.5,0.2500,0,30\n")
            folder = ROOT / "ntu-115-1-ml-learning-tech-reg-game"; folder.mkdir()
            pd.read_csv(SOURCE_CSV).to_csv(folder / "sample_submission.csv", index=False)
            test = pd.DataFrame({"id": [10, 11, 13]})
            write_csv(test, np.array([1.25, 29.75, .25]), np.array([1., 30., 0.]), False, 3)
            write_csv(test, np.array([1.25, 29.75, .25]), np.array([1., 30., 0.]), True, 3)
            try:
                write_csv(pd.DataFrame({"id": [10, 10, 13]}), np.zeros(3), np.zeros(3), False, 3)
            except AssertionError:
                pass
            else:
                raise AssertionError("Duplicate IDs accepted")
            try:
                write_csv(test, np.zeros(3), np.array([1., 30., 0.]), False, 3)
            except AssertionError:
                pass
            else:
                raise AssertionError("Overwriting different CSV was allowed")
            four.write_json(OUT / "production_plan.json", {"fixture": True})
            check = OUT / "test/model.txt"; check.parent.mkdir(); check.write_text("model bytes\n")
            four.write_json(OUT / "test/integrity.json", {
                "production_plan_sha256": four.sha(OUT / "production_plan.json"),
                "files_sha256": {str(check.relative_to(ROOT)): four.sha(check)}})
            verify_complete()
            for mode in ["corrupt", "missing"]:
                if mode == "corrupt": check.write_text("different bytes\n")
                else: check.unlink()
                try: verify_complete()
                except AssertionError: pass
                else: raise AssertionError(f"{mode} bundle was accepted")
    finally:
        ROOT, OUT, SOURCE_CSV, SUBMISSION = before
    print({"CSV_raw_fields_and_replay_exact": True, "shuffled_ID_alignment": True,
           "duplicate_ID_rejected": True, "corrupt_or_missing_checkpoint_rejected": True,
           "different_CSV_overwrite_rejected": True, "median_selfcheck": four.selfcheck()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--fit", action="store_true")
    group.add_argument("--predict-only", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
    elif args.prepare_only:
        prepare()
    else:
        execute(replay=args.predict_only)
