"""Evaluate the frozen capacity+q5 interaction using saved arrays only.

No training, Booster prediction, test arrays, or submission writes. The separate
policy was frozen before capacity confirmation. --prepare-only freezes this
evaluator; --run refuses to score until both independent families pass, then
freezes all completed inputs before loading arrays. Rejections are reported.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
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
from experiments import v6_fan75_q5_combo as source
from experiments.v6_distribution_blend import sha, array_sha, processed, score_slices, bootstrap, write_json
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import mixture_median

OUT = ROOT / "experiments/results/optimization_v6/capacity_q5_combination"
CAP = ROOT / "experiments/results/optimization_v6/fan_classifier_capacity"
CC = CAP / "confirmation"
Q5 = source.OUT
EXT = ROOT / "experiments/results/optimization_v6/fan_extension"
POLICY_SHA = "c454ed0991fed3cd0d0272eb79121bc29beece869b2a61058b42fef055766e74"
DEVELOPMENT = {"april": 4, "september": 9}
FORWARD = {"march": 3, "may": 5, "july": 7, "august": 8}
CONFIRMATION = dict(FORWARD, winter=2)
COMPARATORS = ["capacity_only_fan75", "q5_only_fan75"]
NEW_KEY = "fan_energy__fan_three_mass_capacity241_q5_4140"


def read(path):
    return json.loads(Path(path).read_text())


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(mapping, root=ROOT):
    for name, expected in mapping.items():
        assert sha(root / name) == expected, f"Required artifact changed: {name}"


def immutable(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Frozen output differs: {path}"
    elif path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value)
    else:
        write_json(path, value)


def forward_gates(deltas):
    values = [deltas[f] for f in FORWARD]
    assert np.isfinite(values + [deltas["winter"]]).all()
    return {"forward_mean_lt0": float(np.mean(values)) < 0,
        "at_least3of4_improve": sum(d < 0 for d in values) >= 3,
        "each_forward_le0.01": all(d <= .01 for d in values),
        "winter_le0.01": deltas["winter"] <= .01}


def development_gates(deltas):
    values = [deltas[f] for f in DEVELOPMENT]
    assert np.isfinite(values).all()
    return {"each_month_nonworse": all(d <= 0 for d in values),
        "at_least_one_strict_improvement": any(d < 0 for d in values)}


def prepare():
    assert sha(OUT / "plan.json") == POLICY_SHA
    policy = read(OUT / "plan.json")
    verify(policy["source_sha256"])
    cap = read(CC / "plan.json")
    assert cap["fixed_classifier_rounds"] == policy["fixed_confirmation_classifier_rounds"] == 241
    assert cap["classifier_parameters"] == policy["classifier_parameters"]
    assert cap["acceptance"] == {"mean_forward_fan_delta_lt": 0., "minimum_improving_forward_folds": 3,
        "maximum_each_forward_fan_delta_le": .01, "winter_fan_delta_le": .01}
    paths = [Path(__file__), OUT / "plan.json", OUT / "declarer_source.py",
        ROOT / "experiments/v6_capacity_q5_combination_plan.py",
        ROOT / "experiments/v6_confirm_classifier_capacity.py", CC / "source.py", CC / "plan.json", CC / "candidate_recipe.json",
        ROOT / "experiments/v6_fan75_q5_combo.py", ROOT / "experiments/v6_distribution_blend.py",
        ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py"]
    contract = {"policy_sha256": POLICY_SHA,
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths},
        "array_loading_requires_both_family_confirmations_passed": True,
        "completed_inventory_before_array_loading": True,
        "evaluation_order": "After dependencies pass, evaluate both development months and all five confirmation folds, even if development fails; rejection cannot be rescued by confirmation.",
        "candidate_export_requires_all_gates": True,
        "no_training_or_booster_prediction_or_test_inference": True,
        "numpy": np.__version__, "pandas": pd.__version__}
    path = OUT / "evaluator_contract.json"
    if path.exists():
        contract["declared_utc"] = read(path)["declared_utc"]
        assert read(path) == contract
    else:
        contract["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, contract)
        shutil.copy2(Path(__file__), OUT / "evaluator_source.py")
    print(json.dumps({"evaluator_contract_sha256": sha(path), "source_sha256": sha(Path(__file__)), "scores_computed": False}))


def dependency_state(paths):
    """Inspect JSON status only; callers must gate all label/array loading."""
    missing = [str(p) for p in paths if not p.is_file()]
    if missing: return {"status": "WAITING", "missing": missing, "scores_computed": False}
    rejected = [str(p) for p in paths if read(p).get("passed", read(p).get("accepted")) is not True]
    if rejected: return {"status": "SKIPPED_DEPENDENCY_REJECTED", "rejected": rejected, "scores_computed": False}
    return {"status": "READY", "scores_computed": False}


def accepted_dependencies(policy):
    paths = [ROOT / p for p in policy["required_family_acceptances"].values()]
    state = dependency_state(paths)
    if state["status"] != "READY":
        write_json(OUT / "dependency_status.json", state)
        print(json.dumps(state), flush=True)
        return False
    for directory, plan_path in [(CC, CC / "plan.json"), (Q5 / "confirmation", Q5 / "plan.json")]:
        acceptance = read(directory / "acceptance.json")
        assert acceptance["plan_sha256"] == sha(plan_path)
        assert acceptance["passed"] is True and all(acceptance["gates"].values())
        assert all(forward_gates(acceptance["deltas"]).values())
        assert acceptance["mean_forward_delta"] == float(np.mean([acceptance["deltas"][f] for f in FORWARD]))
        recipe_path = directory / "candidate_recipe.json" if directory == CC else Q5 / "candidate_recipe.json"
        assert acceptance["candidate_recipe_sha256"] == sha(recipe_path)
        for fold in CONFIRMATION:
            path = directory / fold / "metrics.json"
            metrics = read(path)
            delta = metrics["candidate"]["overall"]["mae"] - metrics["baseline"]["overall"]["mae"]
            assert delta == metrics["fan_delta"] == acceptance["deltas"][fold]
            if "metrics_sha256" in acceptance: assert sha(path) == acceptance["metrics_sha256"][fold]
    assert canonical_sha(read(CC / "candidate_recipe.json")) == read(CC / "plan.json")["candidate_recipe_canonical_sha256"]
    q_accept = read(Q5 / "confirmation/acceptance.json")
    assert sha(Q5 / "confirmation_input_inventory.json") == q_accept["artifact_inventory_sha256"]
    original = read(EXT / "fixed_confirmation/acceptance.json")
    assert original["accepted"] is True and all(forward_gates(original["fan_deltas"]).values())
    assert original["declaration_sha256"] == sha(EXT / "fixed_confirmation/declaration.json")
    assert read(Q5 / "development/acceptance.json")["passed"] is True
    assert read(CAP / "selection.json")["development_passed"] is True
    return True


def bind_completed_inputs(policy, evaluator):
    mapping = {}
    def merge(values):
        for name, value in values.items():
            if name in mapping: assert mapping[name] == value, name
            mapping[name] = value
    merge(policy["source_sha256"])
    merge(evaluator["source_sha256"])
    merge(read(CC / "plan.json")["source_sha256"])
    merge(read(Q5 / "plan.json")["source_sha256"])
    merge(read(Q5 / "confirmation_input_inventory.json"))
    paths = [CC / "acceptance.json", Q5 / "confirmation/acceptance.json", Q5 / "confirmation_input_inventory.json",
        Q5 / "development/acceptance.json", OUT / "evaluator_contract.json"]
    for fold in CONFIRMATION:
        paths += [CC / fold / name for name in policy["future_capacity_artifacts"]["required_per_fold"]]
    for stage, folds in [("development", DEVELOPMENT), ("confirmation", CONFIRMATION)]:
        for fold in folds:
            paths += [Q5 / stage / fold / name for name in ["ids.npy", "baseline_fan.npy", "candidate_fan.npy", "metrics.json"]]
    merge({str(p.relative_to(ROOT)): sha(p) for p in paths})
    verify(mapping)
    inventory = {"policy_sha256": POLICY_SHA, "evaluator_contract_sha256": sha(OUT / "evaluator_contract.json"),
        "all_family_acceptances_passed_before_array_loading": True, "files_sha256": mapping}
    immutable(OUT / "completed_input_inventory.json", inventory)
    return mapping


def split(raw, fold, month):
    assert raw.timestamp.dt.year.eq(2017).all()
    fm = raw.timestamp.dt.month.ge(4) if fold == "winter" else raw.timestamp.dt.month.lt(month)
    vm = raw.timestamp.dt.month.eq(month)
    assert not (fm & vm).any()
    fit, valid = [raw.loc[m].reset_index(drop=True) for m in [fm, vm]]
    assert fit.id.is_unique and valid.id.is_unique and not fit.id.isin(valid.id).any()
    if fold == "winter": assert fit.timestamp.dt.month.between(4, 9).all()
    else: assert fit.timestamp.max() < valid.timestamp.min()
    return fit, valid


def classifier_contract(folder, fit, valid, confirmation):
    record = read(folder / "classifier.json")
    contract = record["contract"]
    observed = fit.fan_energy.notna().to_numpy()
    y = fit.loc[observed, "fan_energy"].to_numpy()
    labels = np.where(y == 0, 0, np.where(y == 30, 2, 1)).astype(np.int32)
    assert contract["fit_ids_sha256"] == array_sha(fit.id.to_numpy())
    assert contract["observed_fit_ids_sha256"] == array_sha(fit.loc[observed, "id"].to_numpy())
    assert contract["fit_labels_sha256"] == array_sha(fit.fan_energy.to_numpy() if confirmation else y)
    if confirmation: assert contract["observed_fit_labels_sha256"] == array_sha(y)
    assert contract["fit_classes_sha256"] == array_sha(labels)
    assert contract["evaluation_ids_sha256"] == array_sha(valid.id.to_numpy())
    capplan = read(CC / "plan.json")
    assert contract["parameters"] == capplan["classifier_parameters"]
    assert contract["features"] == capplan["features"]
    assert contract["plan_sha256"] == sha((CC if confirmation else CAP) / "plan.json")
    assert record["saved_reload_exact"] is True
    assert sha(folder / "classifier.txt") == record["model_sha256" if confirmation else "sha256"]
    if confirmation:
        assert contract["rounds"] == record["iterations"] == 241
        assert record["trees"] == 723 and record["trained_heads"] == ["classifier"]
        assert record["quantile_training_calls"] == 0
        assert contract["actual_cache_sha256"] == capplan["actual_cache_sha256"]
        assert contract["validation_labels_used_for_training"] is False
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())


def inputs(stage, fold, fit, valid):
    cp = CAP / fold if stage == "development" else CC / fold
    classifier_contract(cp, fit, valid, stage == "confirmation")
    p = np.load(cp / "probability.npy")
    signature = read(ROOT / "experiments/cache/frozen_runner_cache_manifest.json")
    capplan = read(CC / "plan.json")
    if stage == "development":
        old = ROOT / "experiments/results/fan_three_mass" / fold
        prefix = ROOT / "experiments/results/hurdle/base"
        ext = EXT / "serialized_prefix_v2" / fold
        for path in [old / "id.npy", prefix / f"{fold}_id.npy", ext / "ids.npy"]:
            np.testing.assert_array_equal(np.load(path), valid.id.to_numpy())
        old_p, old_q = np.load(old / "probability.npy"), np.load(old / "quantiles.npy")
        q = np.load(ext / "q5_only_quantiles.npy")
        base = np.load(prefix / f"{fold}_prediction.npy")[:, 3]
        rebuilt = mixture_median(np.load(prefix / f"{fold}_fan_energy_probability.npy"),
            np.load(prefix / f"{fold}_fan_energy_quantiles.npy"), [.1, .3, .5])
        np.testing.assert_allclose(base, rebuilt, rtol=1e-10, atol=1e-10)
        head = read(ext / "models/q0.5.json")
        assert sha(ext / "models/q0.5.txt") == head["model_sha256"]
        take = fit.fan_energy.gt(0) & fit.fan_energy.lt(30)
        assert head["contract"]["fit_ids_sha256"] == array_sha(fit.id.to_numpy())
        assert head["contract"]["interior_fit_ids_sha256"] == array_sha(fit.loc[take, "id"].to_numpy())
        assert head["contract"]["interior_fit_labels_sha256"] == array_sha(fit.loc[take, "fan_energy"].to_numpy())
        assert head["contract"]["evaluation_ids_sha256"] == array_sha(valid.id.to_numpy())
        assert head["contract"]["features"] == capplan["features"]
        assert head["selected_rounds"] == (918 if fold == "april" else 4140)
        np.testing.assert_array_equal(q[:, 2], np.load(ext / "models/q0.5_prediction.npy"))
    else:
        olddir = ROOT / capplan["locations"][fold]["mass"]
        _, old_p, old_q = source.component(olddir, capplan["old_spec"], fit, valid, signature)
        ext = EXT / "fixed_confirmation" / fold / "new_component"
        qspec = read(Q5 / "plan.json")["q5_spec"]
        _, saved_p, q = source.component(ext, qspec, fit, valid, signature)
        np.testing.assert_array_equal(old_p, saved_p)
        np.testing.assert_array_equal(old_q, np.load(cp / "quantiles.npy"))
        np.testing.assert_array_equal(three_mass_median(p, old_q), np.load(cp / "component.npy"))
        provenance = read(ext / "first_fit_provenance.json")
        assert provenance["trained_heads_this_run"] == ["0.5"]
        for head in ["classifier", "0.1", "0.3", "0.7", "0.9"]:
            name = "classifier.txt" if head == "classifier" else f"q{head}.txt"
            assert sha(ext / name) == sha(olddir / name) == provenance["copied_exact_heads"][head]["sha256"]
        basedir = capplan["locations"][fold]["base"]
        if basedir:
            base, _, _ = source.component(ROOT / basedir, capplan["base_spec"], fit, valid, signature)
        else:
            legacy = ROOT / "experiments/results/hurdle/cold_transfer"
            np.testing.assert_array_equal(np.load(legacy / "cold_transfer_id.npy"), valid.id.to_numpy())
            base = np.load(legacy / "cold_transfer_prediction.npy")[:, 3]
            rebuilt = mixture_median(np.load(legacy / "cold_transfer_fan_energy_probability.npy"),
                np.load(legacy / "cold_transfer_fan_energy_quantiles.npy"), [.1, .3, .5])
            np.testing.assert_allclose(base, rebuilt, rtol=1e-7, atol=1e-5)
        metrics = read(cp / "metrics.json")
        assert metrics["original_quantiles_sha256"] == array_sha(old_q)
        assert metrics["base_fan_sha256"] == array_sha(base)
    assert p.shape == old_p.shape == (len(valid), 3)
    assert q.shape == old_q.shape == (len(valid), 5)
    assert all(np.isfinite(a).all() for a in [p, old_p, q, old_q, base])
    assert (p >= 0).all() and (p <= 1).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(q[:, [0, 1, 3, 4]], old_q[:, [0, 1, 3, 4]])
    original = processed(.25 * base + .75 * three_mass_median(old_p, old_q))
    capacity = processed(.25 * base + .75 * three_mass_median(p, old_q))
    q5 = processed(.25 * base + .75 * three_mass_median(old_p, q))
    qp = Q5 / stage / fold
    np.testing.assert_array_equal(np.load(qp / "ids.npy"), valid.id.to_numpy())
    for saved in [cp / "baseline_fan.npy", qp / "baseline_fan.npy"]:
        np.testing.assert_array_equal(original, np.load(saved))
    np.testing.assert_array_equal(capacity, np.load(cp / "candidate_fan.npy"))
    np.testing.assert_array_equal(q5, np.load(qp / "candidate_fan.npy"))
    combined = processed(.25 * base + .75 * three_mass_median(p, q))
    return combined, {COMPARATORS[0]: capacity, COMPARATORS[1]: q5}


def evaluate_fold(stage, fold, fit, valid):
    combined, controls = inputs(stage, fold, fit, valid)
    y = valid.fan_energy.to_numpy(dtype=float)
    masks = source.slices(fit, valid)
    count = fit.loc[fit.fan_energy.notna() & fit.Outdoor_Temperature.lt(50)].groupby("household_id").size()
    masks.update(outdoor_le30=valid.Outdoor_Temperature.le(30).to_numpy(),
        no_cold_labels=valid.household_id.map(count).fillna(0).eq(0).to_numpy(),
        cold_support_lt100=valid.household_id.map(count).fillna(0).lt(100).to_numpy())
    candidate = score_slices(y, combined, masks)
    comparisons = {}
    for name, before in controls.items():
        baseline = score_slices(y, before, masks)
        delta = candidate["overall"]["mae"] - baseline["overall"]["mae"]
        comparisons[name] = {"baseline": baseline, "fan_delta": delta, "weighted_delta": .2 * delta,
            "bootstrap": bootstrap(valid, before, combined, seed=20261011, repetitions=2000)}
    report = {"stage": stage, "fold": fold, "total_rows": len(valid), "id_sha256": array_sha(valid.id.to_numpy()),
        "candidate": candidate, "comparisons": comparisons, "comparators_bitwise_reconstructed": True,
        "unchanged_quantile_columns_exact": True, "classifier_and_quantile_same_fold_contracts_verified": True,
        "policy_sha256": POLICY_SHA, "inventory_sha256": sha(OUT / "completed_input_inventory.json"),
        "winter_uses_shared_original_April_count_base": fold == "winter", "no_training_or_inference": True}
    folder = OUT / stage / fold
    immutable(folder / "ids.npy", valid.id.to_numpy())
    immutable(folder / "combined_fan.npy", combined)
    for name, before in controls.items(): immutable(folder / f"{name}.npy", before)
    immutable(folder / "metrics.json", report)
    print(json.dumps({"stage": stage, "fold": fold, "candidate_fan_mae": candidate["overall"]["mae"],
        "deltas": {name: r["fan_delta"] for name, r in comparisons.items()}}), flush=True)
    return report


def run():
    assert sha(OUT / "plan.json") == POLICY_SHA
    policy = read(OUT / "plan.json")
    evaluator = read(OUT / "evaluator_contract.json")
    verify(evaluator["source_sha256"])
    verify(policy["source_sha256"])
    if not accepted_dependencies(policy): return
    mapping = bind_completed_inputs(policy, evaluator)
    # No prediction or label arrays are loaded until both family gates and the
    # immutable inventory above have passed.
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    reports = {}
    for stage, folds in [("development", DEVELOPMENT), ("confirmation", CONFIRMATION)]:
        reports[stage] = {}
        for fold, month in folds.items():
            fit, valid = split(raw, fold, month)
            reports[stage][fold] = evaluate_fold(stage, fold, fit, valid)
    gates = {}
    for comparator in COMPARATORS:
        dev = {f: r["comparisons"][comparator]["fan_delta"] for f, r in reports["development"].items()}
        confirm = {f: r["comparisons"][comparator]["fan_delta"] for f, r in reports["confirmation"].items()}
        gates[comparator] = {"development": development_gates(dev), "confirmation": forward_gates(confirm),
            "development_deltas": dev, "confirmation_deltas": confirm,
            "mean_forward_fan_delta": float(np.mean([confirm[f] for f in FORWARD]))}
    accepted = all(all(g[phase].values()) for g in gates.values() for phase in ["development", "confirmation"])
    verify(mapping)
    result = {"accepted": accepted, "gates": gates, "policy_sha256": POLICY_SHA,
        "evaluator_contract_sha256": sha(OUT / "evaluator_contract.json"),
        "completed_input_inventory_sha256": sha(OUT / "completed_input_inventory.json"),
        "all_inputs_unchanged": True, "both_independent_families_passed": True,
        "production_candidate_exported": accepted, "no_training_inference_or_submission": True,
        "metric_sha256": {f"{stage}/{fold}": sha(OUT / stage / fold / "metrics.json") for stage in reports for fold in reports[stage]}}
    if accepted:
        recipe = copy.deepcopy(read(CC / "candidate_recipe.json"))
        old_key = next(m["component"] for m in recipe["targets"]["fan_energy"]["members"] if m["weight"] == .75)
        spec = recipe["components"].pop(old_key)
        assert spec["rounds"]["classifier"] == 241 and spec["rounds"]["0.5"] == 2000
        assert spec["classifier_parameters"] == policy["classifier_parameters"]
        spec["rounds"]["0.5"] = 4140
        spec["source"] = "optimization_v6/capacity_q5_combination"
        recipe["components"][NEW_KEY] = spec
        for member in recipe["targets"]["fan_energy"]["members"]:
            if member["component"] == old_key: member["component"] = NEW_KEY
        recipe["description"] = "Accepted array-only interaction: capacity241 classifier plus q5=4140, fixed fan75 weights; requires a head-specific production runner."
        immutable(OUT / "candidate_recipe.json", recipe)
        result["candidate_recipe_sha256"] = sha(OUT / "candidate_recipe.json")
    else:
        assert not (OUT / "candidate_recipe.json").exists(), "Rejected interaction cannot expose a production candidate"
    immutable(OUT / "acceptance.json", result)
    print(json.dumps(result, indent=2), flush=True)


def selfcheck():
    # Synthetic scalar gates and temporary files only: no real fold score.
    good = dict(march=-.01, may=-.002, july=-.003, august=0., winter=.01)
    assert all(forward_gates(good).values())
    assert not all(forward_gates(dict(good, august=.010001)).values())
    assert not all(forward_gates(dict(good, winter=.010001)).values())
    assert not all(forward_gates(dict(good, july=0.)).values())
    assert not all(forward_gates(dict(march=-.001, may=-.001, july=-.001, august=.009, winter=0.)).values())
    assert all(development_gates(dict(april=0., september=-1e-12)).values())
    assert not all(development_gates(dict(april=0., september=0.)).values())
    assert not all(development_gates(dict(april=1e-12, september=-.1)).values())
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        a, b = root / "a.json", root / "b.json"
        assert dependency_state([a, b])["status"] == "WAITING"
        write_json(a, {"passed": True}); write_json(b, {"accepted": False})
        assert dependency_state([a, b])["status"] == "SKIPPED_DEPENDENCY_REJECTED"
        write_json(b, {"accepted": True})
        assert dependency_state([a, b])["status"] == "READY"
        mapping = {"a.json": sha(a)}
        verify(mapping, root)
        a.write_text("changed")
        try: verify(mapping, root)
        except AssertionError: pass
        else: raise AssertionError("Corrupt input was accepted")
        a.unlink()
        try: verify(mapping, root)
        except FileNotFoundError: pass
        else: raise AssertionError("Missing input was accepted")
    print("PASS: synthetic gates, missing/rejected dependencies, corrupt/missing hashes; no real fold scoring, training or inference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare_only: prepare()
    elif args.selfcheck: selfcheck()
    else: run()
