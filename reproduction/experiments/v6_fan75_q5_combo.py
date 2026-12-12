"""Predeclared array-only combination: accepted fan75 plus frozen q.5 extension.

Never trains or calls Booster prediction. Confirm waits for all five frozen
q5-only confirmation bundles before reading any combination score. June absent.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.v6_distribution_blend import sha, array_sha, write_json, processed, score_slices, bootstrap
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import mixture_median

OUT = ROOT / "experiments/results/optimization_v6/fan75_q5_combo"
FAN75 = ROOT / "experiments/results/optimization_v6/distribution_blend"
DEV = ROOT / "experiments/results/optimization_v6/fan_extension/serialized_prefix_v2"
Q5CONF = ROOT / "experiments/results/optimization_v6/fan_extension/fixed_confirmation"
OLD = ROOT / "experiments/results/fan_three_mass"
V5 = ROOT / "experiments/results/optimization_v5"
BASE_KEY = "fan_energy__hurdle_base"
OLD_KEY = "fan_energy__fan_three_mass_thermal"
Q5_KEY = "fan_energy__fan_three_mass_thermal_v6_extension"
NEW_KEY = "fan_energy__fan_three_mass_thermal_v6_fan75_q5"
FORWARD = {"march": 3, "may": 5, "july": 7, "august": 8}
CONFIRM = dict(FORWARD, winter=2)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_hashes(mapping):
    for name, expected in mapping.items():
        assert sha(ROOT / name) == expected, f"Changed source: {name}"


def old_locations(fold, recipe):
    if fold in {"may", "july"}:
        source = V5 / "new_forward_three_mass" / fold
        return (source / "components" / digest(recipe["components"][BASE_KEY])[:16],
                source / "components" / digest(recipe["components"][OLD_KEY])[:16])
    base = None if fold == "winter" else ROOT / "optimized/frozen_v4" / fold / "models/fan_energy" / BASE_KEY
    return base, V5 / "existing_folds_three_mass" / fold / "new_component" / OLD_KEY


def prepare():
    selected = read(DEV / "selection.json")
    assert selected["selected_variant"] == "q5_only"
    extension_path = ROOT / selected["recipe_path"]
    assert sha(extension_path) == selected["recipe_sha256"]
    old = read(FAN75 / "candidate_recipe.json")
    extension = read(extension_path)
    oldspec, newspec = old["components"][OLD_KEY], extension["components"][Q5_KEY]
    assert newspec["rounds"]["0.5"] == 4140
    for key in set(oldspec) | set(newspec):
        if key not in {"source", "rounds", "rounds_selected_on"}:
            assert oldspec.get(key) == newspec.get(key)
    assert [h for h in oldspec["rounds"] if oldspec["rounds"][h] != newspec["rounds"][h]] == ["0.5"]
    fixed = read(Q5CONF / "declaration.json")
    assert fixed["new_spec"] == newspec and fixed["old_spec"] == oldspec and fixed["changed_heads"] == ["0.5"]
    assert read(Q5CONF / "candidate_recipe.json") == extension
    paths = [Path(__file__), ROOT / "experiments/v6_distribution_blend.py", ROOT / "experiments/fan_three_mass.py",
             ROOT / "experiments/hurdle.py", FAN75 / "candidate_recipe.json", FAN75 / "selection.json",
             DEV / "declaration.json", DEV / "selection.json", extension_path,
             Q5CONF / "declaration.json", Q5CONF / "candidate_recipe.json",
             ROOT / "experiments/results/optimization_v6/fan_extension/confirm_extension.py",
             ROOT / "experiments/cache/train.pkl", ROOT / "experiments/cache/frozen_runner_cache_manifest.json"]
    for fold in ["april", "september"]:
        paths += [DEV / fold / name for name in ["ids.npy", "q5_only_quantiles.npy", "metrics.json"]]
        paths += [DEV / fold / "models" / name for name in ["q0.5.txt", "q0.5.json", "q0.5_prediction.npy"]]
        paths += [OLD / fold / name for name in ["id.npy", "probability.npy", "quantiles.npy", "metrics.json"]]
        paths += [ROOT / "experiments/results/hurdle/base" / f"{fold}_{name}.npy" for name in ["id", "prediction", "fan_energy_probability", "fan_energy_quantiles"]]
        paths += [FAN75 / fold / name for name in ["ids.npy", "weight_0.75_fan.npy"]]
    # Old fixed confirmation artifacts are already complete and immutable; new q5 bundles are intentionally not read yet.
    for fold in CONFIRM:
        for directory in old_locations(fold, old):
            if directory is not None:
                paths += [p for p in directory.iterdir() if p.is_file()]
        paths += [FAN75 / "confirmation" / fold / name for name in ["ids.npy", "candidate_fan.npy"]]
    legacy = ROOT / "experiments/results/hurdle/cold_transfer"
    paths += [legacy / name for name in ["cold_transfer_id.npy", "cold_transfer_prediction.npy", "cold_transfer_fan_energy_probability.npy", "cold_transfer_fan_energy_quantiles.npy"]]
    plan = {"hypothesis": "Does frozen q.5-only4140 improve the separately accepted .25base+.75three-mass fan mixture?",
            "development": ["april", "september"], "confirmation": list(CONFIRM), "forward": list(FORWARD),
            "development_gate": "Both processed fan deltas <=0, and at least one <-1e-6. No family or weighting choice after scoring.",
            "confirmation_gate": {"mean_forward_delta_lt": 0., "minimum_forward_improving": 3, "maximum_each_forward_delta_le": .01, "winter_delta_le": .01},
            "fixed_weights": {"base": .25, "three_mass": .75}, "only_changed_head": "0.5", "frozen_q05_rounds": 4140,
            "new_component_key": NEW_KEY, "old_spec": oldspec, "q5_spec": newspec,
            "postprocessing": "Same component median construction, fan cap[0,30] then quarter rounding; all other targets unchanged.",
            "origin_warning": "q5-only was selected using .5/.5; this .25/.75 combination is a separately declared hypothesis. Development April uses April-selected q5 rounds, September uses4140.",
            "confirmation_wait_policy": "Require all five fixed q5 bundles and completed per-fold metrics before any combination confirmation score; verify old heads and p/q columns exactly. Snapshot new completed artifact hashes before scoring.",
            "no_training_or_inference": True, "no_public_score_selection": True,
            "june": "EXCLUDED: q5 June not fitted. Require a separate future declaration before June comparison.",
            "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}}
    path = OUT / "plan.json"
    if path.exists():
        prior = read(path)
        plan["declared_utc"] = prior["declared_utc"]
        assert prior == plan, "Refusing to mutate frozen combination declaration"
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, plan)
        candidate = copy.deepcopy(old)
        candidate["components"][NEW_KEY] = copy.deepcopy(newspec)
        candidate["components"][NEW_KEY]["source"] = "optimization_v6/fan75_q5_combo"
        del candidate["components"][OLD_KEY]
        for member in candidate["targets"]["fan_energy"]["members"]:
            if member["component"] == OLD_KEY: member["component"] = NEW_KEY
        candidate["description"] = "Unselected separately declared fan75 plus q5-only4140 combination; fixed weights and all other targets unchanged."
        write_json(OUT / "candidate_recipe.json", candidate)
    print(path, flush=True)


def slices(fit, valid):
    count = fit.loc[fit.fan_energy.notna()].groupby("household_id").size()
    y = valid.fan_energy.to_numpy(dtype=float)
    return {"overall": np.ones(len(valid), bool), "cold_lt50": valid.Outdoor_Temperature.lt(50).to_numpy(),
            "warm_ge80": valid.Outdoor_Temperature.ge(80).to_numpy(), "new_household": (~valid.household_id.isin(fit.household_id)).to_numpy(),
            "short_history_lt672": valid.household_id.map(count).fillna(0).lt(672).to_numpy(),
            "truth_zero": y == 0, "truth_interior": (y > 0) & (y < 30), "truth_thirty": y == 30}


def compare(fold, fit, valid, base, p, oldq, newq, expected, output):
    np.testing.assert_array_equal(newq[:, [0, 1, 3, 4]], oldq[:, [0, 1, 3, 4]])
    before = processed(.25 * base + .75 * three_mass_median(p, oldq))
    after = processed(.25 * base + .75 * three_mass_median(p, newq))
    np.testing.assert_array_equal(before, expected)
    masks = slices(fit, valid)
    y = valid.fan_energy.to_numpy(dtype=float)
    a, b = [score_slices(y, v, masks) for v in [before, after]]
    delta = b["overall"]["mae"] - a["overall"]["mae"]
    report = {"fold": fold, "baseline": a, "candidate": b, "fan_delta": delta, "weighted_delta": .2 * delta,
              "original_fan75_bitwise_reconstructed": True, "unchanged_quantile_columns_exact": True,
              "id_sha256": array_sha(valid.id.to_numpy()), "bootstrap": bootstrap(valid, before, after, seed=20261011, repetitions=2000)}
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [("ids", valid.id.to_numpy()), ("baseline_fan", before), ("candidate_fan", after)]:
        path = output / f"{name}.npy"
        if path.exists(): np.testing.assert_array_equal(np.load(path), value)
        else: np.save(path, value)
    metrics = output / "metrics.json"
    if metrics.exists(): assert read(metrics) == report
    else: write_json(metrics, report)
    print(json.dumps({"fold": fold, "fan_delta": delta, "weighted_delta": .2 * delta}), flush=True)
    return report


def development(plan):
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    reports = {}
    for fold, month in [("april", 4), ("september", 9)]:
        fit = raw.loc[raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
        valid = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        for path in [OLD / fold / "id.npy", DEV / fold / "ids.npy", FAN75 / fold / "ids.npy", ROOT / "experiments/results/hurdle/base" / f"{fold}_id.npy"]:
            np.testing.assert_array_equal(np.load(path), valid.id.to_numpy())
        prefix = ROOT / "experiments/results/hurdle/base"
        base = np.load(prefix / f"{fold}_prediction.npy")[:, 3]
        rebuilt = mixture_median(np.load(prefix / f"{fold}_fan_energy_probability.npy"), np.load(prefix / f"{fold}_fan_energy_quantiles.npy"), [.1, .3, .5])
        np.testing.assert_allclose(base, rebuilt, rtol=1e-10, atol=1e-10)
        p, oldq = np.load(OLD / fold / "probability.npy"), np.load(OLD / fold / "quantiles.npy")
        newq = np.load(DEV / fold / "q5_only_quantiles.npy")
        info = read(DEV / fold / "models/q0.5.json")
        assert sha(DEV / fold / "models/q0.5.txt") == info["model_sha256"]
        assert info["old_prefix_audit"]["validation_prediction_exact"]
        np.testing.assert_array_equal(newq[:, 2], np.load(DEV / fold / "models/q0.5_prediction.npy"))
        reports[fold] = compare(fold, fit, valid, base, p, oldq, newq, np.load(FAN75 / fold / "weight_0.75_fan.npy"), OUT / "development" / fold)
    values = [r["fan_delta"] for r in reports.values()]
    passed = all(d <= 0 for d in values) and any(d < -1e-6 for d in values)
    summary = {"passed": passed, "plan_sha256": sha(OUT / "plan.json"), "deltas": {f: r["fan_delta"] for f, r in reports.items()},
               "candidate_recipe_sha256": sha(OUT / "candidate_recipe.json"), "no_public_score_selection": True}
    write_json(OUT / "development/acceptance.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def component(directory, spec, fit, valid, signature):
    manifest = read(directory / "manifest.json")
    assert manifest["spec"] == spec
    assert manifest["fit_ids_sha256"] == array_sha(fit.id.to_numpy())
    assert manifest["fit_labels_sha256"] == array_sha(fit.fan_energy.to_numpy())
    assert manifest["feature_signature"] == signature
    np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), valid.id.to_numpy())
    p, q = np.load(directory / "probability.npy"), np.load(directory / "quantiles.npy")
    value = three_mass_median(p, q) if spec["kind"] == "fan_three_mass" else mixture_median(p, q, spec["levels"])
    np.testing.assert_array_equal(value, np.load(directory / "predictions.npy"))
    return value, p, q


def confirmation(plan):
    assert read(OUT / "development/acceptance.json")["passed"], "Development did not pass"
    required = []
    for fold in CONFIRM:
        folder = Q5CONF / fold
        required += [folder / name for name in ["metrics.json", "ids.npy", "baseline_fan.npy", "candidate_fan.npy"]]
        required += [folder / "new_component" / name for name in ["manifest.json", "prediction_ids.npy", "probability.npy", "quantiles.npy", "predictions.npy", "first_fit_provenance.json", "classifier.txt", "q0.1.txt", "q0.3.txt", "q0.5.txt", "q0.7.txt", "q0.9.txt"]]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        write_json(OUT / "confirmation_wait_status.json", {"status": "WAITING", "missing": missing, "no_scores_computed": True})
        print(f"WAITING for {len(missing)} frozen q5 artifacts; no combination confirmation scored", flush=True)
        return
    inventory = {str(path.relative_to(ROOT)): sha(path) for path in required}
    marker = OUT / "confirmation_input_inventory.json"
    if marker.exists(): assert read(marker) == inventory
    else: write_json(marker, inventory)
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    old_recipe = read(FAN75 / "candidate_recipe.json")
    signature = read(ROOT / "experiments/cache/frozen_runner_cache_manifest.json")
    reports = {}
    for fold, month in CONFIRM.items():
        fit = raw.loc[raw.timestamp.dt.month.ge(4) if fold == "winter" else raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
        valid = raw.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
        for path in [Q5CONF / fold / "ids.npy", FAN75 / "confirmation" / fold / "ids.npy"]:
            np.testing.assert_array_equal(np.load(path), valid.id.to_numpy())
        base_dir, old_dir = old_locations(fold, old_recipe)
        _, p, oldq = component(old_dir, plan["old_spec"], fit, valid, signature)
        new_dir = Q5CONF / fold / "new_component"
        newvalue, newp, newq = component(new_dir, plan["q5_spec"], fit, valid, signature)
        np.testing.assert_array_equal(p, newp)
        provenance = read(new_dir / "first_fit_provenance.json")
        assert provenance["trained_heads_this_run"] == ["0.5"]
        assert set(provenance["copied_exact_heads"]) == {"classifier", "0.1", "0.3", "0.7", "0.9"}
        for head in provenance["copied_exact_heads"]:
            filename = "classifier.txt" if head == "classifier" else f"q{head}.txt"
            assert sha(new_dir / filename) == sha(old_dir / filename) == provenance["copied_exact_heads"][head]["sha256"]
        with (new_dir / "q0.5.txt").open() as stream:
            assert sum(line.startswith("Tree=") for line in stream) == 4140
        if base_dir is None:
            legacy = ROOT / "experiments/results/hurdle/cold_transfer"
            np.testing.assert_array_equal(np.load(legacy / "cold_transfer_id.npy"), valid.id.to_numpy())
            base = np.load(legacy / "cold_transfer_prediction.npy")[:, 3]
            rebuilt = mixture_median(np.load(legacy / "cold_transfer_fan_energy_probability.npy"), np.load(legacy / "cold_transfer_fan_energy_quantiles.npy"), [.1, .3, .5])
            np.testing.assert_allclose(base, rebuilt, rtol=1e-7, atol=1e-5)
        else:
            base, _, _ = component(base_dir, old_recipe["components"][BASE_KEY], fit, valid, signature)
        np.testing.assert_array_equal(processed(.5 * base + .5 * newvalue), np.load(Q5CONF / fold / "candidate_fan.npy"))
        reports[fold] = compare(fold, fit, valid, base, p, oldq, newq, np.load(FAN75 / "confirmation" / fold / "candidate_fan.npy"), OUT / "confirmation" / fold)
    values = [reports[f]["fan_delta"] for f in FORWARD]
    gates = {"mean_forward_lt0": float(np.mean(values)) < 0, "at_least3of4_improve": sum(d < 0 for d in values) >= 3,
             "no_forward_gt0.01": all(d <= .01 for d in values), "winter_le0.01": reports["winter"]["fan_delta"] <= .01}
    verify_hashes(inventory)
    write_json(OUT / "confirmation/acceptance.json", {"passed": all(gates.values()), "gates": gates,
        "plan_sha256": sha(OUT / "plan.json"), "candidate_recipe_sha256": sha(OUT / "candidate_recipe.json"),
        "deltas": {f: r["fan_delta"] for f, r in reports.items()}, "mean_forward_delta": float(np.mean(values)),
        "artifact_inventory_sha256": sha(marker), "june_excluded": True, "no_training_or_inference": True})
    print(json.dumps(read(OUT / "confirmation/acceptance.json"), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--development", action="store_true")
    group.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        prepare()
    else:
        plan = read(OUT / "plan.json")
        verify_hashes(plan["source_sha256"])
        if args.development: development(plan)
        else: confirmation(plan)
        verify_hashes(plan["source_sha256"])
