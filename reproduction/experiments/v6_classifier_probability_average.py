"""Single frozen 50/50 probability-average hypothesis; saved arrays only.

Compare against accepted capacity+q5, with its exact q/base/postprocessing.
Development failure forbids confirmation. No fit, Booster prediction, CSV,
test inference, weight search, temperature calibration, or network operation.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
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
from experiments import v6_capacity_q5_combination as control
from experiments.v6_distribution_blend import sha, array_sha, processed, score_slices, bootstrap, write_json
from experiments.fan_three_mass import three_mass_median

OUT = ROOT / "experiments/results/optimization_v6/classifier_probability_average"
DEVELOPMENT = {"april": 4, "september": 9}
CONFIRMATION = {"march": 3, "may": 5, "july": 7, "august": 8, "winter": 2}


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Existing immutable output differs: {path}"
    elif path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value)
    else: write_json(path, value)


def average_probability(old, capacity):
    assert old.shape == capacity.shape and old.ndim == 2 and old.shape[1] == 3
    for p in [old, capacity]:
        assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-14)
    return .5 * old + .5 * capacity


def development_gates(deltas):
    values = [deltas[f] for f in DEVELOPMENT]
    assert np.isfinite(values).all()
    return {"each_month_nonworse": max(values) <= 0,
        "mean_weighted_delta_le_minus0.001": float(np.mean(values)) * .2 <= -.001}


def prepare():
    accepted = read(control.OUT / "acceptance.json")
    assert accepted["accepted"] is True
    assert accepted["candidate_recipe_sha256"] == sha(control.OUT / "candidate_recipe.json")
    paths = [Path(__file__), ROOT / "experiments/v6_capacity_q5_combination.py",
        ROOT / "experiments/v6_fan75_q5_combo.py", ROOT / "experiments/v6_distribution_blend.py",
        ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py",
        control.OUT / "acceptance.json", control.OUT / "candidate_recipe.json",
        control.CC / "plan.json", control.Q5 / "plan.json",
        ROOT / "experiments/cache/train.pkl", ROOT / "experiments/cache/frozen_runner_cache_manifest.json"]
    for fold in DEVELOPMENT:
        paths += [control.OUT / "development" / fold / n for n in ["ids.npy", "combined_fan.npy", "metrics.json"]]
        paths += [control.CAP / fold / n for n in ["classifier.txt", "classifier.json", "probability.npy", "ids.npy", "baseline_fan.npy", "candidate_fan.npy"]]
        paths += [control.Q5 / "development" / fold / n for n in ["ids.npy", "baseline_fan.npy", "candidate_fan.npy"]]
        ext = control.EXT / "serialized_prefix_v2" / fold
        paths += [ext / n for n in ["ids.npy", "q5_only_quantiles.npy"]]
        paths += [ext / "models" / n for n in ["q0.5.txt", "q0.5.json", "q0.5_prediction.npy"]]
        old = ROOT / "experiments/results/fan_three_mass" / fold
        paths += [old / n for n in ["id.npy", "probability.npy", "quantiles.npy"]]
        paths += [old / "models" / n for n in ["classifier.txt", "classifier.json"]]
        paths += [ROOT / "experiments/results/hurdle/base" / f"{fold}_{n}.npy" for n in
            ["id", "prediction", "fan_energy_probability", "fan_energy_quantiles"]]
    plan = {"hypothesis": "Equal averaging of original and capacity state probabilities may reduce cross-month classifier variability while retaining the accepted q5 quantiles.",
        "candidate_count": 1, "probability_weights": {"original_three_mass": .5, "capacity": .5},
        "probability_equation": "p_mix=.5*p_original+.5*p_capacity; no temperature, calibration, renormalization or median averaging",
        "fixed_component_weights": {"base": .25, "three_mass": .75},
        "fixed_quantiles": "The accepted q5-extended five-quantile arrays: April development uses its original selected918 q5; September and confirmations use4140. Other quantiles unchanged.",
        "baseline": "Accepted capacity+q5 combination for the identical fold, not original fan75 or q5-only",
        "baseline_recipe_sha256": sha(control.OUT / "candidate_recipe.json"),
        "development_folds": DEVELOPMENT,
        "development_gate": {"each_month_fan_delta_le": 0., "mean_equal_month_weighted_delta_le": -.001},
        "failure_policy": "If development fails, reject this sole candidate, do not read/score its confirmation, do not change probability weights.",
        "confirmation_folds": CONFIRMATION,
        "confirmation_gate": {"mean_forward_fan_delta_lt": 0., "minimum_forward_improving": 3, "each_forward_delta_le": .01, "winter_delta_le": .01},
        "confirmation_input_policy": "Only after development passes: freeze complete source/model/array/ID input inventory before computing any new confirmation prediction or score.",
        "postprocessing": "Same bounded sorted five-quantile three_mass_median(p_mix,q); .25base+.75median; clip0..30 then nearest.25",
        "no_training_or_booster_prediction_or_CSV_or_test_inference": True,
        "no_weight_or_parameter_search": True, "no_public_selection": True,
        "limitation": "Previously known confirmation variability motivated this hypothesis; reusing these folds does not create an independent holdout. February remains the matched retrospective check with the saved April-count base.",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
        "numpy": np.__version__, "pandas": pd.__version__}
    path = OUT / "plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert read(path) == plan
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, plan)
        shutil.copy2(Path(__file__), OUT / "source.py")
    print(json.dumps({"plan_sha256": sha(path), "source_sha256": sha(Path(__file__)), "scores_computed": False}))


def inputs(stage, fold, fit, valid):
    expected, _ = control.inputs(stage, fold, fit, valid)
    folder = control.OUT / stage / fold
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    np.testing.assert_array_equal(expected, np.load(folder / "combined_fan.npy"))
    if stage == "development":
        old = ROOT / "experiments/results/fan_three_mass" / fold
        op = np.load(old / "probability.npy")
        cp = np.load(control.CAP / fold / "probability.npy")
        q = np.load(control.EXT / "serialized_prefix_v2" / fold / "q5_only_quantiles.npy")
        base = np.load(ROOT / "experiments/results/hurdle/base" / f"{fold}_prediction.npy")[:, 3]
    else:
        location = read(control.CC / "plan.json")["locations"][fold]
        op = np.load(ROOT / location["mass"] / "probability.npy")
        cp = np.load(control.CC / fold / "probability.npy")
        q = np.load(control.EXT / "fixed_confirmation" / fold / "new_component/quantiles.npy")
        base = np.load(ROOT / location["base"] / "predictions.npy") if location["base"] else np.load(
            ROOT / "experiments/results/hurdle/cold_transfer/cold_transfer_prediction.npy")[:, 3]
    np.testing.assert_array_equal(processed(.25 * base + .75 * three_mass_median(cp, q)), expected)
    mixed = average_probability(op, cp)
    candidate = processed(.25 * base + .75 * three_mass_median(mixed, q))
    return expected, candidate, mixed, q, base


def evaluate(stage, fold, fit, valid):
    baseline, candidate, p, q, base = inputs(stage, fold, fit, valid)
    y = valid.fan_energy.to_numpy(dtype=float)
    masks = control.source.slices(fit, valid)
    a, b = [score_slices(y, values, masks) for values in [baseline, candidate]]
    delta = b["overall"]["mae"] - a["overall"]["mae"]
    report = {"stage": stage, "fold": fold, "baseline": a, "candidate": b,
        "fan_delta": delta, "weighted_delta": .2 * delta,
        "bootstrap": bootstrap(valid, baseline, candidate, seed=20261011, repetitions=2000),
        "plan_sha256": sha(OUT / "plan.json"), "baseline_bitwise_reconstructed": True,
        "fixed_quantiles_sha256": array_sha(q), "fixed_base_sha256": array_sha(base), "ids_sha256": array_sha(valid.id.to_numpy())}
    directory = OUT / stage / fold
    for name, value in [("ids", valid.id.to_numpy()), ("mixed_probability", p), ("baseline_fan", baseline), ("candidate_fan", candidate)]:
        immutable(directory / f"{name}.npy", value)
    immutable(directory / "metrics.json", report)
    print(json.dumps({"stage": stage, "fold": fold, "fan_delta": delta, "weighted_delta": .2 * delta}), flush=True)
    return report


def run(confirm=False):
    plan = read(OUT / "plan.json")
    control.verify(plan["source_sha256"])
    assert sha(Path(__file__)) == sha(OUT / "source.py")
    mapping = dict(plan["source_sha256"])
    stage, folds = "development", DEVELOPMENT
    if confirm:
        assert read(OUT / "development/selection.json")["passed"] is True, "Development rejected: confirmation forbidden"
        inventory = read(control.OUT / "completed_input_inventory.json")
        for name, value in inventory["files_sha256"].items():
            if name in mapping: assert mapping[name] == value
            mapping[name] = value
        paths = [OUT / "development/selection.json"] + [control.OUT / "confirmation" / f / name
            for f in CONFIRMATION for name in ["ids.npy", "combined_fan.npy", "metrics.json"]]
        mapping.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
        control.verify(mapping)
        immutable(OUT / "confirmation_input_inventory.json", {"plan_sha256": sha(OUT / "plan.json"), "files_sha256": mapping})
        stage, folds = "confirmation", CONFIRMATION
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    reports = {}
    for fold, month in folds.items():
        fit, valid = control.split(raw, fold, month)
        reports[fold] = evaluate(stage, fold, fit, valid)
    deltas = {f: r["fan_delta"] for f, r in reports.items()}
    gates = control.forward_gates(deltas) if confirm else development_gates(deltas)
    passed = all(gates.values())
    result = {"passed": passed, "gates": gates, "deltas": deltas,
        "mean_forward_weighted_delta" if confirm else "mean_development_weighted_delta":
            float(np.mean([deltas[f] for f in (control.FORWARD if confirm else DEVELOPMENT)])) * .2,
        "plan_sha256": sha(OUT / "plan.json"), "all_inputs_unchanged": True,
        "confirmation_scored": confirm, "candidate_count": 1,
        "next_action": ("Report accepted fixed probability-average contract; no CSV authorized" if confirm else "Freeze confirmation inputs and evaluate fixed five folds") if passed
            else "REJECT; do not change weight, run confirmation after development failure, fit models or write CSV"}
    control.verify(mapping)
    immutable(OUT / stage / "selection.json", result)
    print(json.dumps(result, indent=2), flush=True)


def selfcheck():
    op = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    cp = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    np.testing.assert_array_equal(average_probability(op, cp), np.array([[.5, .5, 0.], [0., .5, .5], [.5, 0., .5]]))
    assert all(development_gates(dict(april=-.005, september=-.005)).values())
    assert not all(development_gates(dict(april=.000001, september=-.1)).values())
    assert not all(development_gates(dict(april=-.00001, september=-.00001)).values())
    assert not all(development_gates(dict(april=0., september=0.)).values())
    print("PASS: exact 50/50 probabilities and declared development gates; no real scores or model calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    group.add_argument("--development", action="store_true")
    group.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.prepare: prepare()
    elif args.selfcheck: selfcheck()
    else: run(confirm=args.confirm)
