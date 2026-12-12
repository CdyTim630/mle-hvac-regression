"""One fixed tree-budget-matched joint fan-state/HVAC-activity hypothesis.

Training HVAC labels supervise only the eight-class target. Prediction uses the
unchanged 141 exogenous features and marginalizes activity. Development only;
no validation HVAC targets, parameter search, later folds, test data or CSVs.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v7_fan_four_mass as four
import lightgbm as lgb
import numpy as np
import pandas as pd

OUT = ROOT / "experiments/results/optimization_v8/joint_fan_activity"
FOLDS = {"april": 4, "september": 9}
ROUNDS = {"april": 98, "september": 216}
CLASS_ORDER = ["off_zero", "off_five", "off_other", "off_thirty",
               "active_zero", "active_five", "active_other", "active_thirty"]


def read(path): return four.read(path)


def joint_labels(fit):
    """Only fitting rows enter here; missing HVAC is never interpreted as off."""
    fan = fit.fan_energy.to_numpy()
    observed = np.isfinite(fan)
    assert np.array_equal(observed, fit.fan_energy.notna().to_numpy())
    cool = fit.cooling_energy.to_numpy()
    heat = fit.heating_energy.to_numpy()
    finite_hvac = np.isfinite(cool) & np.isfinite(heat)
    assert not (observed & ~finite_hvac).any(), "Fan-observed row lacks HVAC labels; cohort change forbidden"
    assert (cool[observed] >= 0).all() and (heat[observed] >= 0).all()
    activity = ((cool[observed] > 0) | (heat[observed] > 0)).astype(np.int32)
    labels = 4 * activity + four.classes(fan[observed])
    return observed, labels.astype(np.int32)


def marginalize(p):
    p = np.asarray(p, dtype=float)
    assert p.ndim == 2 and p.shape[1] == 8
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    result = p[:, :4] + p[:, 4:]
    np.testing.assert_allclose(result.sum(axis=1), 1, rtol=0, atol=1e-12)
    return result


def selfcheck():
    fit = pd.DataFrame({"fan_energy": [0., 5., 1., 30., 0., 5., 1., 30., np.nan],
        "cooling_energy": [0., 0., 0., 0., 1., 0., 1., 1., np.nan],
        "heating_energy": [0., 0., 0., 0., 0., 1., 1., 0., np.nan]})
    mask, labels = joint_labels(fit)
    np.testing.assert_array_equal(labels, np.arange(8, dtype=np.int32))
    assert mask.sum() == 8
    bad = fit.copy(); bad.loc[0, "cooling_energy"] = np.nan
    try: joint_labels(bad)
    except AssertionError: pass
    else: raise AssertionError("Missing HVAC was silently filled/dropped")
    p = np.eye(8)
    np.testing.assert_array_equal(marginalize(p), np.tile(np.eye(4), (2, 1)))
    rng = np.random.default_rng(20261011)
    q = rng.dirichlet(np.ones(8), 20)
    a = marginalize(q)
    np.testing.assert_allclose(a, q.reshape(20, 2, 4).sum(axis=1), rtol=0, atol=0)
    assert all(8 * ROUNDS[f] == 4 * four.COUNTS[f]["classifier"] for f in FOLDS)
    assert not all(four.development_gates({"april": 1e-8, "september": -.1}).values())
    return {"eight_labels_and_missing_fan": True, "missing_HVAC_rejected": True,
        "activity_uncertainty_summed_not_argmax": True, "total_tree_counts_match": True,
        "development_gate_boundary": True, "no_real_model_or_score": True}


def prepare():
    dev = read(four.OUT / "plan.json")
    assert read(four.OUT / "development/selection.json")["passed"]
    replay = read(four.OUT / "development_replay_feature_search_audit.json")
    assert replay["passed"] and replay["training_calls"] == 0
    assert replay["all_model_and_prediction_metrics_bytes_unchanged"]
    four.verify(dev["source_sha256"]); four.verify(replay["files_sha256"])
    preflight = read(OUT / "cohort_preflight.json")
    assert preflight["train_pickle_sha256"] == four.sha(ROOT / "experiments/cache/train.pkl")
    assert all(r["fan_observed_missing_HVAC_rows"] == 0 for r in preflight["folds"].values())
    assert preflight["class_order"] == CLASS_ORDER
    parameters = dict(dev["parameters"], objective="multiclass", metric="multi_logloss", num_class=8)
    assert parameters["num_threads"] == 3 and parameters["num_leaves"] == 63 and parameters["max_bin"] == 127
    paths = [Path(__file__), ROOT / "experiments/v7_fan_four_mass.py", four.OUT / "source.py",
        four.OUT / "plan.json", four.OUT / "development/selection.json",
        four.OUT / "development_replay_feature_search_audit.json", OUT / "cohort_preflight.json"]
    paths += [p for p in (four.OUT / "development").rglob("*") if p.is_file()]
    inventory = dict(dev["source_sha256"])
    for p in paths:
        name = str(p.relative_to(ROOT)); digest = four.sha(p)
        if name in inventory: assert inventory[name] == digest
        inventory[name] = digest
    plan = {"hypothesis": "Train-only HVAC activity supervision may improve marginal fan-state probability under a fixed total-tree budget.",
        "candidate_count": 1, "baseline": "Same-fold accepted v7 four-state development predictions; not pre-v7 q5/fan75",
        "class_order": CLASS_ORDER, "label": "4*((cooling_energy>0)|(heating_energy>0))+fan_state; all labels only inside fit mask",
        "fan_state_order": ["zero", "five", "other_interior", "thirty"],
        "training_cohort": "Exactly v7 finite-fan fit IDs; assert every such row has finite cooling and heating, else stop without fit",
        "prediction": "P(fan_state)=P(off,fan_state)+P(active,fan_state); no observed or predicted HVAC target inputs",
        "features": dev["features"], "categorical_features": dev["categorical_features"],
        "parameters": parameters, "rounds": ROUNDS, "total_trees": {f: 8*r for f,r in ROUNDS.items()},
        "capacity_limit": "Matches old four-class total trees, not its loss or optimization path. Halved per-class steps can underfit; no post-score extension or causal attribution.",
        "unchanged": "Same v7 interior quantiles excluding5, original base, .25/.75 weights, cap30 and quarter rounding; other three targets untouched",
        "weights": {"base": .25, "four_mass": .75}, "early_stopping": False,
        "sample_weights": None, "resampling": False, "class_weights": None,
        "development": FOLDS, "development_gate": {"both_fan_deltas_le": 0, "mean_equal_month_weighted_delta_le": -.001},
        "failure_policy": "Complete both declared development folds then reject if either gate fails; no extensions, other labels, weights, folds or CSV to rescue",
        "future_scope": "No confirmations/full-data/test in this runner. If development passes, root reviews a separately frozen fixed216 confirmation/Q1 plan.",
        "no_validation_HVAC_labels": True, "no_test_data_or_submission": True, "threads": 3, "maximum_own_heavy_processes": 1,
        "fit_class_counts_from_preflight": preflight["folds"], "selfcheck": selfcheck(),
        "source_sha256": inventory, "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    file = OUT / "plan.json"
    if file.exists():
        plan["declared_utc"] = read(file)["declared_utc"]; assert read(file) == plan
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        four.immutable(file, plan); shutil.copy2(Path(__file__), OUT / "source.py")
    print(json.dumps({"plan_sha256": four.sha(file), "source_sha256": four.sha(Path(__file__)), "no_new_scores_or_fit": True}), flush=True)


def control(fold, fit, valid, plan):
    folder = four.OUT / "development" / fold
    meta = read(folder / "metrics.json")
    assert meta["fit_ids_sha256"] == four.array_sha(fit.id.to_numpy())
    assert meta["fit_labels_sha256"] == four.array_sha(fit.fan_energy.to_numpy())
    assert meta["evaluation_ids_sha256"] == four.array_sha(valid.id.to_numpy())
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    p, q, base = [np.load(folder / (name + ".npy")) for name in ["probability", "quantiles", "base"]]
    observed, _ = joint_labels(fit)
    for j, head in enumerate(["classifier", *map(str, four.LEVELS)]):
        name = "classifier" if head == "classifier" else f"q{head}"
        m = read(folder / "models" / f"{name}.json"); c = m["contract"]
        assert c["fit_ids_sha256"] == meta["fit_ids_sha256"] and c["fit_labels_sha256"] == meta["fit_labels_sha256"]
        assert c["evaluation_ids_sha256"] == meta["evaluation_ids_sha256"] and c["features"] == plan["features"]
        assert c["rounds"] == four.COUNTS[fold][head]
        assert m["model_sha256"] == four.sha(folder / "models" / f"{name}.txt")
        assert m["prediction_sha256"] == four.sha(folder / "models" / f"{name}_first_prediction.npy")
        np.testing.assert_array_equal(p if head == "classifier" else q[:,j-1], np.load(folder / "models" / f"{name}_first_prediction.npy"))
        if head == "classifier": assert c["head_fit_ids_sha256"] == four.array_sha(fit.loc[observed,"id"].to_numpy())
    baseline = four.processed(.25 * base + .75 * four.four_mass_median(p, q))
    np.testing.assert_array_equal(baseline, np.load(folder / "candidate_fan.npy"))
    return base, q, baseline


def predict_head(fold, fit, valid_ids, X, XV, plan, folder, predict_only=False):
    assert list(X.columns) == list(XV.columns) == plan["features"]
    mask, labels = joint_labels(fit)
    contract = {"plan_sha256": four.sha(OUT / "plan.json"), "parameters": plan["parameters"], "rounds": ROUNDS[fold],
        "features": plan["features"], "categorical_features": plan["categorical_features"],
        "fit_ids_sha256": four.array_sha(fit.id.to_numpy()), "fit_fan_labels_sha256": four.array_sha(fit.fan_energy.to_numpy()),
        "fit_cooling_labels_sha256": four.array_sha(fit.cooling_energy.to_numpy()), "fit_heating_labels_sha256": four.array_sha(fit.heating_energy.to_numpy()),
        "observed_fit_ids_sha256": four.array_sha(fit.loc[mask,"id"].to_numpy()), "joint_labels_sha256": four.array_sha(labels),
        "evaluation_ids_sha256": four.array_sha(valid_ids), "class_counts": np.bincount(labels, minlength=8).tolist(),
        "training_rows": int(mask.sum()), "no_validation_dataset": True, "lightgbm": lgb.__version__}
    assert contract["class_counts"] == plan["fit_class_counts_from_preflight"][fold]["joint_counts"]
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "joint_classifier.txt"; meta_path = folder / "joint_classifier.json"; pred_path = folder / "first_probability.npy"
    if meta_path.exists():
        metadata = read(meta_path); assert metadata["contract"] == contract
        assert four.sha(model_path) == metadata["model_sha256"] and four.sha(pred_path) == metadata["prediction_sha256"]
        model = lgb.Booster(model_file=str(model_path))
    else:
        assert not predict_only, "Predict-only missing classifier"
        assert not model_path.exists() and not pred_path.exists(), "Preserve incomplete head, no silent overwrite"
        print(f"Fit joint8/{fold}: {int(mask.sum()):,} rows fixed {ROUNDS[fold]} rounds/{8*ROUNDS[fold]} trees", flush=True)
        start = time.monotonic()
        ds = lgb.Dataset(X.loc[mask], label=labels, categorical_feature=plan["categorical_features"])
        model = lgb.train(plan["parameters"], ds, num_boost_round=ROUNDS[fold])
        first = model.predict(XV, num_threads=3)
        model.save_model(str(model_path), num_iteration=ROUNDS[fold])
        model = lgb.Booster(model_file=str(model_path))
        np.testing.assert_array_equal(first, model.predict(XV, num_threads=3))
        four.immutable(pred_path, first)
        metadata = {"contract": contract, "model_sha256": four.sha(model_path), "prediction_sha256": four.sha(pred_path),
            "save_reload_max_absolute_difference": 0., "seconds": time.monotonic()-start}
        four.immutable(meta_path, metadata); del ds
    assert model.feature_name() == plan["features"] and model.current_iteration() == ROUNDS[fold]
    assert model.num_trees() == 8*ROUNDS[fold] and int(model.params["num_class"]) == 8 and model.params["objective"] == "multiclass"
    p = model.predict(XV, num_threads=3); np.testing.assert_array_equal(p, np.load(pred_path)); marginalize(p)
    del model; gc.collect()
    return p, metadata


def run(predict_only=False):
    plan = read(OUT / "plan.json"); four.verify(plan["source_sha256"])
    assert four.sha(Path(__file__)) == four.sha(OUT / "source.py")
    assert plan["versions"] == {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    if predict_only:
        def forbidden(*args, **kwargs): raise RuntimeError("Predict-only forbids every training call")
        lgb.train = forbidden
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl"); features = four.load_features("train", "thermal")
    assert raw.index.equals(features.index) and list(features.columns) == plan["features"]
    reports = {}
    for fold, month in FOLDS.items():
        directory = OUT / "development" / fold
        if predict_only: four.verify(read(directory / "integrity.json")["files_sha256"])
        fm = raw.timestamp.dt.month.lt(month); vm = raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm].reset_index(drop=True)
        # Validation HVAC labels never reach control, prediction, or scoring.
        valid = raw.loc[vm].drop(columns=["cooling_energy", "heating_energy"]).reset_index(drop=True)
        X = features.loc[fm].reset_index(drop=True); XV = features.loc[vm].reset_index(drop=True)
        base, q, baseline = control(fold, fit, valid, plan)
        joint, meta = predict_head(fold, fit, valid.id.to_numpy(), X, XV, plan, directory / "models", predict_only)
        p = marginalize(joint); component = four.four_mass_median(p, q); candidate = four.processed(.25*base+.75*component)
        masks = four.original.slices(fit, valid)
        masks.update(truth_five=valid.fan_energy.eq(5).to_numpy(), outdoor_le30=valid.Outdoor_Temperature.le(30).to_numpy())
        y = valid.fan_energy.to_numpy(dtype=float)
        before, after = [four.score_slices(y, value, masks) for value in [baseline, candidate]]
        delta = after["overall"]["mae"]-before["overall"]["mae"]
        report = {"fold": fold, "plan_sha256": four.sha(OUT / "plan.json"), "head": meta,
            "fit_ids_sha256": four.array_sha(fit.id.to_numpy()), "evaluation_ids_sha256": four.array_sha(valid.id.to_numpy()),
            "baseline": before, "candidate": after, "fan_delta": delta, "weighted_delta": .2*delta,
            "bootstrap": four.bootstrap(valid, baseline, candidate, seed=20261011, repetitions=2000),
            "validation_HVAC_columns_removed": True, "original_q_base_unchanged": True,
            "classifier_total_trees_matched": True, "causal_attribution_claimed": False}
        for name, value in [("ids", valid.id.to_numpy()), ("joint_probability", joint), ("probability", p),
                            ("component", component), ("baseline_fan", baseline), ("candidate_fan", candidate)]:
            four.immutable(directory / f"{name}.npy", value)
        four.immutable(directory / "metrics.json", report)
        files = [p for p in directory.rglob("*") if p.is_file() and p.name != "integrity.json"]
        four.immutable(directory / "integrity.json", {"files_sha256": {str(p.relative_to(ROOT)): four.sha(p) for p in sorted(files)}})
        reports[fold] = report
        print(json.dumps({"fold": fold, "fan_delta": delta, "baseline": before["overall"], "candidate": after["overall"]}), flush=True)
        del fit, valid, X, XV; gc.collect()
    deltas = {f:r["fan_delta"] for f,r in reports.items()}; gates = four.development_gates(deltas)
    result = {"passed": all(gates.values()), "gates": gates, "deltas": deltas,
        "mean_weighted_delta": float(np.mean(list(deltas.values())))*.2, "plan_sha256": four.sha(OUT / "plan.json"),
        "baseline": "v7 four-state", "later_folds_scored": False, "no_test_or_CSV": True,
        "next_action": "Root review before separately frozen confirmation; fixed216 rounds only" if all(gates.values()) else "REJECT; no extra rounds, alternative mode labels, confirmation or CSV"}
    four.verify(plan["source_sha256"]); four.immutable(OUT / "development/selection.json", result)
    if predict_only: four.immutable(OUT / "development/replay_audit.json", {"passed": True, "training_calls": 0,
        "models_arrays_metrics_selection_exact": True, "selection_sha256": four.sha(OUT / "development/selection.json")})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selfcheck", action="store_true"); group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--development", action="store_true"); group.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.selfcheck: print(json.dumps(selfcheck(), indent=2))
    elif args.prepare_only: prepare()
    else: run(predict_only=args.predict_only)
