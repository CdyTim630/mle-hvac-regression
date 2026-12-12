"""Fixed four-state cooling distribution: atoms0/30/60 plus other positives.

The fixed28-epoch neural component is shared by old and new distributions.
Development decisions use final90%tree+10%NN predictions, never tree-only gains.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments.hurdle import load_features, mixture_median
from train_optimized import file_digest, finalize_prediction

OUT = ROOT / "experiments/results/optimization_v9/cooling_four_mass"
TARGET = "cooling_energy"
LEVELS = [.1, .3, .5, .7, .9]
COUNTS = {"classifier": 998, "0.1": 776, "0.3": 999, "0.5": 999, "0.7": 1200, "0.9": 1200}
FOLDS = {"april": ("2017-04-01", "2017-05-01"), "september": ("2017-09-01", "2017-10-01")}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def conditional_quantile(q, alpha):
    curve = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q, 0, 60), axis=1), np.full(len(q), 60.)])
    levels = np.array([0, *LEVELS, 1])
    alpha = np.clip(alpha, 0, 1)
    right = np.searchsorted(levels, alpha, side="right").clip(1, len(levels) - 1)
    left = right - 1
    fraction = (alpha - levels[left]) / (levels[right] - levels[left])
    rows = np.arange(len(q))
    return curve[rows, left] * (1 - fraction) + curve[rows, right] * fraction


def four_mass_median(p, q):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    assert p.shape == (len(q), 4) and q.shape[1] == 5
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-12)
    p0, p30, pmid, p60 = p.T
    before = conditional_quantile(q, (.5 - p0) / np.maximum(pmid, 1e-15))
    after = conditional_quantile(q, (.5 - p0 - p30) / np.maximum(pmid, 1e-15))
    result = np.where(before < 30, before, np.maximum(30, after))
    result = np.where(p60 >= .5, 60, result)
    result = np.where(p0 >= .5, 0, result)
    result = np.where(p30 >= .5, 30, result)
    return np.clip(result, 0, 60)


def classes(y):
    y = np.asarray(y)
    assert np.isfinite(y).all() and ((y >= 0) & (y <= 60)).all()
    return np.where(y == 0, 0, np.where(y == 30, 1, np.where(y == 60, 3, 2))).astype(np.int32)


def selfcheck():
    rng = np.random.default_rng(20261015)
    p = rng.dirichlet(np.ones(4), 2000)
    q = np.tile(np.array(LEVELS) * 60, (len(p), 1))
    value = four_mass_median(p, q)
    left = p[:, 0] * (value > 0) + p[:, 1] * (value > 30) + p[:, 2] * value / 60 + p[:, 3] * (value > 60)
    right = p[:, 0] * (value >= 0) + p[:, 1] * (value >= 30) + p[:, 2] * value / 60 + p[:, 3] * (value >= 60)
    assert (left <= .5 + 1e-12).all() and (right >= .5 - 1e-12).all()
    np.testing.assert_array_equal(value, four_mass_median(p, q[:, ::-1]))
    atom = np.eye(4)
    np.testing.assert_array_equal(four_mass_median(atom, np.tile(np.array(LEVELS) * 60, (4, 1))), [0, 30, 30, 60])
    np.testing.assert_array_equal(classes([0, .25, 30, 59.75, 60]), [0, 2, 1, 2, 3])
    return {"linear_cdf_median_inequalities": True, "pure_atom_and_class_order": True, "quantile_sorting": True}


def protected_sources():
    cache = ROOT / "experiments/cache"
    sources = [Path(__file__), ROOT / "train_optimized.py", ROOT / "experiments/hurdle.py",
               ROOT / "experiments/neural_frozen.py", ROOT / "experiments/neural_baseline.py",
               ROOT / "experiments/recipes/frozen_v4.json", cache / "frozen_runner_cache_manifest.json"]
    sources += [cache / s for s in ["train.pkl", "train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl"]]
    old = ROOT / "experiments/results/hurdle/thermal"
    sources += [old / s for s in ["configuration.json", "metrics.json", "september_id.npy",
        "september_cooling_energy_probability.npy", "september_cooling_energy_quantiles.npy"]]
    sources += [old / "models/september" / f"cooling_energy_{h}.txt" for h in ["classifier", "q0.1", "q0.3", "q0.5"]]
    return {str(p.relative_to(ROOT)): file_digest(p) for p in sources}


def prepare():
    recipe = json.loads((ROOT / "experiments/recipes/frozen_v4.json").read_text())
    spec = recipe["components"]["cooling_energy__hurdle_thermal"]
    assert spec["rounds"] == {h: COUNTS[h] for h in ["classifier", "0.1", "0.3", "0.5"]}
    assert len(spec["features"]) == 141 and recipe["neural"]["weights"][1] == .1
    assert recipe["targets"][TARGET] == {"members": [{"component": "cooling_energy__hurdle_thermal", "weight": 1.}],
        "local_weight": 0, "zero_threshold": 0, "cap": 60}
    assert recipe["energy_quantum"] == .25
    cache_signature = json.loads((ROOT / "experiments/cache/frozen_runner_cache_manifest.json").read_text())
    for name, expected in cache_signature.items():
        assert file_digest(ROOT / name) == expected, name
    plan = {"hypothesis": "Explicit cooling atoms at0,30,60 reduce interpolation error in a two-stage zero/positive distribution.",
        "candidate_count": 1, "class_order": ["zero", "thirty", "other_positive", "sixty"],
        "interior_labels": "0<Y<60 excluding30; no label-derived input features", "levels": LEVELS,
        "rounds": COUNTS, "features": spec["features"], "categorical_features": spec["categorical_features"],
        "parameters": dict(spec["parameters"], num_threads=3), "early_stopping": False,
        "baseline": "Full deployed v4 cooling recipe: fixed998/776/999/999 control, existing matchingSeptember and isolated matchedApril fit; fixed28epoch NN shared by both methods.",
        "neural_spec": recipe["neural"]["spec"], "neural_fitting": "IsolatedApril/September; exact frozen28epoch/LR recipe, no validation monitoring. Saved predictions shared by both methods.",
        "postprocess": "Clip each tree component0..60, blend0.9tree+0.1NN, clip0..60, nearest0.25; identical finalize_prediction implementation.",
        "development_gate": {"both_final_cooling_deltas_le": 0., "mean_equal_month_weighted_delta_le": -.001},
        "confirmation_policy": "Only if development passes: fixedMarch/May/July/August; >=3of4 improve, mean<0, eachdelta<=.01. Winterwarmingbackcast checked separately before production.",
        "failure_policy": "Reject fixed candidate; no atom/count/blend rescue.",
        "source_sha256": protected_sources(), "cache_signature": cache_signature, "selfcheck": selfcheck(),
        "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        save(path, plan)
    return plan, recipe, spec


def head(folder, name, xx, labels, xv, ids, params, count, cats, plan, predict_only):
    path = folder / f"{name}.txt"
    contract = {"plan_sha256": file_digest(OUT / "plan.json"), "fit_ids_sha256": digest(ids),
                "labels_sha256": digest(labels), "parameters": params, "rounds": count,
                "features": list(xx.columns), "fit_rows": len(xx), "weights": "uniform"}
    manifest_path = folder / f"{name}.json"
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == contract
    else:
        assert not predict_only
        save(manifest_path, contract)
    if path.exists():
        model = lgb.Booster(model_file=str(path))
    else:
        assert not predict_only
        ds = lgb.Dataset(xx, label=labels, categorical_feature=cats)
        model = lgb.train(params, ds, num_boost_round=count)
        model.save_model(str(path))
        del ds
    assert model.current_iteration() == count and model.feature_name() == list(xx.columns)
    assert model.num_trees() == count * (4 if params["objective"] == "multiclass" else 1)
    prediction = model.predict(xv, num_threads=3)
    del model
    gc.collect()
    return prediction


def summary(valid, pred, fit):
    y = valid[TARGET].to_numpy(float)
    o = np.isfinite(y)
    masks = {"overall": o, "hot_ge80": o & valid.Outdoor_Temperature.ge(80).to_numpy(),
             "cool_lt60": o & valid.Outdoor_Temperature.lt(60).to_numpy(),
             "new_households": o & ~valid.household_id.isin(fit.household_id).to_numpy(),
             "truth_zero": o & (y == 0), "truth_30": o & (y == 30), "truth_60": o & (y == 60),
             "truth_other_positive": o & (y > 0) & (y != 30) & (y != 60)}
    return {name: {"rows": int(m.sum()), "mae": float(np.abs(y[m] - pred[m]).mean()) if m.any() else None}
            for name, m in masks.items()}


def run(args):
    plan, recipe, spec = prepare()
    if args.plan_only:
        print("FROZEN", file_digest(OUT / "plan.json"), flush=True)
        return
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    x = load_features("train", "thermal")
    assert x.index.equals(raw.index) and list(x.columns) == spec["features"]
    for fold in args.folds:
        start, end = [pd.Timestamp(s, tz="UTC") for s in FOLDS[fold]]
        fm = raw.timestamp.lt(start)
        vm = raw.timestamp.ge(start) & raw.timestamp.lt(end)
        fit, valid = raw.loc[fm].reset_index(drop=True), raw.loc[vm].reset_index(drop=True)
        xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
        directory = OUT / fold
        directory.mkdir(parents=True, exist_ok=True)
        nn_path = directory / "neural_predictions.npy"
        if args.prepare_neural:
            from experiments.neural_frozen import fit_predict
            npred = fit_predict(fit, valid.drop(columns=recipe["neural"]["spec"]["targets"]), xx, xv,
                directory / "neural", recipe["neural"]["spec"], predict_only=args.predict_only,
                feature_signature=plan["cache_signature"])
            if args.predict_only:
                np.testing.assert_array_equal(np.load(nn_path), npred)
            else:
                np.save(nn_path, npred)
                np.save(directory / "ids.npy", valid.id.to_numpy())
                save(directory / "neural_prediction_identity.json", {"sha256": file_digest(nn_path),
                    "fit_ids_sha256": digest(fit.id), "evaluation_ids_sha256": digest(valid.id),
                    "manifest_sha256": file_digest(directory / "neural/manifest.json"),
                    "plan_sha256": file_digest(OUT / "plan.json")})
            print("NEURAL_READY", fold, flush=True)
            continue
        assert nn_path.exists(), "Prepare frozen neural predictions in an allocated MPS slot first"
        identity = json.loads((directory / "neural_prediction_identity.json").read_text())
        assert identity["sha256"] == file_digest(nn_path)
        assert identity["fit_ids_sha256"] == digest(fit.id) and identity["evaluation_ids_sha256"] == digest(valid.id)
        assert identity["manifest_sha256"] == file_digest(directory / "neural/manifest.json")
        assert identity["plan_sha256"] == file_digest(OUT / "plan.json")
        np.testing.assert_array_equal(np.load(directory / "ids.npy"), valid.id.to_numpy())
        npred = np.load(nn_path)
        observed = fit[TARGET].notna().to_numpy()
        positive = observed & fit[TARGET].gt(0).to_numpy()
        interior = positive & fit[TARGET].lt(60).to_numpy() & fit[TARGET].ne(30).to_numpy()
        folder = directory / "models"
        folder.mkdir(exist_ok=True)
        params = plan["parameters"]
        cats = spec["categorical_features"]
        print(f"START {fold} observed={observed.sum()} interior={interior.sum()}", flush=True)
        started = time.monotonic()
        if fold == "september":
            old = ROOT / "experiments/results/hurdle/thermal"
            np.testing.assert_array_equal(np.load(old / "september_id.npy"), valid.id.to_numpy())
            assert json.loads((old / "metrics.json").read_text())[fold]["rounds"][TARGET] == spec["rounds"]
            bp = np.load(old / "september_cooling_energy_probability.npy")
            bq = np.load(old / "september_cooling_energy_quantiles.npy")
            for h, n in spec["rounds"].items():
                suffix = "classifier" if h == "classifier" else f"q{h}"
                m = lgb.Booster(model_file=str(old / "models/september" / f"cooling_energy_{suffix}.txt"))
                assert m.num_trees() == n and m.feature_name() == spec["features"]
        else:
            bp = head(folder, "control_classifier", xx.loc[observed], fit.loc[observed, TARGET].gt(0).astype(int),
                xv, fit.loc[observed, "id"], dict(params, objective="binary"), COUNTS["classifier"], cats, plan, args.predict_only)
            bq = np.column_stack([head(folder, f"control_q{a}", xx.loc[positive], fit.loc[positive, TARGET], xv,
                fit.loc[positive, "id"], dict(params, objective="quantile", alpha=a), COUNTS[str(a)], cats, plan, args.predict_only)
                for a in [.1, .3, .5]])
        probability = head(folder, "four_state_classifier", xx.loc[observed], classes(fit.loc[observed, TARGET]),
            xv, fit.loc[observed, "id"], dict(params, objective="multiclass", num_class=4, metric="multi_logloss"),
            COUNTS["classifier"], cats, plan, args.predict_only)
        q = np.column_stack([head(folder, f"interior_q{a}", xx.loc[interior], fit.loc[interior, TARGET], xv,
            fit.loc[interior, "id"], dict(params, objective="quantile", alpha=a), COUNTS[str(a)], cats, plan, args.predict_only)
            for a in LEVELS])
        base_tree = np.clip(mixture_median(bp, bq, [.1, .3, .5]), 0, 60)
        new_tree = np.clip(four_mass_median(probability, q), 0, 60)
        matrix = np.zeros((len(valid), 4))
        matrix[:, 1] = base_tree
        base = finalize_prediction(matrix, recipe, npred)[:, 1]
        matrix[:, 1] = new_tree
        candidate = finalize_prediction(matrix, recipe, npred)[:, 1]
        arrays = {"baseline_probability": bp, "baseline_quantiles": bq, "candidate_probability": probability,
            "candidate_quantiles": q, "baseline_tree": base_tree, "candidate_tree": new_tree,
            "baseline_final": base, "candidate_final": candidate}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            if args.predict_only:
                np.testing.assert_array_equal(np.load(path), array)
            else:
                np.save(path, array)
        report = {"baseline": summary(valid, base, fit), "candidate": summary(valid, candidate, fit),
                  "baseline_tree": summary(valid, np.round(base_tree * 4) / 4, fit),
                  "candidate_tree": summary(valid, np.round(new_tree * 4) / 4, fit),
                  "nn_weight": .1, "same_neural_predictions_sha256": file_digest(nn_path)}
        report["delta_mae"] = report["candidate"]["overall"]["mae"] - report["baseline"]["overall"]["mae"]
        report["weighted_delta"] = .2 * report["delta_mae"]
        report["tree_only_delta_mae"] = report["candidate_tree"]["overall"]["mae"] - report["baseline_tree"]["overall"]["mae"]
        if args.predict_only:
            assert json.loads((directory / "metrics.json").read_text()) == report
        else:
            save(directory / "metrics.json", report)
            save(directory / "timing.json", {"seconds": time.monotonic() - started, "completed_utc": datetime.now(timezone.utc).isoformat()})
        print("DONE", fold, json.dumps({k: report[k] for k in ["delta_mae", "weighted_delta", "tree_only_delta_mae"]}), flush=True)
        del xx, xv, fit, valid
        gc.collect()
    if not args.prepare_neural and all((OUT / f / "metrics.json").exists() for f in FOLDS):
        deltas = {f: json.loads((OUT / f / "metrics.json").read_text())["delta_mae"] for f in FOLDS}
        mean = float(np.mean(list(deltas.values())) * .2)
        selection = {"plan_sha256": file_digest(OUT / "plan.json"), "final_cooling_deltas": deltas,
            "mean_weighted_delta": mean, "both_nonworse": all(d <= 0 for d in deltas.values()),
            "mean_weighted_gate": mean <= -.001, "accepted_development": all(d <= 0 for d in deltas.values()) and mean <= -.001}
        if args.predict_only:
            assert json.loads((OUT / "selection.json").read_text()) == selection
        else:
            save(OUT / "selection.json", selection)
        print(json.dumps(selection), flush=True)
    if args.predict_only:
        save(OUT / ("neural_replay_audit.json" if args.prepare_neural else "tree_replay_audit.json"),
             {"passed": True, "folds": args.folds, "lgb_training_calls": 0, "neural_training": False,
              "plan_sha256": file_digest(OUT / "plan.json"), "all_checked_arrays_and_metrics_exact": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--prepare-neural", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.predict_only:
        def forbidden_training(*args, **kwargs):
            raise RuntimeError("LightGBM training forbidden in replay")
        lgb.train = forbidden_training
    run(args)
