"""One declared nine-quantile interior CDF candidate; development only.

Keep the accepted capacity241+q5_4140 development classifier/old five
quantiles and base arrays fixed. Fit only .2/.4/.6/.8, then compare the single
complete nine-quantile candidate. Never select individual added heads.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import v6_capacity_q5_combination as control
from experiments import v6_fan75_q5_combo as q5source
from experiments.fan_three_mass import three_mass_median
from experiments.hurdle import load_features, params
from experiments.v6_distribution_blend import sha, array_sha, processed, score_slices, bootstrap, write_json

OUT = ROOT / "experiments/results/optimization_v6/dense_three_mass_quantiles"
OLD = [.1, .3, .5, .7, .9]
ADDED = [.2, .4, .6, .8]
LEVELS = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
FOLDS = {"april": 4, "september": 9}
NEW_KEY = "fan_energy__capacity241_q5_4140_dense_interior"


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if path.exists():
        if path.suffix == ".npy": np.testing.assert_array_equal(np.load(path), value)
        else: assert read(path) == value, f"Existing output differs: {path}"
    elif path.suffix == ".npy":
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value)
    else:
        write_json(path, value)


def median(probability, quantiles, levels):
    """Identical bounded monotone interpolation, with explicit quantile grid."""
    p, q = np.asarray(probability, dtype=float), np.asarray(quantiles, dtype=float)
    levels = np.asarray(levels, dtype=float)
    assert p.ndim == 2 and p.shape[1] == 3 and q.shape == (len(p), len(levels))
    assert np.all(np.diff(levels) > 0) and levels[0] > 0 and levels[-1] < 1
    assert np.isfinite(p).all() and np.isfinite(q).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-8)
    p0, pmid, p30 = p.T
    alpha = np.clip((.5-p0)/np.maximum(pmid, 1e-15), 0, 1)
    curve = np.column_stack([np.zeros(len(q)), np.sort(np.clip(q, 0, 30), axis=1), np.full(len(q), 30)])
    axis = np.array([0, *levels, 1])
    right = np.searchsorted(axis, alpha, side="right").clip(1, len(axis)-1)
    left = right-1
    fraction = (alpha-axis[left])/(axis[right]-axis[left])
    row = np.arange(len(q))
    value = curve[row, left]*(1-fraction)+curve[row, right]*fraction
    value = np.where(p30 >= .5, 30, value)
    return np.where(p0 >= .5, 0, value)


def gates(deltas):
    values = np.array([deltas[f] for f in FOLDS], dtype=float)
    assert np.isfinite(values).all()
    return {"both_development_months_nonworse": bool((values <= 0).all()),
            "mean_weighted_delta_le_minus0.001": bool((.2*values).mean() <= -.001)}


def prepare():
    acceptance = read(control.OUT / "acceptance.json")
    assert acceptance["accepted"] is True
    assert all(all(v[phase].values()) for v in acceptance["gates"].values()
               for phase in ["development", "confirmation"])
    recipe_path = control.OUT / "candidate_recipe.json"
    assert sha(recipe_path) == acceptance["candidate_recipe_sha256"]
    recipe = read(recipe_path)
    member = next(m for m in recipe["targets"]["fan_energy"]["members"] if m["weight"] == .75)
    spec = recipe["components"][member["component"]]
    assert spec["levels"] == OLD and spec["rounds"]["classifier"] == 241 and spec["rounds"]["0.5"] == 4140
    inventory_path = control.OUT / "completed_input_inventory.json"
    assert sha(inventory_path) == acceptance["completed_input_inventory_sha256"]
    mapping = dict(read(inventory_path)["files_sha256"])
    files = [Path(__file__), ROOT / "experiments/v6_capacity_q5_combination.py",
             ROOT / "experiments/v6_fan75_q5_combo.py", ROOT / "experiments/v6_distribution_blend.py",
             ROOT / "experiments/fan_three_mass.py", ROOT / "experiments/hurdle.py",
             ROOT / "train_hvac.py", ROOT / "experiments/feature_search.py",
             control.OUT / "acceptance.json", recipe_path, inventory_path]
    files += [ROOT / "experiments/cache" / name for name in
              ["train.pkl", "train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl",
               "frozen_runner_cache_manifest.json"]]
    files += [control.OUT / "development" / fold / name for fold in FOLDS
              for name in ["ids.npy", "combined_fan.npy", "metrics.json"]]
    for path in files:
        key, value = str(path.relative_to(ROOT)), sha(path)
        if key in mapping: assert mapping[key] == value
        mapping[key] = value
    control.verify(mapping)
    neutral = params(SimpleNamespace(threads=3), "quantile")
    neutral.pop("objective")
    assert neutral == spec["parameters"]
    plan = {"hypothesis": "A finer interior inverse-CDF grid may reduce interpolation error, retaining explicit 0/30 masses.",
        "candidate_count": 1, "old_levels": OLD, "added_levels": ADDED, "candidate_levels": LEVELS,
        "fixed_control_recipe_sha256": sha(recipe_path), "fixed_control_spec": spec,
        "control": "Accepted capacity+q5 combination; April uses its own selected development heads, September the production-count analogue.",
        "weights": {"base": .25, "three_mass": .75}, "parameters": neutral,
        "features": spec["features"], "categorical_features": spec["categorical_features"],
        "development_folds": FOLDS, "maximum_rounds": 4000, "early_stopping_patience": 150,
        "head_selection": "Each new head uses development interior-only matching-alpha pinball early stopping; no final-MAE head selection.",
        "interior_labels": "Only finite observed labels 0<fan_energy<30; no target features or teacher forcing.",
        "unchanged": "Reuse classifier p, five old q columns, original base median, all other target predictions exactly; no old-head inference or fitting.",
        "postprocessing": "Sort clipped nine interior values by row; same bounded q0=0/q1=30 interpolation and point-mass median. Blend .25/.75, clip0..30, nearest.25.",
        "crossing_note": "Sorting all nine heads may reorder old quantile values; the five original input columns themselves must remain bitwise unchanged. This is part of the single predeclared candidate.",
        "development_gate": {"each_fan_delta_le": 0., "mean_weighted_delta_le": -.001},
        "continuation": "Always evaluate both development months. If gate fails, stop without additional folds/full fit or per-head ablations. No cap extension.",
        "if_development_passes": "Freeze all four September-selected counts together, then fixed same-five-fold confirmation; no head picking or weight changes.",
        "confirmation_gate": {"forward_folds": ["march", "may", "july", "august"], "mean_forward_fan_delta_lt": 0.,
            "minimum_improving_forward_folds": 3, "each_forward_fan_delta_le": .01, "winter_fan_delta_le": .01},
        "june_excluded": True, "confirmation_scope": "Reused robustness folds, not untouched holdouts; winter Apr-Sep to February retrospective.",
        "no_public_selection": True, "threads": 3, "training_processes": 1,
        "numpy": np.__version__, "pandas": pd.__version__, "lightgbm": lgb.__version__,
        "source_sha256": mapping}
    path = OUT / "plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert read(path) == plan
        assert sha(OUT / "source.py") == sha(Path(__file__))
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(path, plan)
        shutil.copy2(Path(__file__), OUT / "source.py")
    print(json.dumps({"plan_sha256": sha(path), "source_sha256": sha(Path(__file__)), "scores_computed": False}), flush=True)


def inputs(fold, fit, valid):
    reference, _ = control.inputs("development", fold, fit, valid)
    folder = control.OUT / "development" / fold
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    np.testing.assert_array_equal(reference, np.load(folder / "combined_fan.npy"))
    p = np.load(control.CAP / fold / "probability.npy")
    q = np.load(control.EXT / "serialized_prefix_v2" / fold / "q5_only_quantiles.npy")
    base = np.load(ROOT / "experiments/results/hurdle/base" / f"{fold}_prediction.npy")[:, 3]
    np.testing.assert_array_equal(median(p, q, OLD), three_mass_median(p, q))
    np.testing.assert_array_equal(processed(.25*base+.75*median(p, q, OLD)), reference)
    return p, q, base, reference


def fit_head(alpha, xx, yy, xv, yv, all_valid_x, fit, valid, mask, vm, folder, plan, predict_only):
    directory = folder / "models"
    directory.mkdir(parents=True, exist_ok=True)
    name = f"q{alpha}"
    model_path, info_path, pred_path = [directory / f"{name}{suffix}" for suffix in [".txt", ".json", "_prediction.npy"]]
    par = dict(plan["parameters"], objective="quantile", metric="quantile", alpha=alpha)
    contract = {"parameters": par, "maximum_rounds": 4000, "patience": 150,
        "plan_sha256": sha(OUT / "plan.json"), "fit_ids_sha256": array_sha(fit.id.to_numpy()),
        "interior_fit_ids_sha256": array_sha(fit.loc[mask, "id"].to_numpy()), "fit_labels_sha256": array_sha(yy),
        "evaluation_ids_sha256": array_sha(valid.id.to_numpy()),
        "interior_evaluation_ids_sha256": array_sha(valid.loc[vm, "id"].to_numpy()), "early_stopping_labels_sha256": array_sha(yv),
        "features": plan["features"], "categorical_features": plan["categorical_features"], "lightgbm": lgb.__version__}
    if info_path.exists():
        info = read(info_path)
        assert info["contract"] == contract
        assert sha(model_path) == info["model_sha256"] and sha(pred_path) == info["prediction_sha256"]
        assert sha(directory / f"{name}_history.json") == info["history_sha256"]
        model = lgb.Booster(model_file=str(model_path))
        prediction = np.load(pred_path)
        if predict_only:
            np.testing.assert_array_equal(model.predict(all_valid_x, num_threads=3), prediction)
    else:
        if predict_only: raise FileNotFoundError(f"Predict-only cannot fit missing head: {info_path}")
        assert not model_path.exists() and not pred_path.exists(), f"Incomplete head needs explicit inspection: {name}"
        print(f"Fit {folder.name} {name}: {len(yy):,} interior labels, max4000/patience150/threads3", flush=True)
        begin = time.monotonic()
        train = lgb.Dataset(xx, label=yy, categorical_feature=plan["categorical_features"])
        validation = lgb.Dataset(xv, label=yv, reference=train)
        history = {}
        model = lgb.train(par, train, num_boost_round=4000, valid_sets=[validation], valid_names=["development_interior"],
            callbacks=[lgb.early_stopping(150, verbose=False), lgb.record_evaluation(history)])
        selected = model.best_iteration
        first = model.predict(all_valid_x, num_iteration=selected, num_threads=3)
        model.save_model(str(model_path), num_iteration=selected)
        loaded = lgb.Booster(model_file=str(model_path))
        prediction = loaded.predict(all_valid_x, num_threads=3)
        np.testing.assert_array_equal(first, prediction)
        immutable(pred_path, prediction)
        immutable(directory / f"{name}_history.json", history)
        info = {"contract": contract, "selected_rounds": selected, "num_trees": loaded.num_trees(),
            "evaluated_rounds": len(history["development_interior"]["quantile"]),
            "reached_cap": len(history["development_interior"]["quantile"]) == 4000,
            "best_pinball": model.best_score["development_interior"]["quantile"], "seconds": time.monotonic()-begin,
            "save_load_prediction_exact": True, "model_sha256": sha(model_path), "prediction_sha256": sha(pred_path),
            "history_sha256": sha(directory / f"{name}_history.json")}
        immutable(info_path, info)
        model = loaded
        del train, validation, loaded, first
        print(json.dumps({"fold": folder.name, "alpha": alpha, "rounds": selected, "cap": info["reached_cap"],
                          "pinball": info["best_pinball"], "seconds": info["seconds"]}), flush=True)
    assert model.feature_name() == plan["features"] and model.num_trees() == info["selected_rounds"]
    assert model.params["objective"] == "quantile" and float(model.params["alpha"]) == alpha
    assert prediction.shape == (len(valid),) and np.isfinite(prediction).all()
    del model
    gc.collect()
    return prediction, info


def run_fold(fold, month, raw, x, plan, predict_only):
    fit, valid = control.split(raw, fold, month)
    xx = x.loc[raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
    xv = x.loc[raw.timestamp.dt.month.eq(month)].reset_index(drop=True)
    p, oldq, base, reference = inputs(fold, fit, valid)
    fm = fit.fan_energy.gt(0).to_numpy() & fit.fan_energy.lt(30).to_numpy()
    vm = valid.fan_energy.gt(0).to_numpy() & valid.fan_energy.lt(30).to_numpy()
    yy, yv = fit.loc[fm, "fan_energy"].to_numpy(), valid.loc[vm, "fan_energy"].to_numpy()
    assert len(yy) and len(yv) and np.isfinite(yy).all() and np.isfinite(yv).all()
    interior_x, interior_v = xx.loc[fm], xv.loc[vm]
    folder = OUT / fold
    heads, extra = {}, {}
    for alpha in ADDED:
        extra[alpha], heads[str(alpha)] = fit_head(alpha, interior_x, yy, interior_v, yv, xv, fit, valid, fm, vm,
                                                  folder, plan, predict_only)
    q = np.column_stack([oldq[:, OLD.index(alpha)] if alpha in OLD else extra[alpha] for alpha in LEVELS])
    np.testing.assert_array_equal(q[:, [LEVELS.index(a) for a in OLD]], oldq)
    component = median(p, q, LEVELS)
    candidate = processed(.25*base+.75*component)
    masks = q5source.slices(fit, valid)
    truth = valid.fan_energy.to_numpy(dtype=float)
    before, after = score_slices(truth, reference, masks), score_slices(truth, candidate, masks)
    delta = after["overall"]["mae"]-before["overall"]["mae"]
    report = {"fold": fold, "baseline": before, "candidate": after, "fan_delta": delta, "weighted_delta": .2*delta,
        "bootstrap": bootstrap(valid, reference, candidate, seed=20261011, repetitions=2000),
        "head_rounds": {a: h["selected_rounds"] for a,h in heads.items()},
        "head_cap_flags": {a: h["reached_cap"] for a,h in heads.items()},
        "ids_sha256": array_sha(valid.id.to_numpy()), "fixed_probability_sha256": array_sha(p),
        "fixed_old_quantiles_sha256": array_sha(oldq), "fixed_base_sha256": array_sha(base),
        "old_control_reconstructed_exact": True, "all_old_quantile_input_columns_exact": True,
        "all_other_targets_unchanged": "No other target output is generated or modified; score difference is 0.2*fan MAE difference.",
        "new_training_heads_only": ADDED, "plan_sha256": sha(OUT / "plan.json")}
    for name,value in {"ids":valid.id.to_numpy(), "probability":p, "quantiles":q, "base":base,
                       "component":component, "baseline_fan":reference, "candidate_fan":candidate}.items():
        immutable(folder / f"{name}.npy", value)
    immutable(folder / "metrics.json", report)
    print(json.dumps({"fold":fold, "fan_delta":delta, "weighted_delta":.2*delta, "rounds":report["head_rounds"]}), flush=True)
    del xx,xv,interior_x,interior_v
    gc.collect()
    return report


def run(predict_only=False):
    plan = read(OUT / "plan.json")
    control.verify(plan["source_sha256"])
    assert sha(OUT / "source.py") == sha(Path(__file__))
    assert plan["numpy"] == np.__version__ and plan["pandas"] == pd.__version__ and plan["lightgbm"] == lgb.__version__
    if predict_only:
        assert (OUT / "selection.json").is_file(), "Predict-only requires completed development."
        for fold in FOLDS:
            for alpha in ADDED:
                assert (OUT / fold / "models" / f"q{alpha}.json").is_file(), "Predict-only refuses missing head."
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    x = load_features("train", "thermal")
    assert list(x.columns) == plan["features"] and len(x) == len(raw) and x.index.equals(raw.index)
    reports = {fold:run_fold(fold, month, raw, x, plan, predict_only) for fold,month in FOLDS.items()}
    deltas = {f:r["fan_delta"] for f,r in reports.items()}
    gate = gates(deltas)
    passed = all(gate.values())
    result = {"passed":passed, "gates":gate, "deltas":deltas,
        "mean_weighted_delta":float(np.mean([.2*d for d in deltas.values()])),
        "plan_sha256":sha(OUT / "plan.json"), "source_inputs_unchanged":True,
        "metric_sha256":{f:sha(OUT / f / "metrics.json") for f in FOLDS},
        "no_per_head_ablation_or_weight_selection":True,
        "next_action":"Fixed September-count same-five-fold confirmation; requires separate runner." if passed else "STOP: reject the complete nine-quantile candidate."}
    if passed:
        recipe = copy.deepcopy(read(control.OUT / "candidate_recipe.json"))
        key = next(m["component"] for m in recipe["targets"]["fan_energy"]["members"] if m["weight"] == .75)
        spec = recipe["components"].pop(key)
        spec.update(kind="fan_three_mass_dense_head_specific", source="optimization_v6/dense_three_mass_quantiles", levels=LEVELS)
        spec["rounds"].update(reports["september"]["head_rounds"])
        recipe["components"][NEW_KEY] = spec
        for member in recipe["targets"]["fan_energy"]["members"]:
            if member["component"] == key: member["component"] = NEW_KEY
        recipe["description"] = "Development-passed nine-interior-quantile candidate. Requires fixed confirmation and a dedicated dense-head runner before production."
        immutable(OUT / "candidate_recipe.json", recipe)
        result["candidate_recipe_sha256"] = sha(OUT / "candidate_recipe.json")
    else: assert not (OUT / "candidate_recipe.json").exists()
    control.verify(plan["source_sha256"])
    immutable(OUT / "selection.json", result)
    if predict_only:
        write_json(OUT / "replay_audit.json", {"new_heads_save_load_predictions_exact":True,
            "all_arrays_and_metrics_exact":True, "selection_sha256":sha(OUT / "selection.json"), "training_calls":0})
    print(json.dumps(result, indent=2), flush=True)


def selfcheck():
    rng = np.random.default_rng(19)
    p = rng.dirichlet(np.ones(3), size=400)
    q = rng.normal(15, 15, size=(400, 5))
    np.testing.assert_array_equal(median(p,q,OLD), three_mass_median(p,q))
    linear = np.tile(np.array(LEVELS)*30, (400,1))
    np.testing.assert_allclose(median(p,linear,LEVELS), median(p,linear[:,::2],OLD), atol=1e-14)
    np.testing.assert_array_equal(median(p,linear[:,::-1],LEVELS), median(p,linear,LEVELS))
    pp = np.array([[.5,0,.5],[.6,.3,.1],[.1,.3,.6],[0,1,0]])
    np.testing.assert_allclose(median(pp,np.tile(np.array(LEVELS)*30,(4,1)),LEVELS),[0,0,30,15])
    assert all(gates({"april":0.,"september":-.01}).values())
    assert not all(gates({"april":.001,"september":-.1}).values())
    assert not all(gates({"april":-.001,"september":-.001}).values())
    print("PASS synthetic: exact old-grid median, dense linear grid, crossings, point-mass ties, fixed selection gates; no training/scoring.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--selfcheck", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only: prepare()
    elif args.selfcheck: selfcheck()
    else: run(predict_only=args.predict_only)
