"""One predeclared fan classifier capacity experiment; quantile heads stay frozen.

Preparation never trains. Development changes only the multiclass head, using
April/September early stopping, and compares against the accepted fan75 blend.
No production recipe is exported unless the declared development gate passes.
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from experiments import fan_three_mass as mass
from experiments import v6_distribution_blend as blend
from experiments.hurdle import load_features

OUT = ROOT / "experiments/results/optimization_v6/fan_classifier_capacity"
OLD = ROOT / "experiments/results/fan_three_mass"
sha, save = blend.sha, blend.write_json


def read(path):
    return json.loads(Path(path).read_text())


def verify(plan):
    for name, value in plan["source_sha256"].items():
        assert sha(ROOT / name) == value, f"Changed frozen source: {name}"


def prepare():
    prior = read(OLD / "plan.json")
    parameters = copy.deepcopy(prior["classifier_parameters"])
    assert parameters["num_leaves"] == 63 and parameters["max_bin"] == 127
    parameters.update(num_leaves=127, max_bin=255, num_threads=3)
    paths = blend.input_paths() + [Path(__file__), ROOT / "experiments/v6_distribution_blend.py",
        blend.OUT / "plan.json", blend.OUT / "candidate_recipe.json"]
    paths += [ROOT / "experiments/cache" / name for name in
              ["train_features.pkl", "extra_features_train.pkl", "thermal_features_train.pkl"]]
    plan = {
        "hypothesis": "A larger multiclass model with finer numeric bins can better distinguish fan zero/interior/thirty states. This is a joint capacity-and-binning intervention, not a num_leaves-only effect.",
        "variant_count": 1,
        "development": ["april", "september"],
        "classifier_parameters": parameters,
        "features": prior["features"],
        "categorical_features": prior["categorical_features"],
        "maximum_rounds": 2000,
        "patience": 100,
        "early_stopping_metric": "multi_logloss",
        "class_labels": {"zero": 0, "interior": 1, "thirty": 2},
        "frozen": "All original q.1/.3/.5/.7/.9 and base model arrays/bytes, all features/seed and other parameters. Do not change shared recipe parameters or use helpers that would refit quantiles with classifier parameters.",
        "blend": ".25 original base median + .75 three-mass median; clip 0..30 then nearest .25",
        "comparison": "Current fan75 analogue for the same development fold, not old .5/.5 v5.",
        "selection": {"each_development_fan_delta_max": 0.0, "mean_competition_weighted_delta_max": -0.001},
        "confirmation": {"fixed_classifier_rounds": "September selected count", "forward_folds": ["march", "may", "july", "august"],
            "forward_mean_fan_delta_max_exclusive": 0.0, "minimum_improving_forward_folds": 3,
            "each_forward_fan_delta_max": 0.01, "winter_retrospective_fan_delta_max": 0.01,
            "no_new_hyperparameters_weights_or_counts": True},
        "scope": "Development only. Confirmation/full-test export requires a separate head-specific contract. No test labels or Public-driven retuning.",
        "runtime": {"maximum_processes": 1, "threads": 3, "launch_requires_root_heavy_slot_release": True},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))},
        "versions": {"lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    path = OUT / "plan.json"
    if path.exists():
        plan["declared_utc"] = read(path)["declared_utc"]
        assert plan == read(path), "Refusing to modify frozen plan"
    else:
        plan["declared_utc"] = datetime.now(timezone.utc).isoformat()
        save(path, plan)
        shutil.copy2(Path(__file__), OUT / "source.py")
    print(path, flush=True)


def states(y):
    y = np.asarray(y)
    assert np.isfinite(y).all() and (y >= 0).all() and (y <= 30).all()
    return np.where(y == 0, 0, np.where(y == 30, 2, 1)).astype(np.int32)


def run(replay=False):
    plan = read(OUT / "plan.json")
    verify(plan)
    old_plan = read(blend.OUT / "plan.json")
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    features = load_features("train", "thermal")
    assert features.index.equals(raw.index) and list(features.columns) == plan["features"]
    results = {}
    for fold, month in blend.FOLDS.items():
        valid, reference, base, old_p, q, slices, meta = blend.read_fold(fold, raw, old_plan)
        train_mask = raw.timestamp.dt.month.lt(month)
        valid_mask = raw.timestamp.dt.month.eq(month)
        observed = train_mask & raw.fan_energy.notna()
        vobs = valid.fan_energy.notna().to_numpy()
        fit = raw.loc[train_mask].reset_index(drop=True)
        xv = features.loc[valid_mask].reset_index(drop=True)
        x = features.loc[observed].reset_index(drop=True)
        y, yv = states(raw.loc[observed, "fan_energy"]), states(valid.loc[vobs, "fan_energy"])
        old_classifier = read(OLD / fold / "models/classifier.json")["contract"]
        assert blend.array_sha(fit.id.to_numpy()) == old_classifier["fit_id_sha256"]
        contract = {"plan_sha256": sha(OUT / "plan.json"), "fold": fold,
            "fit_ids_sha256": blend.array_sha(fit.id.to_numpy()),
            "observed_fit_ids_sha256": blend.array_sha(raw.loc[observed, "id"].to_numpy()),
            "fit_labels_sha256": blend.array_sha(raw.loc[observed, "fan_energy"].to_numpy()),
            "fit_classes_sha256": blend.array_sha(y),
            "evaluation_ids_sha256": blend.array_sha(valid.id.to_numpy()),
            "evaluation_classes_sha256": blend.array_sha(yv),
            "parameters": plan["classifier_parameters"], "features": plan["features"]}
        directory = OUT / fold
        directory.mkdir(parents=True, exist_ok=True)
        model_path, record_path = directory / "classifier.txt", directory / "classifier.json"
        if record_path.exists():
            record = read(record_path)
            assert record["contract"] == contract and sha(model_path) == record["sha256"]
            model = lgb.Booster(model_file=str(model_path))
            p = model.predict(xv, num_threads=3)
            np.testing.assert_array_equal(p, np.load(directory / "probability.npy"))
        else:
            assert not replay, "Replay may not fit missing models"
            started = time.monotonic()
            print(f"{fold}: classifier capacity127/bin255, {len(y):,} train rows", flush=True)
            ds = lgb.Dataset(x, label=y, categorical_feature=plan["categorical_features"])
            vs = lgb.Dataset(xv.loc[vobs], label=yv, reference=ds)
            history = {}
            model = lgb.train(plan["classifier_parameters"], ds,
                num_boost_round=plan["maximum_rounds"], valid_sets=[vs], valid_names=["development"],
                callbacks=[lgb.early_stopping(plan["patience"]), lgb.log_evaluation(250), lgb.record_evaluation(history)])
            p = model.predict(xv, num_threads=3)
            model.save_model(str(model_path), num_iteration=model.best_iteration)
            reloaded = lgb.Booster(model_file=str(model_path))
            np.testing.assert_array_equal(p, reloaded.predict(xv, num_threads=3))
            assert reloaded.feature_name() == plan["features"]
            assert reloaded.num_trees() == 3 * model.best_iteration
            assert reloaded.num_model_per_iteration() == 3
            record = {"contract": contract, "selected_rounds": int(model.best_iteration),
                "sha256": sha(model_path), "seconds": time.monotonic() - started,
                "best_logloss": float(model.best_score["development"]["multi_logloss"]),
                "saved_reload_exact": True}
            np.save(directory / "probability.npy", p)
            save(record_path, record)
            save(directory / "history.json", history)
            del reloaded, ds, vs
        baseline = blend.processed(.25 * base + .75 * mass.three_mass_median(old_p, q))
        candidate = blend.processed(.25 * base + .75 * mass.three_mass_median(p, q))
        target = valid.fan_energy.to_numpy(dtype=float)
        slices.update(truth_zero=target == 0, truth_thirty=target == 30,
                      truth_interior=(target > 0) & (target < 30))
        first, second = [blend.score_slices(target, z, slices) for z in (baseline, candidate)]
        delta = second["overall"]["mae"] - first["overall"]["mae"]
        result = {"fold": fold, "baseline": first, "candidate": second,
            "fan_mae_delta": delta, "weighted_delta": .2 * delta,
            "classifier": record, "quantiles_sha256": sha(OLD / fold / "quantiles.npy"),
            "base_models_unchanged": True, "original_quantile_models_unchanged": True}
        for name, value in [("ids", valid.id.to_numpy()), ("baseline_fan", baseline), ("candidate_fan", candidate)]:
            path = directory / f"{name}.npy"
            if path.exists():
                np.testing.assert_array_equal(np.load(path), value)
            else:
                np.save(path, value)
        if (directory / "metrics.json").exists():
            assert read(directory / "metrics.json") == result
        else:
            save(directory / "metrics.json", result)
        results[fold] = result
        print(f"{fold} fan delta {delta:+.9f}, rounds {record['selected_rounds']}", flush=True)
        del model, x, xv
        gc.collect()
    deltas = [r["fan_mae_delta"] for r in results.values()]
    mean_weighted = float(np.mean(deltas) * .2)
    accepted = max(deltas) <= 0 and mean_weighted <= -.001
    selection = {"development_passed": bool(accepted), "fan_deltas": dict(zip(results, deltas)),
        "mean_weighted_delta": mean_weighted, "plan_sha256": sha(OUT / "plan.json"),
        "no_public_forecast": True, "next_action": "Freeze head-specific confirmation contract" if accepted else "Reject; no production export"}
    if (OUT / "selection.json").exists():
        assert read(OUT / "selection.json") == selection
    else:
        save(OUT / "selection.json", selection)
    verify(plan)
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        run(replay=args.replay)
