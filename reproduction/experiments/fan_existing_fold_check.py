"""Fixed three-mass fan checks against immutable existing March/August/winter controls.

Only the new three-mass component can be fitted. All other components are read
from saved arrays. Winter is a matched retrospective stress test with April
base-fan counts and September thermal counts, not an exact full-v4 replay.
The candidate must already be frozen from September development before use.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
import train_optimized as runner
from experiments import forward_target_check as check

BASE_KEY = "fan_energy__hurdle_base"
THERMAL_KEY = "fan_energy__hurdle_thermal_q50_3993"
TARGET = "fan_energy"
LEVELS = [.1, .3, .5, .7, .9]
WINTER_BASE_ROUNDS = {"classifier": 307, "0.1": 434, "0.3": 471, "0.5": 1000}
FORWARD = {"march": ("2017-03-01", "2017-04-01"),
           "august": ("2017-08-01", "2017-09-01")}


def hashes(paths):
    return {str(p.resolve().relative_to(ROOT) if p.resolve().is_relative_to(ROOT) else p.resolve()):
            runner.file_digest(p) for p in paths}


def validate_candidate(baseline, candidate):
    check.validate_isolated_change(baseline, candidate, [TARGET])
    cfg = candidate["targets"][TARGET]
    base_cfg = baseline["targets"][TARGET]
    assert baseline["energy_quantum"] == candidate["energy_quantum"] == .25
    assert base_cfg["cap"] == cfg["cap"] == 30
    assert not cfg.get("zero_threshold", 0) and not cfg.get("local_weight", 0)
    assert not base_cfg.get("zero_threshold", 0) and not base_cfg.get("local_weight", 0)
    assert candidate.get("neural", {}).get("weights", [0]*4)[3] == 0
    assert base_cfg["members"] == [{"component": BASE_KEY, "weight": .5},
                                     {"component": THERMAL_KEY, "weight": .5}]
    members = {m["component"]: m["weight"] for m in cfg["members"]}
    assert len(members) == len(cfg["members"]), "Duplicate fan members"
    new_keys = set(members)-{BASE_KEY, THERMAL_KEY}
    assert len(new_keys) == 1, "Exactly one new component is permitted"
    new_key = next(iter(new_keys))
    assert members in [{BASE_KEY: .5, new_key: .5},
                       {BASE_KEY: .5, THERMAL_KEY: .25, new_key: .25}]
    for key in set(members)-{new_key}:
        assert candidate["components"][key] == baseline["components"][key]
    spec = candidate["components"][new_key]
    assert spec["kind"] == "fan_three_mass" and spec["target"] == TARGET
    assert spec["levels"] == LEVELS and spec.get("anchor", "none") == "none"
    assert spec["features"] == baseline["components"][THERMAL_KEY]["features"]
    assert spec["categorical_features"] == baseline["components"][THERMAL_KEY]["categorical_features"]
    assert set(spec["rounds"]) == {"classifier", *map(str, LEVELS)}
    assert all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in spec["rounds"].values())
    assert not ({"objective", "metric", "num_class", "alpha"} & set(spec["parameters"])), "Use neutral common parameters"
    return new_key


def verify_development_spec(spec):
    """Verify frozen counts against saved September heads without evaluating labels."""
    directory = ROOT / "experiments/results/fan_three_mass/september"
    report_path = directory / "metrics.json"
    report = json.loads(report_path.read_text())
    files = [report_path]
    records = {}
    for head in ["classifier", *map(str, LEVELS)]:
        info = report["heads"][head]
        assert info["selected_rounds"] == spec["rounds"][head]
        contract = info["contract"]
        assert contract["features"] == spec["features"]
        assert contract["categorical_features"] == spec["categorical_features"]
        neutral = {k: v for k, v in contract["parameters"].items()
                   if k not in {"objective", "metric", "num_class", "alpha", "num_threads"}}
        expected = {k: v for k, v in spec["parameters"].items() if k != "num_threads"}
        assert neutral == expected, f"Development parameter mismatch: {head}"
        filename = "classifier.txt" if head == "classifier" else f"q{head}.txt"
        path = directory / "models" / filename
        assert runner.file_digest(path) == info["model_sha256"]
        model = lgb.Booster(model_file=str(path))
        count = spec["rounds"][head]
        assert model.current_iteration() == count
        assert model.num_trees() == count*(3 if head == "classifier" else 1)
        assert model.feature_name() == spec["features"]
        objective = "multiclass" if head == "classifier" else "quantile"
        assert model.params["objective"] == objective
        if head == "classifier": assert int(model.params["num_class"]) == 3
        else: assert float(model.params["alpha"]) == float(head)
        records[head] = {"iterations": count, "trees": model.num_trees()}
        files.append(path)
        del model
    return {"heads": records, "source_sha256": hashes(files)}


def finalized(recipe, components):
    members = recipe["targets"][TARGET]["members"]
    value = sum(m["weight"]*components[m["component"]] for m in members)
    return np.round(np.clip(value, 0, 30)/.25)*.25


def inspect_model(path, spec, head):
    model = lgb.Booster(model_file=str(path))
    assert model.feature_name() == spec["features"]
    assert model.num_trees() == spec["rounds"][head]
    assert model.params["objective"] == ("binary" if head == "classifier" else "quantile")
    if head != "classifier": assert float(model.params["alpha"]) == float(head)
    return model


def read_modern_component(directory, spec, fit, valid, signature):
    meta = directory / "manifest.json"
    assert json.loads(meta.read_text()) == check.manifest(spec, fit, signature)
    np.testing.assert_array_equal(np.load(directory / "prediction_ids.npy"), valid.id.to_numpy())
    p, q = np.load(directory / "probability.npy"), np.load(directory / "quantiles.npy")
    assert p.shape == (len(valid),) and q.shape == (len(valid), len(spec["levels"]))
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((p>=0)&(p<=1)).all()
    value = runner.mixture_median(p, q, spec["levels"])
    np.testing.assert_array_equal(value, np.load(directory / "predictions.npy"))
    paths = [meta, *[directory/name for name in ["prediction_ids.npy", "probability.npy", "quantiles.npy", "predictions.npy"]]]
    for head in ["classifier", *map(str, spec["levels"])]:
        path = directory / ("classifier.txt" if head == "classifier" else f"q{head}.txt")
        model = inspect_model(path, spec, head)
        del model
        paths.append(path)
    return value, {"manifest_exact_match": True, "saved_prediction_bitwise_reconstructed": True,
                   "source_sha256": hashes(paths)}


def forward_control(fold, baseline, fit, valid, signature):
    folder = ROOT / "optimized/frozen_v4" / fold
    assert json.loads((folder / "recipe.json").read_text()) == baseline
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    values, provenance = {}, {}
    for key in [BASE_KEY, THERMAL_KEY]:
        values[key], provenance[key] = read_modern_component(folder / "models/fan_energy" / key,
            baseline["components"][key], fit, valid, signature)
    stored = np.load(folder / "predictions.npy")[:, 3]
    np.testing.assert_array_equal(finalized(baseline, values), stored)
    provenance["reference"] = {"source_sha256": hashes([folder / name for name in ["ids.npy", "predictions.npy", "recipe.json"]]),
        "final_control_bitwise_reconstructed": True, "interpretation": "Existing fixed-v4 forward robustness fold"}
    return values, stored, provenance


def winter_control(baseline, fit, valid, xv, signature, threads):
    folder = ROOT / "optimized/fan_q50_3993_winter"
    old = json.loads((folder / "recipe.json").read_text())
    assert old["components"][THERMAL_KEY] == baseline["components"][THERMAL_KEY]
    np.testing.assert_array_equal(np.load(folder / "ids.npy"), valid.id.to_numpy())
    run = json.loads((folder / "run.json").read_text())
    assert run["status"] == "complete" and run["feature_signature"] == signature
    assert run["fit_manifest"] == check.manifest(baseline["components"][THERMAL_KEY], fit, signature)
    thermal, provenance = read_modern_component(folder / "models/thermal_q50_3993",
        baseline["components"][THERMAL_KEY], fit, valid, signature)
    legacy = ROOT / "experiments/results/hurdle/cold_transfer"
    config = json.loads((legacy / "configuration.json").read_text())
    details = json.loads((legacy / "metrics.json").read_text())["cold_transfer"]
    assert details["rounds"][TARGET] == WINTER_BASE_ROUNDS
    spec = {**baseline["components"][BASE_KEY], "rounds": WINTER_BASE_ROUNDS}
    assert config["features"] == spec["features"] and config["levels"] == spec["levels"]
    assert config["folds"] == ["cold_transfer"] and config["lightgbm_version"] == lgb.__version__
    report = json.loads((folder / "metrics.json").read_text())
    for relative, expected in report["source_base_prediction_sha256"].items():
        assert runner.file_digest(ROOT / relative) == expected
    np.testing.assert_array_equal(valid.id.to_numpy(), np.load(legacy / "cold_transfer_id.npy"))
    p = np.load(legacy / "cold_transfer_fan_energy_probability.npy")
    q = np.load(legacy / "cold_transfer_fan_energy_quantiles.npy")
    base = np.load(legacy / "cold_transfer_prediction.npy")[:, 3]
    assert p.shape == (len(valid),) and q.shape == (len(valid), 3)
    rebuilt = runner.mixture_median(p, q, spec["levels"])
    np.testing.assert_allclose(rebuilt, base, rtol=1e-7, atol=1e-5)
    paths = [legacy/name for name in ["configuration.json", "metrics.json", "cold_transfer_id.npy",
        "cold_transfer_prediction.npy", "cold_transfer_fan_energy_probability.npy", "cold_transfer_fan_energy_quantiles.npy"]]
    replay = {}
    for i, head in enumerate(["classifier", *map(str, spec["levels"])]):
        suffix = "classifier" if head == "classifier" else f"q{head}"
        path = legacy / "models/cold_transfer" / f"fan_energy_{suffix}.txt"
        model = inspect_model(path, spec, head)
        expected = p if head == "classifier" else q[:, i-1]
        actual = model.predict(xv.loc[:, spec["features"]], num_threads=threads)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        replay[head] = float(np.max(np.abs(actual-expected)))
        paths.append(path)
        del model
    values = {BASE_KEY: base, THERMAL_KEY: thermal}
    stored = np.load(folder / "q50_3993_mixture_rounded.npy")
    np.testing.assert_array_equal(finalized(baseline, values), stored)
    return values, stored, {THERMAL_KEY: provenance, BASE_KEY: {
        "legacy_provenance_limit": "No historical fit-ID/label-hash manifest exists for this base model; none invented. Verify original report hashes, IDs, model schema/counts/objective, and full saved-model p/q replay.",
        "counts": WINTER_BASE_ROUNDS, "p_q_replay_max_abs_difference": replay,
        "float32_saved_base_max_abs_difference": float(np.max(np.abs(rebuilt-base))),
        "original_base_array_preserved": True, "source_sha256": hashes(paths)},
        "reference": {"interpretation": "Matched retrospective Apr-Sep -> February stress; April base counts plus September thermal counts, not exact full-v4 September-count replay.",
            "final_control_bitwise_reconstructed": True,
            "source_sha256": hashes([folder/name for name in ["ids.npy", "recipe.json", "run.json", "metrics.json", "q50_3993_mixture_rounded.npy"]])}}


def paired_bootstrap(valid, truth, control, candidate, observed, repetitions=4000):
    delta = np.abs(candidate[observed]-truth[observed])-np.abs(control[observed]-truth[observed])
    grouped = pd.DataFrame({"household": valid.loc[observed, "household_id"].to_numpy(), "delta": delta}).groupby("household").delta.agg(["sum", "count"])
    rng = np.random.default_rng(20261008)
    draws = rng.integers(0, len(grouped), size=(repetitions, len(grouped)))
    bootstrap = grouped["sum"].to_numpy()[draws].sum(axis=1)/grouped["count"].to_numpy()[draws].sum(axis=1)
    return {"fan_mae_delta": float(delta.mean()), "weighted_delta": float(.2*delta.mean()),
        "fan_delta_95pct": np.quantile(bootstrap, [.025, .975]).tolist(),
        "weighted_delta_95pct": (.2*np.quantile(bootstrap, [.025, .975])).tolist(),
        "households": len(grouped), "repetitions": repetitions,
        "limitation": "Conditional on frozen predictions; excludes repeated-selection uncertainty and is not an independent-test confidence interval."}


def score_comparison(fit, valid, control, candidate):
    observed_fit = fit.loc[fit[TARGET].notna()]
    counts = observed_fit.groupby("household_id").size()
    cold_counts = observed_fit.loc[observed_fit.Outdoor_Temperature.lt(50)].groupby("household_id").size()
    history = valid.household_id.map(counts).fillna(0).to_numpy()
    cold_history = valid.household_id.map(cold_counts).fillna(0).to_numpy()
    weather = valid.Outdoor_Temperature.to_numpy()
    slices = {"overall": np.ones(len(valid), bool), "cold_lt50": weather<50, "outdoor_le30": weather<=30,
        "outdoor_30_to_lt50": (weather>30)&(weather<50), "outdoor_ge50": weather>=50,
        "warm_ge80": weather>=80, "unseen": history==0, "seen": history>0,
        "short_history_lt672": history<672, "established_ge672": history>=672,
        "no_cold_labels": cold_history==0, "cold_support_lt100": cold_history<100}
    y = valid[TARGET].to_numpy()
    observed = np.isfinite(y)
    result = {}
    for name, take in slices.items():
        take = take & observed
        a, b = np.abs(control[take]-y[take]), np.abs(candidate[take]-y[take])
        result[name] = {"rows": int(take.sum()), "households": int(valid.loc[take,"household_id"].nunique()),
            "baseline_fan_mae": float(a.mean()) if take.any() else None,
            "candidate_fan_mae": float(b.mean()) if take.any() else None,
            "fan_delta": float((b-a).mean()) if take.any() else None,
            "weighted_delta": float(.2*(b-a).mean()) if take.any() else None}
    return {"slices": result, "paired_household_bootstrap": paired_bootstrap(valid,y,control,candidate,observed)}


def split(raw, x, fold):
    if fold == "winter":
        train = raw.timestamp.ge(pd.Timestamp("2017-04-01",tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01",tz="UTC"))
        valid = raw.timestamp.ge(pd.Timestamp("2017-02-01",tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01",tz="UTC"))
        valid &= raw.household_id.isin(raw.loc[train,"household_id"])
    else:
        start,end = [pd.Timestamp(s,tz="UTC") for s in FORWARD[fold]]
        train,valid = raw.timestamp.lt(start), raw.timestamp.ge(start)&raw.timestamp.lt(end)
    assert not (train&valid).any()
    return [frame.loc[mask].reset_index(drop=True) for frame,mask in [(raw,train),(raw,valid),(x,train),(x,valid)]]


def fit_candidate_only(key, spec, fit, valid, x, xv, folder, signature, threads):
    assert spec["kind"] == "fan_three_mass"
    destination = folder / "new_component" / key
    # The helper sees no validation targets; old components are never passed to it.
    stripped = valid.drop(columns=[t for t in runner.core.TARGETS if t in valid])
    return check.fit_component(spec, fit, stripped, x, xv, destination, signature, threads, prior=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT/"experiments/recipes/frozen_v4.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", choices=["march","august","winter"], default=["march","august","winter"])
    parser.add_argument("--threads", type=int, choices=[1,2,3], default=3)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze recipe/source declaration without loading validation data or fitting")
    args = parser.parse_args()
    baseline, candidate = [json.loads(p.read_text()) for p in [args.baseline,args.candidate]]
    key = validate_candidate(baseline,candidate)
    development = verify_development_spec(candidate["components"][key])
    output = args.output_dir.resolve()
    for protected in [ROOT/"optimized/frozen_v4",ROOT/"optimized/fan_q50_3993_winter",ROOT/"experiments/results/hurdle"]:
        assert not output.is_relative_to(protected.resolve()), "Output must not overwrite an existing source"
    declaration_path = output/"declaration.json"
    if output.exists() and any(output.iterdir()) and not declaration_path.exists():
        raise ValueError("Use an empty new output directory")
    declaration = {"baseline_sha256":runner.digest(baseline),"candidate_sha256":runner.digest(candidate),
        "new_component":key,"frozen_rounds":candidate["components"][key]["rounds"],"folds":args.folds,
        "development":development,"threads":args.threads,
        "source_sha256":hashes([Path(__file__),ROOT/"experiments/forward_target_check.py",ROOT/"experiments/fan_three_mass.py",ROOT/"train_optimized.py",ROOT/"experiments/hurdle.py"]),
        "versions":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"lightgbm":lgb.__version__},
        "policy":"Only one new six-head component may fit; fixed September counts, no validation early stopping. May/July are not evaluated.",
        "winter_note":"Matched stress uses original April-count base fan plus September-count thermal control; no invented legacy fit manifest."}
    if declaration_path.exists(): assert json.loads(declaration_path.read_text()) == declaration
    else:
        output.mkdir(parents=True,exist_ok=True)
        runner.core.save_json(declaration_path,declaration)
        runner.core.save_json(output/"declared_at.json",{"utc":datetime.now(timezone.utc).isoformat()})
        for path in [args.baseline,args.candidate]: shutil.copy2(path,output/("baseline.json" if path==args.baseline else "candidate.json"))
        for name in declaration["source_sha256"]:
            source=ROOT/name
            destination=output/"source_snapshot"/source.relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
    if args.prepare_only:
        print(f"Declaration prepared: {declaration_path}")
        return
    signature=runner.checked_cache()
    raw=pd.read_pickle(ROOT/"experiments/cache/train.pkl")
    x=runner.load_features("train","thermal")
    assert raw.index.equals(x.index) and raw.id.is_unique
    for fold in args.folds:
        fit,valid,xx,xv=split(raw,x,fold)
        if fold=="winter": values,control,provenance=winter_control(baseline,fit,valid,xv,signature,args.threads)
        else: values,control,provenance=forward_control(fold,baseline,fit,valid,signature)
        folder=output/fold;folder.mkdir(exist_ok=True)
        runner.core.save_json(folder/"control_provenance.json",provenance)
        values[key]=fit_candidate_only(key,candidate["components"][key],fit,valid,xx,xv,folder,signature,args.threads)
        prediction=finalized(candidate,values)
        assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=30)).all()
        np.save(folder/"ids.npy",valid.id.to_numpy());np.save(folder/"baseline_fan.npy",control);np.save(folder/"candidate_fan.npy",prediction)
        report={"declaration_sha256":runner.file_digest(declaration_path),"fold":fold,"fit_rows":len(fit),"rows":len(valid),
            "interpretation":provenance["reference"]["interpretation"],"only_new_component_fitted":key,
            "weighted_delta_definition":"0.2 * fan MAE delta, keeping the other three targets unchanged; no fabricated four-target absolute score.",
            **score_comparison(fit,valid,control,prediction),"completed_utc":datetime.now(timezone.utc).isoformat()}
        for item in provenance.values():
            for path,expected in item.get("source_sha256",{}).items(): assert runner.file_digest(ROOT/path)==expected
        report["immutable_control_sources_unchanged"]=True
        runner.core.save_json(folder/"metrics.json",report)
        runner.core.log(f"{fold}: {report['slices']['overall']}")
        del fit,valid,xx,xv,values
        gc.collect()


if __name__=="__main__":main()
