"""Freeze forward-selected fan configurations, then inspect winter backcast MAE."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import gc
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

from experiments.cold_transfer import ROOT, OUT, CATS, metrics, save


def run(args):
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    base = pd.read_pickle(ROOT / "experiments/cache/train_features.pkl")
    training = raw.timestamp.ge(pd.Timestamp("2017-04-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-10-01", tz="UTC"))
    evaluation = raw.timestamp.ge(pd.Timestamp("2017-02-01", tz="UTC")) & raw.timestamp.lt(pd.Timestamp("2017-03-01", tz="UTC"))
    fit, valid = raw.loc[training], raw.loc[evaluation].reset_index(drop=True)
    assert valid.household_id.isin(fit.household_id).all()
    expected = pd.read_csv(OUT / "february_rows.csv.gz", usecols=["id"])
    assert expected.id.tolist() == valid.id.tolist()
    for variant in args.variants:
        key = variant + "_fan_energy"
        path = OUT / f"{key}.json"
        if path.exists() and not args.force:
            print("Reuse", key, flush=True)
            continue
        if variant == "strong_l1":
            source_path = ROOT / "experiments/results/global/strong_l1/september_fan_energy.json"
            source = json.loads(source_path.read_text())
            rounds = 2451
            features = source["features"]
            X = base
        else:
            source_path = ROOT / "experiments/results/feature_search/physical/metrics.json"
            source = json.loads(source_path.read_text())["september"]
            rounds = 1499
            features = source["features"]
            extra = pd.read_pickle(ROOT / "experiments/cache/extra_features_train.pkl")
            X = pd.concat([base, extra.loc[:, ~extra.columns.str.startswith("future_")]], axis=1)
            del extra
        assert list(X.columns) == features
        params = source["parameters"].copy()
        params["num_threads"] = args.threads
        manifest = {"variant": variant, "target": "fan_energy", "rounds": rounds,
                    "parameters": params, "features": features,
                    "source_configuration": str(source_path.relative_to(ROOT)),
                    "selection": "Rounds fixed from September forward validation before February evaluation; no February early stopping",
                    "evaluation_type": "Retrospective seasonal backcast; fit Apr-Sep, evaluate Feb; not forward validation"}
        save(OUT / f"{key}_manifest.json", manifest)
        observed = training & raw.fan_energy.notna()
        train_set = lgb.Dataset(X.loc[observed], label=raw.loc[observed, "fan_energy"], categorical_feature=CATS)
        start = time.monotonic()
        print(f"Fit {key}: {observed.sum():,} rows, {rounds} frozen rounds, {len(features)} features", flush=True)
        def progress(env):
            if (env.iteration + 1) % 500 == 0:
                print(f"{key}: {env.iteration + 1}/{rounds} rounds", flush=True)
        model = lgb.train(params, train_set, num_boost_round=rounds, callbacks=[progress])
        prediction = np.maximum(model.predict(X.loc[evaluation], num_threads=args.threads), 0)
        np.save(OUT / f"{key}_predictions.npy", prediction)
        model.save_model(str(OUT / f"{key}.txt"))
        thresholded = np.where(prediction < 4, 0, prediction)
        record = {**manifest, "seconds": time.monotonic()-start,
                  "raw": metrics(valid, prediction, "fan_energy", fit),
                  "thresholded": metrics(valid, thresholded, "fan_energy", fit),
                  "thresholded_capped": metrics(valid, thresholded.clip(0, 30), "fan_energy", fit)}
        save(path, record)
        print(f"Result {key}: raw {record['raw']['overall']['mae']:.6f}, threshold {record['thresholded']['overall']['mae']:.6f}, threshold+cap {record['thresholded_capped']['overall']['mae']:.6f}, {record['seconds']:.1f}s", flush=True)
        del train_set, model, X
        gc.collect()
    # Consistent comparisons, including the empirical cap for every available arm.
    rows = []
    for variant in ["baseline", "fair_noseason", "strong_l1", "physical"]:
        path = OUT / f"{variant}_fan_energy_predictions.npy"
        if not path.exists():
            continue
        prediction = np.load(path)
        for name in ["raw", "threshold4", "threshold4_cap30"]:
            p = prediction.copy()
            if name != "raw":
                p = np.where(p < 4, 0, p)
            if name.endswith("cap30"):
                p = p.clip(0, 30)
            m = metrics(valid, p, "fan_energy", fit)
            rows.append({"variant": variant, "processing": name,
                         **{k + "_mae": v["mae"] for k, v in m.items()}})
    pd.DataFrame(rows).to_csv(OUT / "fan_candidate_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=["strong_l1", "physical"], default=["strong_l1", "physical"])
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
