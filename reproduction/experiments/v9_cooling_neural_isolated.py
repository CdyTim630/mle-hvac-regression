"""Pure-Torch runtime wrapper for the unchanged frozen HVAC neural component.

On this environment mixing LightGBM/OpenMP and PyTorch can segfault at device
transfer. Supply only the original constants/log needed by neural_frozen and
neural_baseline. All scoring and every LightGBM API are explicitly forbidden.
No model architecture, training recipe, source snapshot, or data is changed.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd


def forbidden(*args, **kwargs):
    raise RuntimeError("Native LightGBM and validation scoring are forbidden in the isolated neural runner")


lightgbm_guard = types.ModuleType("lightgbm")
lightgbm_guard.__file__ = str(Path(__file__))
lightgbm_guard.train = forbidden
lightgbm_guard.Dataset = forbidden
lightgbm_guard.Booster = forbidden
sys.modules["lightgbm"] = lightgbm_guard
core = types.ModuleType("train_hvac")
core.__file__ = str(Path(__file__))
core.TARGETS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
core.WEIGHTS = np.array([.4, .2, .2, .2])
core.CATEGORICAL = ["household_id", "schedule_code", "schedule_kind"]
core.score = forbidden
core.log = lambda text: print(time.strftime("%H:%M:%S"), text, flush=True)
sys.modules["train_hvac"] = core
import torch
from experiments import neural_frozen

OUT = ROOT / "experiments/results/optimization_v9/cooling_four_mass"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ash(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(args):
    plan = json.loads((OUT / "plan.json").read_text())
    for relative, digest in plan["source_sha256"].items():
        assert sha(ROOT / relative) == digest, relative
    spec = plan["neural_spec"]
    assert spec["targets"] == core.TARGETS and spec["categorical_features"] == core.CATEGORICAL
    assert spec["loss_weights"] == core.WEIGHTS.tolist() and spec["epochs"] == 28
    contract = {"parent_plan_sha256": sha(OUT / "plan.json"), "wrapper_sha256": sha(Path(__file__)),
        "neural_source_sha256": neural_frozen.source_hashes(), "native_lightgbm_blocked": True,
        "core_stub_exports": ["TARGETS", "WEIGHTS", "CATEGORICAL", "log", "score(forbidden)"],
        "training_model_changes": "None. Calls original neural_frozen.fit_predict, original fixed28epoch spec/seed/LR and MPS auto device.",
        "reason": "Mixed-LightGBM/Torch process exited139 after28April epochs before checkpoint; no model/prediction/score existed.",
        "torch": torch.__version__}
    contract_path = OUT / "neural_isolated_runtime_contract.json"
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == contract
    else:
        save(contract_path, contract)
    if args.plan_only:
        print("ISOLATED_RUNTIME_FROZEN", sha(contract_path), flush=True)
        return
    cache = ROOT / "experiments/cache"
    raw = pd.read_pickle(cache / "train.pkl")
    x = pd.read_pickle(cache / "train_features.pkl")
    extra = pd.read_pickle(cache / "extra_features_train.pkl")
    thermal = pd.read_pickle(cache / "thermal_features_train.pkl")
    assert x.index.equals(extra.index) and x.index.equals(thermal.index) and x.index.equals(raw.index)
    x = pd.concat([x, extra.loc[:, ~extra.columns.str.startswith("future_")], thermal], axis=1)
    del extra, thermal
    assert list(x.columns) == plan["features"]
    for fold, month in [("april", 4), ("september", 9)]:
        fm = raw.timestamp.lt(pd.Timestamp(f"2017-{month:02d}-01", tz="UTC"))
        vm = raw.timestamp.dt.month.eq(month)
        fit, valid = raw.loc[fm].reset_index(drop=True), raw.loc[vm].reset_index(drop=True)
        xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
        directory = OUT / fold
        directory.mkdir(parents=True, exist_ok=True)
        npred = neural_frozen.fit_predict(fit, valid.drop(columns=core.TARGETS), xx, xv,
            directory / "neural", spec, predict_only=args.predict_only, feature_signature=plan["cache_signature"])
        path = directory / "neural_predictions.npy"
        if args.predict_only:
            np.testing.assert_array_equal(np.load(path), npred)
        else:
            np.save(path, npred)
            np.save(directory / "ids.npy", valid.id.to_numpy())
            save(directory / "neural_prediction_identity.json", {"sha256": sha(path),
                "fit_ids_sha256": ash(fit.id), "evaluation_ids_sha256": ash(valid.id),
                "manifest_sha256": sha(directory / "neural/manifest.json"), "plan_sha256": sha(OUT / "plan.json")})
        print("NEURAL_READY", fold, flush=True)
    if args.predict_only:
        save(OUT / "neural_replay_audit.json", {"passed": True, "folds": ["april", "september"],
            "native_lightgbm_loaded": False, "optimizer_creation_forbidden": True, "all_saved_predictions_exact": True,
            "runtime_contract_sha256": sha(contract_path), "completed_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.predict_only:
        torch.optim.AdamW = forbidden
    run(args)
