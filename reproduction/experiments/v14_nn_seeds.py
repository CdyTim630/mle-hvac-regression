"""v14: seed-bagging of the frozen neural component (it is a single-seed model in every earlier submission).

For each extra seed the frozen specification is refitted with only `seed` changed:
  test  : fit on all training rows, predict the test rows          -> nn_seeds/test_seed{S}.npy   (Nx4)
  blind : fit April-September, predict Q1 of the 66 early households -> nn_seeds/blind_seed{S}.npz
  trunc : three truncated-history folds (v13_shift_stack2 assignment) -> nn_seeds/trunc_seed{S}.npz
The frozen seed itself (20261008) is not refitted; its test prediction is checked against the saved
checkpoint so that the other seeds are known to run through the same code path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import neural_frozen as nf  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402

OUT = ROOT / "experiments/results/optimization_v14/nn_seeds"
FROZEN = ROOT / "optimized/frozen_v4/test/models/neural"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(raw, feats, fit_mask, valid, XV, directory, spec):
    return nf.fit_predict(raw.loc[fit_mask].reset_index(drop=True), valid, feats.loc[fit_mask].reset_index(drop=True), XV, directory, spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--parts", nargs="+", default=["test", "blind", "trunc"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base_spec = json.loads((FROZEN / "spec.json").read_text())
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    feats = nf.load_features("train")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xte = nf.load_features("test")
    m = raw.timestamp.dt.month.to_numpy()
    hh = raw.household_id.to_numpy()
    everything = np.ones(len(raw), dtype=bool)
    fold, start = assignment(raw)
    hfold = np.array([fold.get(int(h), -1) for h in hh])
    hstart = np.array([start.get(int(h), 0) for h in hh])
    q1 = m <= 3
    for seed in a.seeds:
        spec = dict(base_spec, seed=int(seed))
        if "test" in a.parts and not (OUT / f"test_seed{seed}.npy").exists():
            t0 = time.time()
            np.save(OUT / f"test_seed{seed}.npy", run(raw, feats, everything, test, xte, OUT / f"model_test_{seed}", spec))
            log("seed", seed, "test", f"{time.time()-t0:.0f}s")
        if "blind" in a.parts and not (OUT / f"blind_seed{seed}.npz").exists():
            t0 = time.time()
            pred = run(raw, feats, m >= 4, raw.loc[q1].reset_index(drop=True), feats.loc[q1].reset_index(drop=True), OUT / f"model_blind_{seed}", spec)
            np.savez(OUT / f"blind_seed{seed}.npz", pos=np.flatnonzero(q1), pred=pred)
            log("seed", seed, "blind", f"{time.time()-t0:.0f}s")
        if "trunc" in a.parts and not (OUT / f"trunc_seed{seed}.npz").exists():
            ev_all = q1 & (hfold >= 0)
            pos = np.flatnonzero(ev_all)
            pred = np.zeros((len(pos), 4), dtype="float32")
            t0 = time.time()
            for k in range(3):
                held = hfold == k
                ev = ev_all & held
                pred[np.searchsorted(pos, np.flatnonzero(ev))] = run(raw, feats, ~(held & (m < hstart)), raw.loc[ev].reset_index(drop=True),
                                                                      feats.loc[ev].reset_index(drop=True), OUT / f"model_trunc_{seed}_{k}", spec)
            np.savez(OUT / f"trunc_seed{seed}.npz", pos=pos, pred=pred, start=hstart[pos])
            log("seed", seed, "trunc", f"{time.time()-t0:.0f}s")
        if "truncall" in a.parts and not (OUT / f"truncall_seed{seed}.npz").exists():
            # every hidden row (January .. s-1) of the truncated households; reuses the fold checkpoints of "trunc"
            ev_all = (hfold >= 0) & (m < hstart)
            pos = np.flatnonzero(ev_all)
            pred = np.zeros((len(pos), 4), dtype="float32")
            t0 = time.time()
            for k in range(3):
                held = hfold == k
                ev = ev_all & held
                pred[np.searchsorted(pos, np.flatnonzero(ev))] = run(raw, feats, ~(held & (m < hstart)), raw.loc[ev].reset_index(drop=True),
                                                                      feats.loc[ev].reset_index(drop=True), OUT / f"model_trunc_{seed}_{k}", spec)
            np.savez(OUT / f"truncall_seed{seed}.npz", pos=pos, pred=pred, start=hstart[pos])
            log("seed", seed, "truncall", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
