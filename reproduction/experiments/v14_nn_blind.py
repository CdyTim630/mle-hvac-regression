"""v14: season-shift simulations for the frozen neural component (it supplies 25% of indoor temperature).

The v13 stage-2 corrector was learned from the tree ensemble's blind error only and is added on top of
0.75 tree + 0.25 NN.  The NN (household embedding, year_sin/year_cos inputs) never went through the
blind simulation, and for late-joining test households its December indoor temperature falls more than
1 F below the heat setpoint in ~19% of rows (truth: ~4%).

  blind : fit April-September only, predict January-March of the 66 households with Q1 labels
  trunc : 3 folds, held households truncated to "joined in month s" (same assignment as
          v13_shift_stack2.py), predict their January-March

Fixed frozen specification (epochs, schedule, seed); no validation label is read during fitting.
Output: results/optimization_v14/nn_blind/{blind,trunc}_q1.npz  (pos = train row positions, pred = Nx4)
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

OUT = ROOT / "experiments/results/optimization_v14/nn_blind"
SPEC = ROOT / "optimized/frozen_v4/test/models/neural/spec.json"


def run(raw, feats, fit_mask, pred_mask, directory, spec):
    fit = raw.loc[fit_mask].reset_index(drop=True)
    X = feats.loc[fit_mask].reset_index(drop=True)
    valid = raw.loc[pred_mask].reset_index(drop=True)
    XV = feats.loc[pred_mask].reset_index(drop=True)
    return nf.fit_predict(fit, valid, X, XV, directory, spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["blind", "trunc", "both"], default="both")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC.read_text())
    raw = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    feats = nf.load_features("train")
    m = raw.timestamp.dt.month.to_numpy()
    hh = raw.household_id.to_numpy()
    if a.mode in ("blind", "both"):
        q1 = m <= 3
        t0 = time.time()
        pred = run(raw, feats, m >= 4, q1, OUT / "blind_model", spec)
        np.savez(OUT / "blind_q1.npz", pos=np.flatnonzero(q1), pred=pred)
        print(time.strftime("%H:%M:%S"), "blind", f"{time.time()-t0:.0f}s", flush=True)
    if a.mode in ("trunc", "both"):
        fold, start = assignment(raw)
        hfold = np.array([fold.get(int(h), -1) for h in hh])
        hstart = np.array([start.get(int(h), 0) for h in hh])
        q1 = (m <= 3) & (hfold >= 0)
        pos = np.flatnonzero(q1)
        pred = np.zeros((len(pos), 4), dtype="float32")
        for k in range(3):
            held = hfold == k
            t0 = time.time()
            idx = np.flatnonzero(q1 & held)
            pred[np.searchsorted(pos, idx)] = run(raw, feats, ~(held & (m < hstart)), q1 & held, OUT / f"trunc_model_{k}", spec)
            print(time.strftime("%H:%M:%S"), "trunc fold", k, f"{time.time()-t0:.0f}s", flush=True)
        np.savez(OUT / "trunc_q1.npz", pos=pos, pred=pred, start=hstart[pos])


if __name__ == "__main__":
    main()
