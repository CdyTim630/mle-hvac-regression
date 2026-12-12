"""v21: test-set probabilities of the four-state fan classifier blended with the neural classifier (v21_nn_hurdle.py --fan).

    P = normalise( P_tree^(1-w) * P_net^w ),   P_net = softmax of the seed-averaged fan-state logits

for the rows of --months; every other row keeps the tree probabilities.  The output has the layout of
results/optimization_v17/fan/test_clf.npz (ids, scales, p[scale, row, state]) so that v16_build_candidate.py can use it
through --fan-clf-file; every stored rounds multiple is blended with the same nets.

Forward September (v21_nn_fan_eval.py, 3 nets): S11 3.1693 -> 3.1353 at w .2 (households 139 better / 53 worse);
with the v20 October step on top 3.1396 -> 3.1095.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAN = ROOT / "experiments/results/optimization_v17/fan"
NN = ROOT / "experiments/results/optimization_v21/nn_hurdle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="test_clf.npz")
    ap.add_argument("--out", default="test_clf_nn_oct.npz")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--w", type=float, default=0.2)
    ap.add_argument("--months", nargs="+", type=int, default=[10])
    a = ap.parse_args()
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    z = np.load(FAN / a.src)
    assert (z["ids"] == test.id.to_numpy()).all()
    L = []
    for s in a.seeds:
        n = np.load(NN / f"test_w{a.width}_s{s}_fan.npz")
        assert (n["ids"] == z["ids"]).all()
        L.append(n["fan_logits"].astype(float))
    l = np.mean(L, axis=0)
    pn = np.exp(l - l.max(axis=1, keepdims=True))
    pn /= pn.sum(axis=1, keepdims=True)
    rows = np.isin(test.timestamp.dt.month.to_numpy(), a.months)
    p = z["p"].astype(float).copy()
    for i in range(len(p)):
        old = p[i] / p[i].sum(axis=1, keepdims=True)
        new = np.clip(old, 1e-12, 1) ** (1 - a.w) * np.clip(pn, 1e-12, 1) ** a.w
        new /= new.sum(axis=1, keepdims=True)
        p[i] = np.where(rows[:, None], new, p[i])
        print(f"scale {z['scales'][i]:g}: rows blended {int(rows.sum())}; mean probabilities of the states 0 / 5 / interior / 30 on them: tree {old[rows].mean(axis=0).round(4)}  net {pn[rows].mean(axis=0).round(4)}  blend {new[rows].mean(axis=0).round(4)}; argmax changed {float((old[rows].argmax(1) != new[rows].argmax(1)).mean()):.4f}")
    np.savez(FAN / a.out, ids=z["ids"], scales=z["scales"], p=p)
    print("seed spread of the net (mean abs difference of the state probabilities between two seeds):", float(np.abs(np.exp(L[0] - np.logaddexp.reduce(L[0], axis=1, keepdims=True)) - np.exp(L[1] - np.logaddexp.reduce(L[1], axis=1, keepdims=True)))[rows].mean()) if len(L) > 1 else None)


if __name__ == "__main__":
    main()
