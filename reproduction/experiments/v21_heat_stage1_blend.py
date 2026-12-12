"""v21: heating stage 1 = tree hurdle (lead + r2) averaged with the neural hurdle, written in the format of the
lead-aware stage-1 files so that the rest of the chain runs unchanged with --stage1-tag _r2n:

    logit      = (1 - wp) * logit(p_tree) + wp * mean over seeds of the neural logit            (wp .3)
    quantiles  = (1 - wq) * q_tree        + wq * mean over seeds of the neural quantiles        (wq .4)

Partial-winter folds (households with winter labels; v21_nn_hurdle_eval.py), 3 nets, wp .3 / wq .4:
    gap 1.8767 -> 1.8695 (-0.4%, households 15 better / 6 worse),  s3 2.2316 -> 2.2104 (-0.95%, 30 / 10)

Files written to results/optimization_v16/heat/ (tree side: the _r2 files; neural side: optimization_v21/nn_hurdle):
    blind_lead_r2n.npz, trunc_all_lead_hsp_r2n.npz, sep_lead_r2n.npz   simulations for the recalibration of the households
                                                                     without winter labels (v16_heat_recal_lead.py)
    test_lead_r2n.npz                                                 test set
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "experiments/results/optimization_v16/heat"
NN = ROOT / "experiments/results/optimization_v21/nn_hurdle"
lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
sg = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
FILES = {"blind": ("blind_lead{}.npz", "blind"), "trunc": ("trunc_all_lead_hsp{}.npz", "trunc"), "sep": ("sep_lead{}.npz", "fsep"), "test": ("test_lead{}.npz", "test")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["blind", "trunc", "sep", "test"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--test-seeds", nargs="+", type=int, default=None, help="seeds of the test nets (default: --seeds)")
    ap.add_argument("--wp", type=float, default=0.3)
    ap.add_argument("--wq", type=float, default=0.4)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--src-tag", default="_r2")
    ap.add_argument("--tag", default="_r2n")
    a = ap.parse_args()
    for part in a.parts:
        pattern, sim = FILES[part]
        z = dict(np.load(HEAT / pattern.format(a.src_tag)))
        key = "ids" if part == "test" else "pos"
        seeds = (a.test_seeds or a.seeds) if part == "test" else a.seeds
        Z, Q = [], []
        for s in seeds:
            n = np.load(NN / f"{sim}_w{a.width}_s{s}.npz")
            assert (n[key] == z[key]).all(), f"{part}: rows of the neural hurdle differ from the tree hurdle"
            Z.append(n["heat_logit"].astype(float))
            Q.append(n["heat_q"].astype(float))
        p_old = z["prob"].copy()
        z["prob"] = sg((1 - a.wp) * lg(z["prob"]) + a.wp * np.mean(Z, axis=0))
        z["q"] = (1 - a.wq) * z["q"] + a.wq * np.mean(Q, axis=0)
        np.savez(HEAT / pattern.format(a.tag), **z)
        print(f"{part}: {len(seeds)} nets, rows {len(p_old)}, mean p {p_old.mean():.4f} -> {z['prob'].mean():.4f}, mean |dp| {np.abs(z['prob'] - p_old).mean():.4f}, corr(logit tree, logit net) {np.corrcoef(lg(p_old), np.mean(Z, axis=0))[0, 1]:.3f}")


if __name__ == "__main__":
    main()
