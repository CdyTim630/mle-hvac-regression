"""v22: test-set heating stage 1 with the TREE hurdle averaged over seeds.

The tree hurdle of the submitted chain (classifier 1000 rounds, positive quantiles x8 rounds, lead features; tag _r2) is ONE
LightGBM fit per quantity.  v21_heat_bag.py --what test refits the same models with other seeds (seed = bagging_seed =
feature_fraction_seed) on the same rows.  This script averages them with the submitted fit, quantity by quantity:

    logit     = mean over seeds of logit(p)          quantiles = mean over seeds of the positive quantiles

and writes the result in the format of the stage-1 test file, so that the rest of the chain runs unchanged:

    .venv/bin/python experiments/v21_heat_bag.py --what test --seeds 11 12 13 14 15
    .venv/bin/python experiments/v22_heat_stage1_treebag.py --seeds 11 12 13 14 15 --tag _r2b
    .venv/bin/python experiments/v21_heat_stage1_blend.py --parts test --src-tag _r2b --test-seeds 1 ... 30 --tag _r2bn30

Input : results/optimization_v16/heat/test_lead_r2.npz, results/optimization_v21/heat_bag_test.npz
Output: results/optimization_v16/heat/test_lead{tag}.npz  (ids, prob, q)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HEAT = ROOT / "experiments/results/optimization_v16/heat"
BAG = ROOT / "experiments/results/optimization_v21"
lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
sg = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, required=True, help="seeds of heat_bag_test.npz to average with the submitted fit")
    ap.add_argument("--src-tag", default="_r2")
    ap.add_argument("--tag", default="_r2b")
    ap.add_argument("--no-frozen", action="store_true", help="leave the submitted fit out of the average")
    ap.add_argument("--bag-files", nargs="+", default=["heat_bag_test.npz"], help="outputs of v21_heat_bag.py --what test (several files when the seeds were fitted in separate runs, --tag)")
    a = ap.parse_args()
    z = dict(np.load(HEAT / f"test_lead{a.src_tag}.npz"))
    fits = {}
    for f in a.bag_files:
        b = np.load(BAG / f)
        assert (b["ids"] == z["ids"]).all()
        for i, s in enumerate(b["seeds"]):
            fits[int(s)] = (b["P"][i], b["Q"][i])
    assert all(np.isfinite(fits[s][0]).all() and np.isfinite(fits[s][1]).all() for s in a.seeds), "a seed was fitted without the classifier or the quantiles"
    L = [lg(fits[s][0]) for s in a.seeds] + ([] if a.no_frozen else [lg(z["prob"])])
    Q = [fits[s][1] for s in a.seeds] + ([] if a.no_frozen else [z["q"]])
    p_old, q_old = z["prob"].copy(), z["q"].copy()
    z["prob"] = sg(np.mean(L, axis=0))
    z["q"] = np.mean(Q, axis=0)
    np.savez(HEAT / f"test_lead{a.tag}.npz", **z)
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    mon = test.timestamp.dt.month.to_numpy()
    spread = np.std(np.clip(L, -8, 8), axis=0, ddof=1)
    print(f"{len(L)} tree fits averaged -> test_lead{a.tag}.npz;  mean p {p_old.mean():.4f} -> {z['prob'].mean():.4f};  mean |d logit| {np.abs(np.clip(lg(z['prob']), -8, 8) - np.clip(lg(p_old), -8, 8)).mean():.3f};  "
          f"mean |d q.5| {np.abs(z['q'][:, -1] - q_old[:, -1]).mean():.3f}")
    print("seed-to-seed sd of the tree logit by month: " + ", ".join(f"{m}: {spread[mon == m].mean():.3f}" for m in (10, 11, 12)))


if __name__ == "__main__":
    main()
