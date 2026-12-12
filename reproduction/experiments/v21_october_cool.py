"""v21: October cooling with the cooling HURDLE itself averaged with the neural hurdle (v21_nn_hurdle.py).

October recipe since v20b:   where(tree hurdle median > 0, 0.65 tree median + 0.35 mean of 10 L1 nets, 0)
The tree hurdle (probability + positive quantiles .1 / .3 / .5) is one LightGBM model.  The multi-task neural hurdle
predicts the same quantities, so they are averaged quantity by quantity before the mixture median:

    logit     = (1 - wp) * logit(p_tree) + wp * mean over seeds of the neural cooling logit        (wp .2)
    quantiles = (1 - wq) * q_tree        + wq * mean over seeds of the neural cooling quantiles    (wq .6)

and the rest of the recipe is unchanged.  Forward September (fit January-August, 3 nets):
    hurdle alone 2.6552 (tree) / 2.6710 (neural) -> blend 2.5716;   October recipe 2.5966 -> 2.5422 (-2.1%)

  --what eval   forward-September table (nets: fsep_{config}.npz of v21_nn_hurdle.py)
  --what build  October rows of --base (must carry the v20b recipe), test nets test_{config}.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median  # noqa: E402

NN16 = ROOT / "experiments/results/optimization_v16/nn"
NNH = ROOT / "experiments/results/optimization_v21/nn_hurdle"
COOL = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
L1 = ["base_s11", "base_s12", "base_s13", "w512", "w512_s11", "w512_s12", "w512_nosin", "w512_nosin_s11", "w512_nosin_s12"]   # + the submitted base net
LV = [0.1, 0.3, 0.5]
WC = 0.35
q4 = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
sg = lambda t: 1 / (1 + np.exp(-t))  # noqa: E731


def blended(p, q, zn, qn, wp, wq):
    return mixture_median(sg((1 - wp) * lg(p) + wp * zn), (1 - wq) * q + wq * qn, LV)


def recipe(tree, mc):
    return np.where(tree > 0, q4((1 - WC) * tree + WC * mc), 0)


def nets(sim, configs, key, ref):
    Z, Q = [], []
    for c in configs:
        n = np.load(NNH / f"{sim}_{c}.npz")
        assert (n[key] == ref).all()
        Z.append(n["cool_logit"].astype(float))
        Q.append(n["cool_q"].astype(float))
    return np.mean(Z, axis=0), np.mean(Q, axis=0)


def evaluate(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    D = ROOT / "experiments/results/optimization_v17/fan/fsep"
    pos = np.load(D / "pos.npy")
    z = np.load(D / "cool.npz")
    y = train.cooling_energy.to_numpy(float)[pos]
    ok = np.isfinite(y)
    hh = train.household_id.to_numpy()[pos]
    mc = np.mean([np.load(NN16 / f"fsep_{c}.npz")["pred"][:, 1] for c in ["base"] + L1], axis=0)
    zn, qn = nets("fsep", a.configs, "pos", pos)
    mae = lambda v: float(np.abs(y - v)[ok].mean())  # noqa: E731
    tree0 = mixture_median(z["pc"], z["qc"], LV)
    cur = recipe(tree0, mc)
    print(f"{len(a.configs)} nets: hurdle alone tree {mae(q4(tree0)):.4f} / neural {mae(q4(blended(z['pc'], z['qc'], zn, qn, 1, 1))):.4f};  October recipe {mae(cur):.4f}")
    for wp in (0, 0.1, 0.2, 0.3, 0.4):
        print(f"  wp {wp}: recipe by wq", {wq: round(mae(recipe(blended(z["pc"], z["qc"], zn, qn, wp, wq), mc)), 4) for wq in (0, 0.2, 0.4, 0.6, 0.8)})
    new = recipe(blended(z["pc"], z["qc"], zn, qn, a.wp, a.wq), mc)
    d = pd.Series((np.abs(y - new) - np.abs(y - cur))[ok]).groupby(hh[ok]).mean()
    print(f"wp {a.wp} wq {a.wq}: {mae(cur):.4f} -> {mae(new):.4f}; households better {int((d < 0).sum())} / worse {int((d > 0).sum())}; t {d.mean() / (d.std() / np.sqrt(len(d))):+.1f}; "
          f"rows with cooling predicted {float((cur > 0).mean()):.3f} -> {float((new > 0).mean()):.3f} (true {float((y[ok] > 0).mean()):.3f})")


def build(a):
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    sub = pd.read_csv(a.base)
    ids = test.id.to_numpy()
    assert (sub.id.to_numpy() == ids).all()
    octo = (test.timestamp.dt.month == 10).to_numpy()
    p, q, raw = np.load(COOL / "probability.npy"), np.load(COOL / "quantiles.npy"), np.load(COOL / "C_cosonly_ensemble_raw.npy")
    tree0 = mixture_median(p, q, LV)
    l1 = [(raw - 0.9 * tree0) / 0.1]                                        # the submitted single net, recovered from the saved 0.9 / 0.1 blend
    for c in L1:
        n = np.load(NN16 / f"test_{c}.npz")
        assert (n["ids"] == ids).all()
        l1.append(n["pred"][:, 1].astype(float))
    mc = np.mean(l1, axis=0)
    old = sub.cooling_energy.to_numpy(float)
    assert np.abs(old - recipe(tree0, mc))[octo].max() < 1e-9, "the base file does not carry the v20b October cooling recipe"
    zn, qn = nets("test", a.configs, "ids", ids)
    new = old.copy()
    new[octo] = recipe(blended(p, q, zn, qn, a.wp, a.wq), mc)[octo]
    out = sub.copy()
    out["cooling_energy"] = new
    assert np.isfinite(new).all() and (new >= 0).all() and (new <= 60).all()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    hid = test.household_id.to_numpy()
    sh = pd.Series((new - old)[octo]).groupby(hid[octo]).mean()
    rep = {"base": str(a.base), "configs": a.configs, "wp": a.wp, "wq": a.wq, "rows_changed": int((new != old).sum()), "moved_score_units": float(0.2 * np.abs(new - old).sum() / len(sub)),
           "october_mean": [float(old[octo].mean()), float(new[octo].mean())], "october_on_share": [float((old[octo] > 0).mean()), float((new[octo] > 0).mean())],
           "household_mean_shift_quantiles": {str(k): float(sh.quantile(k)) for k in (0, 0.05, 0.5, 0.95, 1)}}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["eval", "build"], required=True)
    ap.add_argument("--configs", nargs="+", default=["w512_s1_fan", "w512_s2_fan", "w512_s3_fan"])
    ap.add_argument("--wp", type=float, default=0.2)
    ap.add_argument("--wq", type=float, default=0.6)
    ap.add_argument("--base", default=str(ROOT / "optimized/v21/submission_v21b_F_october_clf_nn.csv"))
    ap.add_argument("--out", default=str(ROOT / "optimized/v21/submission_v21c_C_october_nn_hurdle.csv"))
    a = ap.parse_args()
    {"eval": evaluate, "build": build}[a.what](a)
