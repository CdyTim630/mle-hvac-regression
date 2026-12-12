"""v21: blend of the neural hurdle (v21_nn_hurdle.py) with the tree hurdle for HEATING, quantity by quantity.

    logit      = (1 - wp) * logit(p_tree) + wp * mean over seeds of the neural logit
    quantiles  = (1 - wq) * q_tree        + wq * mean over seeds of the neural quantiles
    prediction = quarter-rounded mixture median

Tree side: the submitted lead + r2 chain (results/optimization_v16/heat/partial_lead_r2.npz, trunc_all_lead_hsp_r2.npz,
sep_lead_r2.npz).  Reports MAE / log-loss for every (wp, wq), the single-seed spread and per-household wins.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import mixture_median  # noqa: E402

NN = ROOT / "experiments/results/optimization_v21/nn_hurdle"
HEAT = ROOT / "experiments/results/optimization_v16/heat"
LEVELS = [0.1, 0.3, 0.5]
lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7)))  # noqa: E731
sg = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731


def reference(sim):
    if sim in ("gap", "s2", "s3"):
        z = np.load(HEAT / "partial_lead_r2.npz")
        return z[f"{sim}_pos"], z[f"{sim}_prob"], z[f"{sim}_q"]
    z = np.load(HEAT / {"trunc": "trunc_all_lead_hsp_r2.npz", "fsep": "sep_lead_r2.npz", "blind": "blind_lead_r2.npz"}[sim])
    return z["pos"], z["prob"], z["q"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--configs", nargs="+", default=["w512_s1", "w512_s2", "w512_s3"])
    ap.add_argument("--wp", nargs="+", type=float, default=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    ap.add_argument("--wq", nargs="+", type=float, default=[0, 0.2, 0.4, 1.0])
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    y = train.heating_energy.to_numpy(float)
    hh = train.household_id.to_numpy()
    for sim in a.sims:
        pos, p0, q0 = reference(sim)
        Z, Q = [], []
        for c in a.configs:
            path = NN / f"{sim}_{c}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            assert (z["pos"] == pos).all(), "rows differ from the tree hurdle"
            Z.append(z["heat_logit"].astype(float))
            Q.append(z["heat_q"].astype(float))
        yt = y[pos]
        ok = np.isfinite(yt)
        t = yt[ok] > 0

        def score(prob, q):
            pred = quant(mixture_median(prob, q, LEVELS))
            p = np.clip(prob[ok], 1e-6, 1 - 1e-6)
            return float(np.abs(yt - pred)[ok].mean()), float(-(t * np.log(p) + (~t) * np.log(1 - p)).mean()), pred

        base = score(p0, q0)
        print(f"\n== {sim}: rows {int(ok.sum())}, heating rate {t.mean():.3f}; tree hurdle MAE {base[0]:.4f} logloss {base[1]:.4f}; nets {len(Z)}")
        print("   single nets (alone):", [tuple(round(v, 4) for v in score(sg(z), q)[:2]) for z, q in zip(Z, Q)])
        for k in sorted({1, 2, 3, 5, len(Z)} & set(range(1, len(Z) + 1))):
            zm, qm = np.mean(Z[:k], axis=0), np.mean(Q[:k], axis=0)
            tab = pd.DataFrame(index=[f"wp {w}" for w in a.wp], columns=[f"wq {w}" for w in a.wq], dtype=float)
            ll = {}
            for wp in a.wp:
                pr = sg((1 - wp) * lg(p0) + wp * zm)
                for wq in a.wq:
                    r = score(pr, (1 - wq) * q0 + wq * qm)
                    tab.loc[f"wp {wp}", f"wq {wq}"] = r[0]
                    ll[wp] = r[1]
            print(f"-- mean of {k} nets: MAE"); print(tab.round(4).to_string())
            print("   logloss by wp:", {w: round(v, 4) for w, v in ll.items()})
        zm, qm = np.mean(Z, axis=0), np.mean(Q, axis=0)
        for wp, wq in ((0.3, 0.0), (0.3, 0.2), (0.3, 0.4), (0.5, 0.4)):
            pred = score(sg((1 - wp) * lg(p0) + wp * zm), (1 - wq) * q0 + wq * qm)[2]
            d = pd.DataFrame({"hh": hh[pos][ok], "d": (np.abs(yt - pred) - np.abs(yt - base[2]))[ok]}).groupby("hh").d.mean()
            print(f"   wp {wp} wq {wq}: households better {int((d < 0).sum())} / worse {int((d > 0).sum())}; mean {d.mean():+.4f}; t {d.mean() / (d.std() / np.sqrt(len(d))):+.1f}")


if __name__ == "__main__":
    main()
