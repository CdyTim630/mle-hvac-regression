"""v20: October cooling and fan with the neural-net ENSEMBLE (forward-September evidence), on top of v20_t_october.py.

Forward September (fit January-August, predict September; all 200 households):
  cooling : submitted recipe = where(tree hurdle median > 0, 0.9 tree + 0.1 ONE net, 0)            MAE 2.6362
            with the mean of the nets at weight w: 0.3 -> 2.604, 0.4 -> 2.595 (households better 138, worse 45)
            (the hurdle's own round counts are not the problem: v20_cool_rounds_scan.py is flat)
  fan     : S11                                                                                    MAE 3.1693
            rows where cooling is predicted and the S11 value is not one of its atoms 0 / 5 / 30 (27% of rows):
            0.6 S11 + 0.4 mean of the nets -> 3.1396 (households better 128, worse 53); every other row type is WORSE
            with the nets and stays untouched.
The heating column is never touched (the nets are worse than the hurdle on every winter fold, also as an ensemble).

  --what eval  : both recipes in forward September with the nets given
  --what build : October rows of --base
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

NN = ROOT / "experiments/results/optimization_v16/nn"
COOL = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
SPECIAL = (7, 13, 15, 35, 61, 133, 137, 184)          # households whose fan carries a household-specific rule: left alone
q4c = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4   # noqa: E731
q4f = lambda v: np.round(np.clip(v, 0, 30) * 4) / 4   # noqa: E731


def atoms(f):
    return (f == 0) | (np.abs(f - 5) < 0.01) | (f >= 29.99)


def evaluate(a):
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    D = ROOT / "experiments/results/optimization_v17/fan/fsep"
    pos = np.load(D / "pos.npy")
    z = np.load(D / "cool.npz")
    lv = json.loads((COOL / "spec.json").read_text())["levels"]
    tree = mixture_median(z["pc"], z["qc"], lv)
    hh = train.household_id.to_numpy()[pos]
    nets = [np.load(NN / f"fsep_{c}.npz")["pred"] for c in a.nets]
    # cooling
    y = train.cooling_energy.to_numpy(float)[pos]
    ok = np.isfinite(y)
    mc = np.mean([n[:, 1] for n in nets], axis=0)
    cur = np.where(tree > 0, q4c(0.9 * tree + 0.1 * np.load(NN / "fsep_base.npz")["pred"][:, 1]), 0)
    new = np.where(tree > 0, q4c((1 - a.wc) * tree + a.wc * mc), 0)
    d = pd.Series((np.abs(y - new) - np.abs(y - cur))[ok]).groupby(hh[ok]).mean()
    print(f"cooling, {len(nets)} nets, w = {a.wc}: {np.abs(y - cur)[ok].mean():.4f} -> {np.abs(y - new)[ok].mean():.4f}; households better {int((d < 0).sum())} worse {int((d > 0).sum())}; mean delta {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})")
    # fan
    s = np.load(ROOT / "experiments/results/optimization_v19/fsep.npz")
    assert (s["pos"] == pos).all()
    y = train.fan_energy.to_numpy(float)[pos]
    ok = np.isfinite(y)
    mf = np.mean([n[:, 3] for c, n in zip(a.nets, nets) if c != "base"], axis=0)
    cur = s["s11"]
    rows = (tree > 0) & ~atoms(cur)
    new = np.where(rows, q4f((1 - a.wf) * cur + a.wf * mf), cur)
    d = pd.Series((np.abs(y - new) - np.abs(y - cur))[ok]).groupby(hh[ok]).mean()
    print(f"fan, {sum(c != 'base' for c in a.nets)} nets, w = {a.wf}, rows changed {rows.mean():.3f}: {np.abs(y - cur)[ok].mean():.4f} -> {np.abs(y - new)[ok].mean():.4f}; households better {int((d < 0).sum())} worse {int((d > 0).sum())}; mean delta {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f})")


def build(a):
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    sub = pd.read_csv(a.base)
    ids = test.id.to_numpy()
    assert (sub.id.to_numpy() == ids).all()
    octo = (test.timestamp.dt.month == 10).to_numpy()
    tree, raw = np.load(COOL / "predictions.npy"), np.load(COOL / "C_cosonly_ensemble_raw.npy")
    old_c = sub.cooling_energy.to_numpy(float)
    assert np.abs(old_c - np.where(tree > 0, q4c(raw), 0)).max() < 1e-9, "the base file does not carry the submitted cooling recipe"
    nets = {}
    for c in a.nets:
        if c == "base":
            continue
        z = np.load(NN / f"test_{c}.npz")
        assert (z["ids"] == ids).all()
        nets[c] = z["pred"]
    cool_nets = [n[:, 1].astype(float) for n in nets.values()]
    if "base" in a.nets:
        cool_nets.append((raw - 0.9 * tree) / 0.1)                              # the submitted single net, recovered from the saved 0.9 / 0.1 blend
    mc = np.mean(cool_nets, axis=0)
    new_c = old_c.copy()
    new_c[octo] = np.where(tree > 0, q4c((1 - a.wc) * tree + a.wc * mc), 0)[octo]
    old_f = sub.fan_energy.to_numpy(float)
    mf = np.mean([n[:, 3].astype(float) for n in nets.values()], axis=0)
    rows = octo & (tree > 0) & ~atoms(old_f) & (sub.heating_energy.to_numpy(float) == 0) & ~np.isin(test.household_id.to_numpy(), SPECIAL)
    new_f = old_f.copy()
    new_f[rows] = q4f((1 - a.wf) * old_f + a.wf * mf)[rows]
    out = sub.copy()
    if "C" in a.columns:
        out["cooling_energy"] = new_c
    if "F" in a.columns:
        out["fan_energy"] = new_f
    assert (out.indoor_temperature.to_numpy() == sub.indoor_temperature.to_numpy()).all() and (out.heating_energy.to_numpy() == sub.heating_energy.to_numpy()).all()
    assert np.isfinite(out[["cooling_energy", "fan_energy"]].to_numpy()).all() and out.fan_energy.between(0, 30).all() and out.cooling_energy.between(0, 60).all()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    N = len(sub)
    rep = {"base": str(a.base), "nets": a.nets, "wc": a.wc, "wf": a.wf, "columns": a.columns,
           "cooling_rows_changed": int((out.cooling_energy.to_numpy() != old_c).sum()), "cooling_moved_score_units": float(0.2 * np.abs(out.cooling_energy.to_numpy() - old_c).sum() / N),
           "cooling_october_mean": [float(old_c[octo].mean()), float(out.cooling_energy.to_numpy()[octo].mean())],
           "fan_rows_changed": int((out.fan_energy.to_numpy() != old_f).sum()), "fan_moved_score_units": float(0.2 * np.abs(out.fan_energy.to_numpy() - old_f).sum() / N),
           "fan_mean_on_changed_rows": [float(old_f[rows].mean()), float(new_f[rows].mean())] if rows.any() else None}
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["eval", "build"], required=True)
    ap.add_argument("--nets", nargs="+", default=["base", "base_s11", "base_s12", "base_s13", "w512", "w512_s11", "w512_s12", "w512_nosin", "w512_nosin_s11", "w512_nosin_s12"])
    ap.add_argument("--wc", type=float, default=0.35)
    ap.add_argument("--wf", type=float, default=0.4)
    ap.add_argument("--columns", default="CF")
    ap.add_argument("--base", default=str(ROOT / "optimized/v18/submission_v18a_F_timer_floor.csv"))
    ap.add_argument("--out", default=str(ROOT / "optimized/v20/submission_v20b_CF_october.csv"))
    a = ap.parse_args()
    {"eval": evaluate, "build": build}[a.what](a)
