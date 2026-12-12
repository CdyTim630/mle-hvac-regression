"""v16: is the neural component (width 256, 28 epochs, selected on April / September) too small for winter rows?

The frozen NN specification is refitted with a stretched learning-rate schedule (every epoch repeated k times)
and/or a wider / deeper network, in the simulations used elsewhere:

  gap / s2 / s3 : partial-winter simulations of v15_t_partial_winter.py (households that keep part of their winter)
  blind         : fit April-September, predict January-March                      (v14_nn_blind.py)
  trunc         : 3 folds, held households truncated to "joined in month s"; their January-March rows (v14_nn_blind.py)
  fsep          : fit January-August, predict September (forward month, all households)
  fjun          : fit January-June, predict August-September (unseen annual quadrant, 2-3 months ahead)
  q2            : fit January-March + July-September, predict April-June (unseen quadrant, marginals covered)
  cold30        : rows with outdoor temperature < 30F removed from the fit and predicted (extrapolation below the fitted range)
  test          : fit all training rows, predict the test set

Config names: base | e{k} | w{width} | d{depth} | nosin | noann | tonly | lead | s{seed}, joined by "_" (e.g. w512_nosin).
Run in its own process (PyTorch only; never import LightGBM here).
Output: results/optimization_v16/nn/{sim}_{config}.npz (pos or ids, pred[N, 4])
"""
from __future__ import annotations

import argparse
import copy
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

OUT = ROOT / "experiments/results/optimization_v16/nn"
NN_SPEC = ROOT / "optimized/frozen_v4/test/models/neural/spec.json"
PARTIAL = {"gap": (1, (2,)), "s2": (1, (1,)), "s3": (2, (1, 2))}


def variant(spec, name):
    s = copy.deepcopy(spec)
    for part in name.split("_"):
        if part.startswith("e"):                          # e2 = every epoch of the schedule twice
            k = int(part[1:])
            s["learning_rates"] = [lr for lr in spec["learning_rates"] for _ in range(k)]
            s["epochs"] = len(s["learning_rates"])
        elif part.startswith("w"):
            s["architecture"] = dict(s["architecture"], width=int(part[1:]))
        elif part.startswith("d"):
            s["architecture"] = dict(s["architecture"], depth=int(part[1:]))
        elif part in ("nosin", "noann"):                  # drop year_sin (Q4 lies in an unseen sin/cos quadrant) or both annual inputs
            drop = ["year_sin"] if part == "nosin" else ["year_sin", "year_cos"]
            s["features"] = [f for f in s["features"] if f not in drop]
            s["numeric_features"] = [f for f in s["numeric_features"] if f not in drop]
        elif part == "tonly":                             # v21: all of the loss on the indoor temperature (the energy outputs are unused in every blend)
            s["loss_weights"] = [1.0, 0.0, 0.0, 0.0]
        elif part == "lead":                              # v21: future-setpoint features of v16_lead_features.py as inputs (pre-heating / pre-cooling)
            from experiments.v16_lead_features import ALL_LEADS
            s["features"] = s["features"] + ALL_LEADS
            s["numeric_features"] = s["numeric_features"] + ALL_LEADS
        elif part.startswith("s"):                        # s11 = another seed
            s["seed"] = int(part[1:])
        elif part != "base":
            raise ValueError(part)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--configs", nargs="+", default=["base", "e2", "e3", "w512", "w512_e2"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    nfeat = nf.load_features("train")
    use_leads = any("lead" in c.split("_") for c in a.configs)
    if use_leads:
        from experiments.v16_lead_features import lead_features
        nfeat = pd.concat([nfeat, lead_features(train)], axis=1)
    spec = json.loads(NN_SPEC.read_text())
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    hjoin = train.household_id.map(train.groupby("household_id").timestamp.min().dt.month).to_numpy()
    y = train.indoor_temperature.to_numpy(float)

    def run(fit_mask, valid, XV, directory, s):
        return np.asarray(nf.fit_predict(train.loc[fit_mask].reset_index(drop=True), valid, nfeat.loc[fit_mask].reset_index(drop=True), XV, directory, s), dtype=float)

    def rows(mask):
        return train.loc[mask].reset_index(drop=True), nfeat.loc[mask].reset_index(drop=True)

    for sim in a.sims:
        for cfg in a.configs:
            path = OUT / f"{sim}_{cfg}.npz"
            if path.exists():
                continue
            s = variant(spec, cfg)
            t0 = time.time()
            if sim == "test":
                test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
                xte = nf.load_features("test")
                if use_leads:
                    xte = pd.concat([xte, lead_features(test)], axis=1)
                pred = run(np.ones(len(train), dtype=bool), test, xte, OUT / f"model_{sim}_{cfg}", s)
                np.savez(path, ids=test.id.to_numpy(), pred=pred)
                print(time.strftime("%H:%M:%S"), sim, cfg, f"{time.time()-t0:.0f}s", flush=True)
                continue
            if sim == "trunc":
                fold, start = assignment(train)
                hfold = np.array([fold.get(int(h), -1) for h in hh])
                hstart = np.array([start.get(int(h), 0) for h in hh])
                q1 = (m <= 3) & (hfold >= 0)
                pos = np.flatnonzero(q1)
                pred = np.zeros((len(pos), 4))
                for k in range(3):
                    held = hfold == k
                    pm = q1 & held
                    pred[np.searchsorted(pos, np.flatnonzero(pm))] = run(~(held & (m < hstart)), *rows(pm), OUT / f"model_{sim}{k}_{cfg}", s)
            else:
                if sim == "blind":
                    fit, pm = m >= 4, m <= 3
                elif sim == "fsep":
                    fit, pm = m <= 8, m == 9
                elif sim == "q2":                             # fit January-March + July-September, predict April-June: every annual input is inside its seen range, the sin/cos QUADRANT is unseen (as Q4 is for the real fit)
                    fit, pm = np.isin(m, [1, 2, 3, 7, 8, 9]), np.isin(m, [4, 5, 6])
                elif sim == "fjun":                           # fit January-June, predict August-September: an unseen sin/cos quadrant, 2-3 months ahead (as Q4 is for the real fit)
                    fit, pm = m <= 6, np.isin(m, [8, 9])
                elif sim.startswith("cold"):                  # cold30: every row with outdoor < 30F removed from the fit and predicted (v18_cold_holdout.py; December of the test set is far colder than the training range)
                    pm = train.Outdoor_Temperature.to_numpy(float) < float(sim[4:])
                    fit = ~pm
                else:
                    last_join, months = PARTIAL[sim]
                    pm = (hjoin <= last_join) & np.isin(m, months)
                    fit = ~pm
                pos = np.flatnonzero(pm)
                pred = run(fit, *rows(pm), OUT / f"model_{sim}_{cfg}", s)
            np.savez(path, pos=pos, pred=pred)
            ok = ~np.isnan(y[pos])
            print(time.strftime("%H:%M:%S"), sim, cfg, f"{time.time()-t0:.0f}s", "T MAE %.4f" % np.abs(y[pos] - pred[:, 0])[ok].mean(), flush=True)


if __name__ == "__main__":
    main()
