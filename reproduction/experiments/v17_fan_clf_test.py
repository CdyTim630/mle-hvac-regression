"""v17: the four-state fan classifier (half-hour feature) refitted on all training rows with more rounds.

Frozen specification of optimized/half_hour_candidate (multiclass, 4 states 0 / 5 / interior / 30, 432 rounds selected on
September).  One model with 432 x max(scale) rounds; the test set is predicted at every scale.  At scale 1 the saved
S10 probabilities must be reproduced exactly (the script stops otherwise).
Output: results/optimization_v17/fan/test_clf.npz (ids, scales, p[scale, row, 4])
"""
import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import load_features  # noqa: E402

HALF = ROOT / "optimized/half_hour_candidate"
OUT = ROOT / "experiments/results/optimization_v17/fan"
SCALES = (1, 1.5, 2, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--scales", nargs="+", type=float, default=list(SCALES), help="multiples of the frozen 432 rounds; the first must be 1")
    ap.add_argument("--tag", default="", help="output test_clf{tag}.npz (default file = scales 1 / 1.5 / 2 / 3 used by the v17 candidates)")
    a = ap.parse_args()
    scales = tuple(a.scales)
    assert scales[0] == 1
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    contract = json.loads((HALF / "models/classifier.json").read_text())["contract"]
    names = lgb.Booster(model_file=str(HALF / "models/classifier.txt")).feature_name()
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    xtr["half_hour_slot"] = train.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
    xte["half_hour_slot"] = test.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
    y = train.fan_energy.to_numpy(float)
    ok = np.isfinite(y)
    assert int(ok.sum()) == contract["observed_rows"]
    cls = np.where(y == 0, 0, np.where(y == 5, 1, np.where(y == 30, 3, 2))).astype(np.int32)
    assert np.bincount(cls[ok], minlength=4).tolist() == contract["class_counts"]
    t0 = time.time()
    model = lgb.train(dict(contract["parameters"], num_threads=a.threads), lgb.Dataset(xtr.loc[ok, names], cls[ok], categorical_feature=contract["categorical_features"]),
                      num_boost_round=int(round(contract["rounds"] * max(scales))))
    model.save_model(str(OUT / f"test_clf_x{max(scales):g}.txt"))
    p = np.stack([model.predict(xte.loc[:, names], num_iteration=int(round(contract["rounds"] * s)), num_threads=a.threads) for s in scales])
    frozen = np.load(HALF / "probability.npy")
    assert (np.load(HALF / "ids.npy") == test.id.to_numpy()).all()
    diff = float(np.abs(p[0] - frozen).max())
    print(time.strftime("%H:%M:%S"), f"{time.time()-t0:.0f}s", "max |p(x1) - frozen S10 probability| =", diff, flush=True)
    assert diff < 1e-12, "the frozen classifier is not reproduced at 432 rounds"
    np.savez(OUT / f"test_clf{a.tag}.npz", ids=test.id.to_numpy(), scales=np.array(scales), p=p)


if __name__ == "__main__":
    main()
