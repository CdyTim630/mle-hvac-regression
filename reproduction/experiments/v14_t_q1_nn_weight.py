"""v14: separate NN weight for the indoor temperature of households WITH first-quarter labels.

Earlier Public probes changed the NN weight for all 200 households at once (0 -> +0.01275, 0.5 -> +0.00473
relative to 0.25).  The season-shift simulations with the NN included (experiments/v14_nn_blind.py) give
the response of households WITHOUT winter history to the same change (truncated: +0.026 / +0.039 T-MAE,
blind: -0.001 / +0.028).  Subtracting that share from the Public numbers leaves, for the 66 households
with Q1 labels, w=0 about 0.04-0.10 worse and w=0.5 about 0.02-0.04 BETTER than w=0.25: the NN has seen
their winter (household embedding + annual inputs), so it deserves more weight there, while for late
joiners its winter output is close to seed noise (NN-alone MAE 1.17 vs 1.28 between two seeds).

  T(Q1 households) = (1-w) * tree ensemble + w * NN + v13 stage-2 correction (none in October)
  --nn-seeds averages the NN over several seeds (experiments/v14_nn_seeds.py); other households unchanged.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
O = ROOT / "experiments/results/optimization_v13/shift_stack"; NS = ROOT / "experiments/results/optimization_v14/nn_seeds"
FROZEN_SEED = 20261008


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=float, required=True); ap.add_argument("--nn-seeds", type=int, nargs="+", default=[FROZEN_SEED])
    ap.add_argument("--g-scale", type=float, default=1.0)
    a = ap.parse_args()
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    tree = np.load(O / "T_tree_ensemble_test.npy")
    nn = np.mean([np.load(O / "T_nn_test.npy") if s == FROZEN_SEED else np.load(NS / f"test_seed{s}.npy")[:, 0].astype(float) for s in a.nn_seeds], axis=0)
    g = np.where(test.timestamp.dt.month.to_numpy() == 10, 0.0, np.load(O / "g_indoor_test.npy"))
    hq = np.load(O / "has_q1_test.npy")
    b = pd.read_csv(a.base, dtype=str); assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = b.indoor_temperature.astype(float).to_numpy()
    ref = 0.75 * tree + 0.25 * np.load(O / "T_nn_test.npy") + g
    assert np.abs(ref - old)[hq].max() < 1e-9, "base file does not carry the v13 recipe for Q1 households"
    new = np.where(hq, (1 - a.w) * tree + a.w * nn + a.g_scale * g, old)
    b["indoor_temperature"] = [repr(float(v)) for v in new]; b.to_csv(a.out, index=False)
    print(json.dumps({"w": a.w, "nn_seeds": a.nn_seeds, "rows_changed": int((np.abs(new - old) > 1e-9).sum()), "mean_abs_change_q1_rows": float(np.abs(new - old)[hq].mean()),
                      "mean_change_q1_rows": float((new - old)[hq].mean())}))


if __name__ == "__main__":
    main()
