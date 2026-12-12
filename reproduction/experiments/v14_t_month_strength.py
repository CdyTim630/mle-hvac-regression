"""v14: month-specific strength of the indoor-temperature season-shift correction (households without Q1 labels).

Evidence that the needed correction follows the phase of the season rather than the weather of the day:
  * October: the correction learned from hidden January-March rows hurts (v13: removing it, -0.0028);
  * October, heating-season days only (heat setpoint - 24 h mean outdoor >= 10 F), corrector trained with
    hidden April-May rows: Public +0.0026 although the spring simulation predicted a gain.  Spring is not
    an analogue of autumn: after the summer the building is still warm, after the winter it is cold.
So November, between October (strength 0) and December, may need less than the full winter correction.

  T = floor( 0.75 tree + 0.25 NN + s_month * g_blend )  for no-Q1 households in November / December,
  g_blend = stage-2 correction of experiments/v14_t_blend_stack.py, floor = heat setpoint - 1 F.
With --nov 1 --dec 1 the script reproduces the base file exactly (checked by assertion).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
O = ROOT / "experiments/results/optimization_v13/shift_stack"; NN = ROOT / "experiments/results/optimization_v14/nn_blind"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--nov", type=float, default=1.0); ap.add_argument("--dec", type=float, default=1.0); ap.add_argument("--margin", type=float, default=1.0)
    a = ap.parse_args()
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    b = pd.read_csv(a.base, dtype=str); assert (b.id.astype(int).to_numpy() == test.id.to_numpy()).all()
    old = b.indoor_temperature.astype(float).to_numpy()
    blend = 0.75 * np.load(O / "T_tree_ensemble_test.npy") + 0.25 * np.load(O / "T_nn_test.npy")
    g = np.load(NN / "g_blend_test.npy"); hq = np.load(O / "has_q1_test.npy"); tm = test.timestamp.dt.month.to_numpy(); hsp = test.Indoor_HeatSetpoint.to_numpy(float)
    fl = lambda p: np.where(np.isnan(hsp), p, np.maximum(p, hsp - a.margin))
    sel = ~hq & (tm >= 11)
    assert np.abs(fl(blend + g) - old)[sel].max() < 1e-9, "base file does not carry the v14 corrector on the selected rows"
    s = np.where(tm == 11, a.nov, a.dec)
    new = np.where(sel, fl(blend + s * g), old)
    b["indoor_temperature"] = [repr(float(v)) for v in new]; b.to_csv(a.out, index=False)
    print(json.dumps({"nov": a.nov, "dec": a.dec, "rows_changed": int((np.abs(new - old) > 1e-9).sum()), "mean_abs_change_all_rows": float(np.abs(new - old).mean()),
                      "mean_g_nov": float(g[sel & (tm == 11)].mean()), "mean_g_dec": float(g[sel & (tm == 12)].mean()), "mean_abs_g_nov": float(np.abs(g[sel & (tm == 11)]).mean())}))


if __name__ == "__main__":
    main()
