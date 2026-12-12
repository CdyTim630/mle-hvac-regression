"""v16: assemble a submission from columns of several candidate files (the four target columns are scored separately,
so column-wise changes add up exactly).

  --base   file providing every column that is not replaced
  --t      file providing indoor_temperature        (optional)
  --hf     file providing heating_energy, fan_energy (optional)
  --fan-zero-rule  apply v16_fan_no_ac_z.py afterwards (households 61 and 137: fan 0 where the submitted cooling is 0)
The ids of all files must be identical; the script prints which columns differ from the base and by how much.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"]
W = {"indoor_temperature": 0.4, "cooling_energy": 0.2, "heating_energy": 0.2, "fan_energy": 0.2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "optimized/v15/submission_v15b_HF_oct_climate_s035.csv"))
    ap.add_argument("--t", default="")
    ap.add_argument("--hf", default="")
    ap.add_argument("--fan-zero-rule", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    b = pd.read_csv(a.base, dtype=str)
    out = b.copy()
    used = {"base": a.base}
    if a.t:
        t = pd.read_csv(a.t, dtype=str)
        assert (t.id == b.id).all()
        out["indoor_temperature"] = t.indoor_temperature
        used["indoor_temperature"] = a.t
    if a.hf:
        h = pd.read_csv(a.hf, dtype=str)
        assert (h.id == b.id).all()
        out["heating_energy"], out["fan_energy"] = h.heating_energy, h.fan_energy
        used["heating_energy, fan_energy"] = a.hf
    tmp = Path(a.out)
    out.to_csv(tmp, index=False)
    if a.fan_zero_rule:
        subprocess.run([sys.executable, str(ROOT / "experiments/v16_fan_no_ac_z.py"), "--base", str(tmp), "--out", str(tmp), "--also-thin"], check=True, stdout=subprocess.DEVNULL)
        used["fan rule"] = "v16_fan_no_ac_z.py --also-thin"
        out = pd.read_csv(tmp, dtype=str)
    assert list(out.columns) == list(b.columns) and len(out) == len(b) and not out.isna().any().any()
    rep = {"sources": used, "moved_score_units_vs_base": {c: float(W[c] * np.abs(out[c].astype(float) - b[c].astype(float)).mean()) for c in COLS},
           "rows_changed_vs_base": {c: int((out[c].astype(float) != b[c].astype(float)).sum()) for c in COLS}}
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
