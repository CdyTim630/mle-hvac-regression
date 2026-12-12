"""Build a single-target swap of the current best submission (S11).

new[target] = (1-w) * S11[target] + w * candidate, then the usual post-processing
(energy: clip to [0, cap] and round to the 0.25 grid; indoor temperature: no change).
All other columns are copied byte-for-byte from the base CSV text.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAPS = {"cooling_energy": 60.0, "heating_energy": 60.0, "fan_energy": 30.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "submission_final.csv"))
    ap.add_argument("--target", required=True)
    ap.add_argument("--pred", required=True, help="npy aligned with test.pkl row order")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--weight", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base_text = pd.read_csv(a.base, dtype=str)
    base = pd.read_csv(a.base)
    ids = np.load(a.ids)
    pred = np.load(a.pred).astype(float)
    assert (base.id.to_numpy() == ids).all(), "row order mismatch"
    assert np.isfinite(pred).all() and len(pred) == len(base)
    new = (1 - a.weight) * base[a.target].to_numpy() + a.weight * pred
    if a.target in CAPS:
        new = np.round(np.clip(new, 0, CAPS[a.target]) * 4) / 4
        text = pd.Series(new).map(lambda v: f"{v:g}")
    else:
        text = pd.Series(new).map(repr)
    out = base_text.copy()
    out[a.target] = text.to_numpy()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    chk = pd.read_csv(a.out)
    assert (chk.id.to_numpy() == ids).all() and chk.shape == base.shape
    assert np.isfinite(chk.drop(columns="id").to_numpy()).all()
    assert (chk[["cooling_energy", "heating_energy", "fan_energy"]] >= 0).all().all()
    for c in base.columns:
        if c not in ("id", a.target):
            assert (out[c] == base_text[c]).all()
    diff = chk[a.target].to_numpy() - base[a.target].to_numpy()
    sha = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    print(f"wrote {a.out}  target={a.target} w={a.weight}  changed rows={int((np.abs(diff)>1e-12).sum())}"
          f"  mean|diff|={np.abs(diff).mean():.5f}  base mean={base[a.target].mean():.4f}"
          f"  new mean={chk[a.target].mean():.4f}  sha256={sha[:16]}")


if __name__ == "__main__":
    main()
