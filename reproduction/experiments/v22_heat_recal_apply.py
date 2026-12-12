"""v22: apply SAVED heating recalibration models (stage 2 of v16_heat_recal_lead.py) to another stage-1 test file.

v16_heat_recal_lead.py trains the stage-2 models on the simulations of one stage-1 tag and predicts the test set from the
stage-1 test file of the SAME tag.  This script keeps the trained models and only swaps the test-set stage 1, so that a change
of the test-time averaging (more neural nets in the blend, more tree seeds) can be made without re-drawing stage 2:

    .venv/bin/python experiments/v22_heat_recal_apply.py --design climate --models-tag lead_r2n10 --stage1-tag _r2n30 --out-tag lead_r2n10_on_r2n30
    .venv/bin/python experiments/v22_heat_recal_apply.py --design v13 --models-tag v13design_lead_r2n10 --stage1-tag _r2n30 --out-tag v13design_lead_r2n10_on_r2n30

--check: with --stage1-tag equal to the tag the models were trained with, the saved probability p_recal_{models-tag}_test.npy
must be reproduced (the script stops if it is not).
Input : results/optimization_v16/heat/stage2_recal_{models-tag}_seed{0,1,2}.txt, test_lead{stage1-tag}.npz
Output: results/optimization_v16/heat/p_recal_{out-tag}_test.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.hurdle import load_features, mixture_median  # noqa: E402
from experiments.v13_shift_stack import full_tree_ensemble  # noqa: E402
from experiments.v13_shift_stack_energy import add_logit, frame  # noqa: E402
from experiments.v15_heat_recal_climate import FROZEN, SEEDS, climate_normals, design as climate_design  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

RES = ROOT / "experiments/results/optimization_v16/heat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["climate", "v13"], required=True)
    ap.add_argument("--models-tag", required=True, help="tag of the saved stage-2 models, e.g. lead_r2n10 or v13design_lead_r2n10")
    ap.add_argument("--stage1-tag", required=True, help="suffix of the stage-1 test file to recalibrate, e.g. _r2n30")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--check", action="store_true", help="compare with the saved p_recal_{models-tag}_test.npy instead of writing")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xte = load_features("test", "thermal")
    lv = json.loads((FROZEN / "manifest.json").read_text())["spec"]["levels"]
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    med = lambda p, q: quant(np.maximum(mixture_median(p, q, lv), 0))  # noqa: E731
    z = np.load(RES / f"test_lead{a.stage1_tag}.npz")
    assert (z["ids"] == test.id.to_numpy()).all()
    t_pred = full_tree_ensemble(test, xte, train)
    hh = test.household_id.to_numpy()
    if a.design == "climate":
        D = climate_design(xte, hh, z["prob"], z["q"], med(z["prob"], z["q"]), t_pred, climate_normals(test))
    else:
        D = add_logit(frame(xte, z["prob"], z["q"], med(z["prob"], z["q"]), t_pred))
    D = pd.concat([D.reset_index(drop=True), lead_features(test)[HSP_LEADS].reset_index(drop=True)], axis=1)
    p = np.zeros(len(test))
    for i in range(len(SEEDS)):
        model = lgb.Booster(model_file=str(RES / f"stage2_recal_{a.models_tag}_seed{i}.txt"))
        assert model.feature_name() == list(D.columns), "stage-2 inputs differ from the saved model"
        p += model.predict(D, num_threads=a.threads) / len(SEEDS)
    if a.check:
        ref = np.load(RES / f"p_recal_{a.models_tag}_test.npy")
        d = float(np.abs(ref - p).max())
        print(f"check {a.models_tag} on {a.stage1_tag}: max |difference| to the saved probability {d:.3g}")
        assert d < 1e-9, "the saved probability is not reproduced"
        return
    out = RES / f"p_recal_{a.out_tag or a.models_tag + '_on' + a.stage1_tag}_test.npy"
    np.save(out, p)
    tm = test.timestamp.dt.month.to_numpy()
    print(f"wrote {out.name}: mean p by month " + ", ".join(f"{m}: {p[tm == m].mean():.4f}" for m in (10, 11, 12)))


if __name__ == "__main__":
    main()
