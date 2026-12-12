"""v17: how many rounds does the four-state fan classifier want on a winter fold?

Uses the fold components of v17_fan_fold.py (legacy hurdle, interior quantiles, cooling marginal) and refits only the
classifier with up to 6 x the frozen 432 rounds.  --what fit (LightGBM) then --what eval (NumPy): S10 and S11 with the
activity-proportional weight (c = 0.75) at every scale.
Output: results/optimization_v17/fan/{sim}/clf_long.npy, clf_long_eval.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.v17_fan_fold import HALF, OUT, hidden_mask  # noqa: E402

SCALES = (1, 2, 3, 4, 5, 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["fit", "eval"], required=True)
    ap.add_argument("--sims", nargs="+", default=["gap", "s3"])
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    y_all = train.fan_energy.to_numpy(float)
    if a.what == "fit":
        import lightgbm as lgb
        from experiments.hurdle import load_features
        xtr = load_features("train", "thermal")
        xtr["half_hour_slot"] = train.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
        contract = json.loads((HALF / "classifier.json").read_text())["contract"]
        names = lgb.Booster(model_file=str(HALF / "classifier.txt")).feature_name()
        X = xtr.loc[:, names]
        cls = np.where(y_all == 0, 0, np.where(y_all == 5, 1, np.where(y_all == 30, 3, 2))).astype(np.int32)
        for sim in a.sims:
            hid = hidden_mask(train, sim)
            fitm = np.isfinite(y_all) & ~hid
            t0 = time.time()
            model = lgb.train(dict(contract["parameters"], num_threads=a.threads), lgb.Dataset(X[fitm], cls[fitm], categorical_feature=contract["categorical_features"]),
                              num_boost_round=contract["rounds"] * max(SCALES))
            np.save(OUT / sim / "clf_long.npy", np.stack([model.predict(X[hid], num_iteration=contract["rounds"] * s, num_threads=a.threads) for s in SCALES]))
            print(time.strftime("%H:%M:%S"), sim, f"{time.time()-t0:.0f}s", flush=True)
        return
    from experiments import v10_conditional_confidence as m
    from experiments.v17_fan_fold import free_weight_predict
    parent, math = m.parent, m.math
    pooled, free = parent.legacy_functions()["pooled_median"], free_weight_predict(m)
    proc = lambda v: np.rint(np.clip(v, 0, 30) * 4) / 4  # noqa: E731
    for sim in a.sims:
        D = OUT / sim
        pos = np.load(D / "pos.npy")
        hid = np.zeros(len(train), dtype=bool)
        hid[pos] = True
        y = y_all[pos]
        ok = np.isfinite(y)
        cov = parent.COVARIATES
        fitf = train.loc[~hid, cov + parent.TARGETS]
        fitf = fitf.loc[np.isfinite(fitf[parent.TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
        tables = math.fit_tables(fitf.household_id.to_numpy(), parent.contexts(fitf[cov]), *[fitf[t].to_numpy() for t in parent.TARGETS])
        ctx = train.loc[hid, cov].reset_index(drop=True)
        _, n, w = m.support_weights(fitf, ctx)
        base, cool = np.load(D / "base.npz"), np.load(D / "cool.npz")
        q = np.load(D / "q.npy")[json.loads((D / "q_scales.json").read_text()).index(1)]
        z = np.load(ROOT / "experiments/results/optimization_v16/heat/partial_lead_r2.npz")
        heat = (z[f"{sim}_prob"], z[f"{sim}_q"])
        pact = 1 - (1 - heat[0]) * (1 - cool["pc"])
        P = np.load(D / "clf_long.npy")
        rows = []
        for i, sc in enumerate(SCALES):
            p = P[i] / P[i].sum(axis=1, keepdims=True)
            fan = {"bp": base["bp"], "bq": base["bq"], "p": p, "q": q}
            s10 = proc(pooled(*[fan[k] for k in ["bp", "bq", "p", "q"]]))
            s11 = proc(free(ctx, {"cooling": (cool["pc"], cool["qc"]), "heating": heat}, fan, tables, np.minimum(2 * w * 0.75 * pact, 0.98)))
            rows.append({"sim": sim, "clf_x": sc, "S10": float(np.abs(y - s10)[ok].mean()), "S11_active0.75": float(np.abs(y - s11)[ok].mean())})
        print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
        (D / "clf_long_eval.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
