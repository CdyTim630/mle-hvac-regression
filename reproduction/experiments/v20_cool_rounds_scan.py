"""v20: are the cooling hurdle's round counts too small?  (forward folds)

The cooling hurdle (cos-only thermal features) has classifier 998 and positive-quantile rounds 776 / 999 / 999 - the
quantile selection ran into its 1000-round cap on the September fold.  In forward September three quarters of the
cooling error come from the AMOUNT given cooling (MAE 2.655; with the true amount on the predicted-on rows 0.648; with
the true occurrence and the predicted median 1.796), the same situation in which the heating quantiles gained from
8x more rounds on the winter folds (v16).

Forward folds (all households, the October-like direction): fit months <= M, predict month M + 1
    fsep: M = 8 (the fold of v13_forward_sep.py)      faug: M = 7      fjul: M = 6
Every model is trained once with the largest round count and the hidden month is predicted at several iteration counts.
Output: results/optimization_v20/cool_rounds_{sim}.npz (pos, P [clf rounds x rows], Q [q rounds x rows x levels]) and
cool_rounds_scan.json
"""
from __future__ import annotations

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
from experiments.hurdle import load_features, mixture_median  # noqa: E402

COOL = ROOT / "experiments/results/optimization_v13/components/cooling_energy__hurdle_thermal__cosonly"
RES = ROOT / "experiments/results/optimization_v20"
SIMS = {"fsep": 8, "faug": 7, "fjul": 6}
CLF_ROUNDS = (500, 1000, 2000, 3000)
Q_ROUNDS = (500, 1000, 2000, 4000, 8000)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["fsep"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--extra", nargs="*", default=[], help="extra feature groups: csp_lead")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    xtr = load_features("train", "thermal")
    spec = json.loads((COOL / "spec.json").read_text())
    cats, levels = spec["categorical_features"], spec["levels"]
    params = dict(spec["parameters"], num_threads=a.threads)
    X = xtr.loc[:, spec["features"]]
    if "csp_lead" in a.extra:
        from experiments.v16_lead_features import CSP_LEADS, lead_features
        X = pd.concat([X, lead_features(train)[CSP_LEADS]], axis=1)
    y = train.cooling_energy.to_numpy(float)
    ok = np.isfinite(y)
    mon = train.timestamp.dt.month.to_numpy()
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    rows = []
    for name in a.sims:
        M = SIMS[name]
        hid = mon == M + 1
        fit = ok & (mon <= M)
        pos = np.flatnonzero(hid)
        path = RES / f"cool_rounds_{name}{a.tag}.npz"
        if path.exists():
            z = np.load(path)
            P, Q = z["P"], z["Q"]
        else:
            t0 = time.time()
            clf = lgb.train(dict(params, objective="binary"), lgb.Dataset(X[fit], (y[fit] > 0).astype(int), categorical_feature=cats), num_boost_round=max(CLF_ROUNDS))
            P = np.stack([clf.predict(X[hid], num_iteration=r, num_threads=a.threads) for r in CLF_ROUNDS])
            log(name, f"classifier {time.time()-t0:.0f}s")
            fp = fit & (np.nan_to_num(y) > 0)
            Q = np.zeros((len(Q_ROUNDS), len(pos), len(levels)))
            for j, al in enumerate(levels):
                t0 = time.time()
                mq = lgb.train(dict(params, objective="quantile", alpha=al), lgb.Dataset(X[fp], y[fp], categorical_feature=cats), num_boost_round=max(Q_ROUNDS))
                for i, r in enumerate(Q_ROUNDS):
                    Q[i, :, j] = mq.predict(X[hid], num_iteration=r, num_threads=a.threads)
                log(name, f"quantile {al}: positive rows {int(fp.sum())}  {time.time()-t0:.0f}s")
            np.savez(path, pos=pos, P=P, Q=Q, clf_rounds=np.array(CLF_ROUNDS), q_rounds=np.array(Q_ROUNDS))
        yt = y[pos]
        okt = np.isfinite(yt)
        on = okt & (yt > 0)
        for i, cr in enumerate(CLF_ROUNDS):
            for k, qr in enumerate(Q_ROUNDS):
                pred = quant(mixture_median(P[i], Q[k], levels))
                qs = np.sort(np.maximum(Q[k], 0), axis=1)
                rows.append({"sim": name, "clf": cr, "q": qr, "MAE": float(np.abs(yt - pred)[okt].mean()), "below_q5": float(np.mean(yt[on] < qs[on, -1])),
                             "pinball_q5": float(np.mean(np.maximum(0.5 * (yt[on] - qs[on, -1]), -0.5 * (yt[on] - qs[on, -1]))))})
        tab = pd.DataFrame([r for r in rows if r["sim"] == name])
        log(name, "MAE (rows: classifier rounds, columns: quantile rounds)")
        print(tab.pivot_table(index="clf", columns="q", values="MAE").round(4).to_string(), flush=True)
        print("share of positive truth below q.5:", tab[tab.clf == CLF_ROUNDS[1]].set_index("q").below_q5.round(3).to_dict(), flush=True)
        for s in (0.9, 0.95, 1.0, 1.05):                                    # amount scale at the frozen-like and the largest configuration
            print(f"  amount scale {s}:", {f"clf {cr} / q {qr}": round(float(np.abs(yt - quant(mixture_median(P[CLF_ROUNDS.index(cr)], Q[Q_ROUNDS.index(qr)] * s, levels)))[okt].mean()), 4) for cr, qr in ((1000, 1000), (1000, 8000), (2000, 8000))}, flush=True)
    (RES / f"cool_rounds_scan{a.tag}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
