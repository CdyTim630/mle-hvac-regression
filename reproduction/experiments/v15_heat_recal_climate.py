"""v15: heating occurrence recalibration that also holds in a transition month.

Problem found on 2026-11-26.  The v13 stage-2 recalibration was learned only from the blind winter simulation
(fit April-September, predict January-March).  Applied to a forward transition month it over-calls badly:
on the forward-September simulation (fit January-August, predict September) the raw stage-1 probability is
calibrated (mean p 0.0063, true rate 0.0072, heating MAE 0.082) while the recalibrated one triples it
(mean p 0.021, MAE 0.109; with the +0.7 late-joiner shift 0.148).  Cause: among the stage-2 inputs only the
weather level tells a mild day in a cold place from a cold day in a mild place, and in January-March every
"moderate demand" row belongs to a mild-climate household at its design condition, where stage 1 under-calls.
In autumn a cold-climate household produces the same inputs although its heating season has barely started.

Fix
  inputs  : v13 stage-2 inputs + household climate normals computed from the household's own outdoor series in
            the test period (December mean, Q4 5th percentile; available for all 200 households, no label, no
            external data, no location) + outdoor temperature relative to the December mean + demand relative
            to the household's Q4 design demand.
  rows    : blind Q1 simulation + truncated-history simulation with EVERY hidden month (v15_heat_trunc_all.py; the
            hidden April-June rows are transition months next to the visible history) + forward-September simulation.
  check   : leave-households-out over all 200 households (5 folds).

Leave-households-out heating MAE (stage 1 raw / v13 recipe / v13 recipe + 0.7 late shift / this):
  truncated households, hidden January-March   2.343 / 2.274 / 2.298 / 2.258
  truncated households, hidden April           1.086 / 1.139 / 1.251 / 1.105
  truncated households, hidden May             0.759 / 0.836 / 0.937 / 0.764
  forward September                            0.082 / 0.109 / 0.148 / 0.083
  blind Q1                                     2.036 / 2.004 /   -   / 2.019
Output: results/optimization_v15/heat/p_recal_climate_test.npy (probability for every test row) and the stage-2 models.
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
from experiments.v13_shift_stack import HS, OUT, STAGE2, full_tree_ensemble, tree_ensemble  # noqa: E402
from experiments.v13_shift_stack_energy import add_logit, frame  # noqa: E402

FROZEN = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual"
RES = ROOT / "experiments/results/optimization_v15/heat"
SEEDS = (20261113, 20261126, 20261127)
ROUNDS = 300


def climate_normals(test):
    g = test.groupby("household_id")
    return pd.DataFrame({"c_dec_mean": test[test.timestamp.dt.month == 12].groupby("household_id").Outdoor_Temperature.mean(),
                         "c_q4_p05": g.Outdoor_Temperature.quantile(.05)})


def design(X, household, prob, q, med, t_pred, clim):
    D = add_logit(frame(X, prob, q, med, t_pred))
    c = clim.loc[household]
    D["c_dec_mean"] = c.c_dec_mean.to_numpy()
    D["c_q4_p05"] = c.c_q4_p05.to_numpy()
    D["rel_out"] = X["Outdoor_Temperature"].to_numpy() - c.c_dec_mean.to_numpy()
    D["load_frac"] = (X[HS].to_numpy() - X["Outdoor_Temperature_mean_48"].to_numpy()) / np.maximum(X[HS].to_numpy() - c.c_q4_p05.to_numpy(), 5)
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    lv = json.loads((FROZEN / "manifest.json").read_text())["spec"]["levels"]
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    med = lambda p, q: quant(np.maximum(mixture_median(p, q, lv), 0))  # noqa: E731
    clim = climate_normals(test)

    def sim(pos, prob, q, parts):
        raw = train.iloc[pos]
        y = raw.heating_energy.to_numpy(float)
        hh = raw.household_id.to_numpy()
        return dict(D=design(xtr.iloc[pos], hh, prob, q, med(prob, q), tree_ensemble(parts["sp"], parts["tr"], parts["local"], parts["avail"]), clim),
                    y=y, ok=~np.isnan(y), hh=hh, q=q, prob=prob)

    sb, ta = np.load(OUT / "stage1_blind_q1_heating_energy.npz"), np.load(RES / "trunc_all.npz")
    fh = np.load(OUT / "stage1_forward_sep_heating_energy.npz")
    tparts = np.load(ROOT / "experiments/results/optimization_v14/nn_blind/trunc_all.npz")      # indoor-temperature tree parts for the same hidden rows
    assert (tparts["pos"] == ta["pos"]).all()
    S = {"blind": sim(sb["pos"], sb["prob"], sb["q"], np.load(OUT / "stage1_blind_q1.npz")),
         "trunc": sim(ta["pos"], ta["prob"], ta["q"], tparts),
         "sep": sim(fh["pos"], fh["prob"], fh["q"], np.load(OUT / "stage1_forward_sep.npz"))}
    params = dict(STAGE2, objective="binary", num_threads=a.threads)
    households = np.unique(train.household_id.to_numpy())
    cv = {k: np.zeros(len(S[k]["y"])) for k in S}
    for fold in np.array_split(np.random.RandomState(1).permutation(households), 5):
        D = pd.concat([S[k]["D"][~np.isin(S[k]["hh"], fold) & S[k]["ok"]] for k in S])
        t = np.concatenate([(S[k]["y"][~np.isin(S[k]["hh"], fold) & S[k]["ok"]] > 0).astype(int) for k in S])
        model = lgb.train(params, lgb.Dataset(D, t), num_boost_round=ROUNDS)
        for k in S:
            m = np.isin(S[k]["hh"], fold)
            cv[k][m] = model.predict(S[k]["D"][m])
    report = {"lhho_heating_mae": {k: {"stage1": float(np.abs(S[k]["y"] - med(S[k]["prob"], S[k]["q"]))[S[k]["ok"]].mean()),
                                        "new": float(np.abs(S[k]["y"] - med(cv[k], S[k]["q"]))[S[k]["ok"]].mean()),
                                        "true_rate": float((S[k]["y"][S[k]["ok"]] > 0).mean()), "mean_p_stage1": float(S[k]["prob"][S[k]["ok"]].mean()),
                                        "mean_p_new": float(cv[k][S[k]["ok"]].mean())} for k in S}}
    tmon = train.timestamp.dt.month.to_numpy()[ta["pos"]]
    report["lhho_truncated_by_hidden_month"] = {int(k): {"stage1": float(np.abs(S["trunc"]["y"] - med(S["trunc"]["prob"], S["trunc"]["q"]))[S["trunc"]["ok"] & (tmon == k)].mean()),
                                                           "new": float(np.abs(S["trunc"]["y"] - med(cv["trunc"], S["trunc"]["q"]))[S["trunc"]["ok"] & (tmon == k)].mean())} for k in range(1, 7)}
    print(json.dumps(report, indent=1), flush=True)
    np.savez(RES / "lhho_cv.npz", **cv)
    D = pd.concat([S[k]["D"][S[k]["ok"]] for k in S])
    t = np.concatenate([(S[k]["y"][S[k]["ok"]] > 0).astype(int) for k in S])
    prob_f, q_f = np.load(FROZEN / "probability.npy"), np.load(FROZEN / "quantiles.npy")
    Dte = design(xte, test.household_id.to_numpy(), prob_f, q_f, med(prob_f, q_f), full_tree_ensemble(test, xte, train), clim)
    assert list(Dte.columns) == list(D.columns)
    p_new = np.zeros(len(test))
    for i, sd in enumerate(SEEDS):
        model = lgb.train(dict(params, seed=sd), lgb.Dataset(D, t), num_boost_round=ROUNDS)
        model.save_model(str(RES / f"stage2_recal_climate_seed{i}.txt"))
        p_new += model.predict(Dte) / len(SEEDS)
    np.save(RES / "p_recal_climate_test.npy", p_new)
    tm = test.timestamp.dt.month.to_numpy()
    has_q1 = np.load(OUT / "has_q1_test.npy")
    p_old = np.load(OUT / "p_heat_late_shift70_j5.npy")
    report["test_mean_p"] = {f"{'q1' if g else 'noq1'}_{k}": {"stage1": float(prob_f[(has_q1 == g) & (tm == k)].mean()), "submitted": float(np.where(has_q1, prob_f, p_old)[(has_q1 == g) & (tm == k)].mean()),
                                                               "new": float(p_new[(has_q1 == g) & (tm == k)].mean())} for g in (True, False) for k in (10, 11, 12)}
    print(json.dumps(report["test_mean_p"], indent=1))
    (RES / "recal_climate_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
