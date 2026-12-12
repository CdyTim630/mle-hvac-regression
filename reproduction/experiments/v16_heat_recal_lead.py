"""v16: climate-aware heating occurrence recalibration on top of the lead-aware stage 1.

Same stage-2 model, inputs, simulations, folds and seeds as v15_heat_recal_climate.py, with two differences:
  * the stage-1 probability and positive quantiles come from the hurdle refitted with future heat-setpoint
    features (v16_heat_stage1_lead.py, v16_heat_trunc_lead.py);
  * the same eight lead features are stage-2 inputs as well.
--stage2-leads 0 keeps the stage-2 inputs of v15 (lead information only through stage 1).
--design v13 --train-sims blind reproduces the set-up of the v13 recalibration that the submitted November-December
probabilities come from (stage-2 inputs without the climate normals, trained on the blind simulation only), so that
the lead features are the only change;  --stage1 old uses the lead-free stage 1 (baseline for the comparison).

Leave-households-out heating MAE is printed next to the v15 values recomputed on the same rows.
Output: results/optimization_v16/heat/p_recal_lead_test.npy, stage2_recal_lead_seed{0,1,2}.txt, lhho_cv_lead.npz, recal_lead_report.json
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
from experiments.v13_shift_stack import OUT, STAGE2, full_tree_ensemble, tree_ensemble  # noqa: E402
from experiments.v13_shift_stack_energy import add_logit, frame  # noqa: E402
from experiments.v15_heat_recal_climate import FROZEN, ROUNDS, SEEDS, climate_normals, design as climate_design  # noqa: E402
from experiments.v16_lead_features import HSP_LEADS, lead_features  # noqa: E402

V15 = ROOT / "experiments/results/optimization_v15/heat"
RES = ROOT / "experiments/results/optimization_v16/heat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--stage2-leads", type=int, default=1)
    ap.add_argument("--tag", default="lead")
    ap.add_argument("--design", choices=["climate", "v13"], default="climate")
    ap.add_argument("--train-sims", nargs="+", default=["blind", "trunc", "sep"])
    ap.add_argument("--stage1", choices=["lead", "old"], default="lead")
    ap.add_argument("--stage1-tag", default="", help="suffix of the lead-aware stage-1 files, e.g. _r2 (classifier 1000 rounds, quantile rounds x8)")
    ap.add_argument("--stage2-extra", nargs="*", default=[], help="further stage-2 inputs taken from the thermal feature frame, e.g. year_cos")
    a = ap.parse_args()
    train = pd.read_pickle(ROOT / "experiments/cache/train.pkl")
    test = pd.read_pickle(ROOT / "experiments/cache/test.pkl")
    xtr, xte = load_features("train", "thermal"), load_features("test", "thermal")
    lv = json.loads((FROZEN / "manifest.json").read_text())["spec"]["levels"]
    quant = lambda v: np.round(np.clip(v, 0, 60) * 4) / 4  # noqa: E731
    med = lambda p, q: quant(np.maximum(mixture_median(p, q, lv), 0))  # noqa: E731
    clim = climate_normals(test)
    Ltr, Lte = lead_features(train)[HSP_LEADS], lead_features(test)[HSP_LEADS]

    def design(X, household, prob, q, m, t_pred, clim):
        return climate_design(X, household, prob, q, m, t_pred, clim) if a.design == "climate" else add_logit(frame(X, prob, q, m, t_pred))

    def sim(new, old, parts):
        pos = new["pos"]
        assert (old["pos"] == pos).all()
        raw = train.iloc[pos]
        y = raw.heating_energy.to_numpy(float)
        hh = raw.household_id.to_numpy()
        use = new if a.stage1 == "lead" else old
        D = design(xtr.iloc[pos], hh, use["prob"], use["q"], med(use["prob"], use["q"]), tree_ensemble(parts["sp"], parts["tr"], parts["local"], parts["avail"]), clim)
        if a.stage2_leads:
            D = pd.concat([D.reset_index(drop=True), Ltr.iloc[pos].reset_index(drop=True)], axis=1)
        for c in a.stage2_extra:
            D[c] = xtr[c].to_numpy()[pos]
        return dict(D=D, y=y, ok=~np.isnan(y), hh=hh, q=use["q"], prob=use["prob"], q_old=old["q"], prob_old=old["prob"], mon=raw.timestamp.dt.month.to_numpy())

    tparts = np.load(ROOT / "experiments/results/optimization_v14/nn_blind/trunc_all.npz")
    S = {"blind": sim(np.load(RES / f"blind_lead{a.stage1_tag}.npz"), np.load(OUT / "stage1_blind_q1_heating_energy.npz"), np.load(OUT / "stage1_blind_q1.npz")),
         "trunc": sim(np.load(RES / f"trunc_all_lead_hsp{a.stage1_tag}.npz"), np.load(V15 / "trunc_all.npz"), tparts),
         "sep": sim(np.load(RES / f"sep_lead{a.stage1_tag}.npz"), np.load(OUT / "stage1_forward_sep_heating_energy.npz"), np.load(OUT / "stage1_forward_sep.npz"))}
    v15cv = np.load(V15 / "lhho_cv.npz")
    params = dict(STAGE2, objective="binary", num_threads=a.threads)
    households = np.unique(train.household_id.to_numpy())
    cv = {k: np.zeros(len(S[k]["y"])) for k in S}
    for fold in np.array_split(np.random.RandomState(1).permutation(households), 5):
        D = pd.concat([S[k]["D"][~np.isin(S[k]["hh"], fold) & S[k]["ok"]] for k in a.train_sims])
        t = np.concatenate([(S[k]["y"][~np.isin(S[k]["hh"], fold) & S[k]["ok"]] > 0).astype(int) for k in a.train_sims])
        model = lgb.train(params, lgb.Dataset(D, t), num_boost_round=ROUNDS)
        for k in S:
            m = np.isin(S[k]["hh"], fold)
            cv[k][m] = model.predict(S[k]["D"][m])
    report = {"lhho_heating_mae": {}}
    groups = [("blind", "blind", None), ("trunc", "trunc_JanMar", (1, 2, 3)), ("trunc", "trunc_Apr", (4,)), ("trunc", "trunc_May", (5,)), ("sep", "sep", None)]
    for k, name, months in groups:
        s = S[k]
        m = s["ok"] if months is None else s["ok"] & np.isin(s["mon"], months)
        ae = lambda p, q: float(np.abs(s["y"] - med(p, q))[m].mean())  # noqa: E731
        report["lhho_heating_mae"][name] = {"stage1_v15": ae(s["prob_old"], s["q_old"]), "stage1_used": ae(s["prob"], s["q"]), "recal_v15": ae(v15cv[k], s["q_old"]), "recal_new": ae(cv[k], s["q"]),
                                            "recal_new_old_quantiles": ae(cv[k], s["q_old"]), "recal_new_shift07": ae(1 / (1 + np.exp(-(np.log(np.clip(cv[k], 1e-6, 1 - 1e-6) / (1 - np.clip(cv[k], 1e-6, 1 - 1e-6))) + 0.7))), s["q"]), "true_rate": float((s["y"][m] > 0).mean()), "mean_p_v15": float(v15cv[k][m].mean()), "mean_p_new": float(cv[k][m].mean())}
    print(pd.DataFrame(report["lhho_heating_mae"]).T.round(4).to_string(), flush=True)
    np.savez(RES / f"lhho_cv_{a.tag}.npz", **cv)
    D = pd.concat([S[k]["D"][S[k]["ok"]] for k in a.train_sims])
    t = np.concatenate([(S[k]["y"][S[k]["ok"]] > 0).astype(int) for k in a.train_sims])
    z = np.load(RES / f"test_lead{a.stage1_tag}.npz")
    assert (z["ids"] == test.id.to_numpy()).all()
    if a.stage1 == "old":
        z = {"prob": np.load(FROZEN / "probability.npy"), "q": np.load(FROZEN / "quantiles.npy")}
    Dte = design(xte, test.household_id.to_numpy(), z["prob"], z["q"], med(z["prob"], z["q"]), full_tree_ensemble(test, xte, train), clim)
    if a.stage2_leads:
        Dte = pd.concat([Dte.reset_index(drop=True), Lte.reset_index(drop=True)], axis=1)
    for c in a.stage2_extra:
        Dte[c] = xte[c].to_numpy()
    assert list(Dte.columns) == list(D.columns)
    p_new = np.zeros(len(test))
    for i, sd in enumerate(SEEDS):
        model = lgb.train(dict(params, seed=sd), lgb.Dataset(D, t), num_boost_round=ROUNDS)
        model.save_model(str(RES / f"stage2_recal_{a.tag}_seed{i}.txt"))
        p_new += model.predict(Dte) / len(SEEDS)
    np.save(RES / f"p_recal_{a.tag}_test.npy", p_new)
    tm = test.timestamp.dt.month.to_numpy()
    has_q1 = np.load(OUT / "has_q1_test.npy")
    p15 = np.load(V15 / "p_recal_climate_test.npy")
    report["test_mean_p"] = {f"{'q1' if g else 'noq1'}_{k}": {"stage1": float(z["prob"][(has_q1 == g) & (tm == k)].mean()), "recal_v15": float(p15[(has_q1 == g) & (tm == k)].mean()),
                                                               "recal_new": float(p_new[(has_q1 == g) & (tm == k)].mean())} for g in (True, False) for k in (10, 11, 12)}
    print(pd.DataFrame(report["test_mean_p"]).T.round(4).to_string())
    (RES / f"recal_{a.tag}_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
