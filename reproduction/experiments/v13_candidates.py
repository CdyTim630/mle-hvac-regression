"""v13: season-robust single-target candidates, judged by single-target swaps into S11.

Motivation (diagnostics, 2026-11-12):
- Q4 is an unseen season quadrant; in a Jan-Jun -> Jul-Sep mirror fold, year_sin/cos hurt
  indoor temperature and cooling.
- In a household-grouped winter holdout (hide one half of the Q1 households' winter labels,
  mimicking test households with warm-season-only history), warm-season household traits
  without the raw household id transferred better for indoor temperature and heating.

Validation modes
  grouped : the 66 households with Q1 labels are split into two fixed groups; for each group B,
            fit on everything except B's Q1 rows and evaluate B's Q1 rows.
  september: fit Jan-Aug, evaluate September (cooling / fan sanity check).
Rounds are chosen by early stopping on the evaluation rows (identical treatment for every
variant, so only relative comparisons are meaningful) and then frozen for the full fit.

Outputs: experiments/results/optimization_v13/<target>/...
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
from experiments.hurdle import load_features  # noqa: E402
from experiments.global_search import thermal_anchor  # noqa: E402

CACHE = ROOT / "experiments/cache"
OUT = ROOT / "experiments/results/optimization_v13"
T, C, H, F = "indoor_temperature", "cooling_energy", "heating_energy", "fan_energy"
O, CS, HS = "Outdoor_Temperature", "Indoor_CoolSetpoint", "Indoor_HeatSetpoint"
CATEGORICAL = ["household_id", "schedule_code", "schedule_kind"]
SEED = 20261112


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def household_traits(train: pd.DataFrame) -> pd.DataFrame:
    """Per-household behaviour summaries from April-September labels only."""
    w = train[train.timestamp.dt.month >= 4].copy()
    w = w.sort_values(["household_id", "timestamp"])
    w["o48"] = w.groupby("household_id")[O].transform(lambda s: s.rolling(48, min_periods=1).mean())
    w["hr"] = w.timestamp.dt.hour

    def one(d):
        idle = (d[C] == 0) & (d[H] == 0)
        con = d[C] > 0
        cold = d[O] < 55
        r = {}
        r["T_med"] = d[T].median()
        r["TmC_cool"] = (d[T] - d[CS])[con].median() if con.sum() > 50 else np.nan
        r["TmH_cold"] = (d[T] - d[HS])[cold].median() if cold.sum() > 50 else np.nan
        r["TmMid_idle"] = (d[T] - (d[HS] + d[CS]) / 2)[idle].median()
        r["T_night_day"] = d.loc[d.hr.isin([2, 3, 4, 5]), T].median() - d.loc[d.hr.isin([14, 15, 16, 17]), T].median()
        x = d.loc[idle, ["o48", T]].dropna()
        r["slope_T_out"] = np.cov(x.o48, x[T])[0, 1] / max(x.o48.var(), 1e-6) if len(x) > 200 else np.nan
        r["T_iqr"] = d[T].quantile(0.75) - d[T].quantile(0.25)
        r["c_rate"] = con.mean()
        r["c_int"] = d[C].sum() / max((d[O] - 65).clip(lower=0).sum(), 1)
        r["c_med_on"] = d.loc[con, C].median() if con.sum() > 50 else np.nan
        r["c_cap"] = (d.loc[con, C] >= 29.75).mean() if con.sum() > 50 else np.nan
        r["h_rate_cold"] = (d.loc[cold, H] > 0).mean() if cold.sum() > 50 else np.nan
        r["h_int_cold"] = (d.loc[cold, H].mean() / max((d.loc[cold, HS] - d.loc[cold, O]).mean(), 1)
                           if cold.sum() > 50 else np.nan)
        r["n_cold"] = np.log1p(cold.sum())
        r["h_med_on"] = d.loc[d[H] > 0, H].median() if (d[H] > 0).sum() > 30 else np.nan
        fi = d.loc[idle, F]
        r["f0_idle"] = (fi == 0).mean()
        r["f5_idle"] = (fi == 5).mean()
        r["f30_idle"] = (fi == 30).mean()
        r["f_mean_idle"] = fi.mean()
        r["f_over_c"] = (d[F] - d[C])[con].median() if con.sum() > 50 else np.nan
        r["f_on_c"] = (d.loc[con, F] > 0).mean() if con.sum() > 50 else np.nan
        r["hsp_med"] = d[HS].median()
        r["csp_med"] = d[CS].median()
        r["gap0"] = ((d[CS] - d[HS]).abs() < 0.01).mean()
        return pd.Series(r)

    out = w.groupby("household_id").apply(one)
    out.columns = ["z_" + c for c in out.columns]
    return out


VARIANTS = {
    # name: (drop annual, add traits, keep household id)
    "s11like": (False, False, True),
    "noannual": (True, False, True),
    "noannual_traits_noid": (True, True, False),
    "noannual_traits_id": (True, True, True),
}


def design(x: pd.DataFrame, raw: pd.DataFrame, traits: pd.DataFrame, variant: str) -> pd.DataFrame:
    drop_annual, add_traits, keep_id = VARIANTS[variant]
    X = x.copy()
    if drop_annual:
        X = X.drop(columns=["year_sin", "year_cos"])
    if add_traits:
        z = traits.reindex(raw.household_id.to_numpy())
        z.index = X.index
        X = pd.concat([X, z], axis=1)
    if not keep_id:
        X = X.drop(columns=["household_id"])
    return X


LINEAR = False  # set by --linear: median (quantile 0.5) objective with linear leaves
LOSS = "l1"     # set by --loss: l1 | huber2 | huber2_linear (see LOSS_SPECS)


def params(target: str, threads: int) -> dict:
    leaves = 127 if target == T else 63
    if LINEAR:
        extra = dict(objective="quantile", alpha=0.5, linear_tree=True, linear_lambda=1.0)
    elif LOSS != "l1":
        extra = dict(LOSS_SPECS[LOSS])
    else:
        extra = dict(objective="l1")
    return dict(**extra, learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=80,
                feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, max_bin=255,
                lambda_l2=1.0, verbose=-1, num_threads=threads, seed=SEED, deterministic=True,
                force_row_wise=True)


def anchor_for(target: str, X: pd.DataFrame) -> np.ndarray:
    return thermal_anchor(X) if target == T else np.zeros(len(X))


def fit_eval(target, X, y, fitm, evm, threads, max_rounds, rounds=None):
    cats = [c for c in CATEGORICAL if c in X.columns]
    a = anchor_for(target, X)
    ok = ~np.isnan(y)
    dfit = lgb.Dataset(X[fitm & ok], (y - a)[fitm & ok], categorical_feature=cats, free_raw_data=False)
    if rounds is None:
        dev = lgb.Dataset(X[evm & ok], (y - a)[evm & ok], categorical_feature=cats, reference=dfit)
        model = lgb.train(params(target, threads), dfit, num_boost_round=max_rounds, valid_sets=[dev],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
        rounds = model.best_iteration
    else:
        model = lgb.train(params(target, threads), dfit, num_boost_round=rounds)
    p = model.predict(X[evm & ok], num_iteration=rounds) + a[evm & ok]
    if target != T:
        p = np.clip(p, 0, None)
    return float(np.abs(y[evm & ok] - p).mean()), int(rounds), p


def load(threads):
    train = pd.read_pickle(CACHE / "train.pkl")
    test = pd.read_pickle(CACHE / "test.pkl")
    xtr = load_features("train", "thermal")
    xte = load_features("test", "thermal")
    traits = household_traits(train)
    return train, test, xtr, xte, traits


def validate(args):
    train, test, xtr, xte, traits = load(args.threads)
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    early = np.array(sorted(np.unique(hh[m <= 3])))
    perm = np.random.RandomState(0).permutation(early)
    groups = [set(perm[::2]), set(perm[1::2])]
    out = OUT / args.target
    out.mkdir(parents=True, exist_ok=True)
    tag = "_linear" if LINEAR else ""
    y = train[args.target].to_numpy(dtype=float)
    folds = []
    if args.target != C:
        for k, B in enumerate(groups):
            inB = np.isin(hh, list(B))
            folds.append((f"grouped{k}", ~((m <= 3) & inB), (m <= 3) & inB))
    if args.target in (C, F, T):
        folds.append(("september", m <= 8, m == 9))
    results = {}
    for variant in args.variants:
        X = design(xtr, train, traits, variant)
        for name, fitm, evm in folds:
            t0 = time.time()
            mae, rounds, _ = fit_eval(args.target, X, y, fitm, evm, args.threads, args.max_rounds)
            results[f"{variant}{tag}/{name}"] = dict(mae=mae, rounds=rounds, seconds=round(time.time() - t0))
            log(args.target, variant + tag, name, f"MAE {mae:.5f}", "rounds", rounds, f"{time.time()-t0:.0f}s")
            (out / f"validation{tag}.json").write_text(json.dumps(results, indent=1))
    return results


def coldx(args):
    """Cold-extrapolation check: fit on rows with outdoor >= 25F, evaluate rows below 20F.

    Q4 has 17k rows below 10F where train has 130; tree leaves are flat beyond the training
    range.  Compares plain trees, linear leaves, and a degree-normalised target
    y / max(Hsp - Tout, 5) that is multiplied back (linear growth with the heating gap)."""
    train, test, xtr, xte, traits = load(args.threads)
    out = OUT / args.target
    out.mkdir(parents=True, exist_ok=True)
    y = train[args.target].to_numpy(dtype=float)
    o = train[O].to_numpy()
    fitm = o >= 25
    evm = o < 20
    gap = np.maximum(train[HS].to_numpy() - o, 5.0)
    gap = np.where(np.isnan(gap), 5.0, gap)
    X = design(xtr, train, traits, args.variant)
    cats = [c for c in CATEGORICAL if c in X.columns]
    ok = ~np.isnan(y)
    res = {}
    for name, extra, target_scale in [("plain", {}, None),
                                      ("linear_median", {"objective": "quantile", "alpha": 0.5, "linear_tree": True, "linear_lambda": 1.0}, None)]:
        t0 = time.time()
        p_ = dict(params(args.target, args.threads), **extra)
        yt = y / target_scale if target_scale is not None else y
        model = lgb.train(p_, lgb.Dataset(X[fitm & ok], yt[fitm & ok], categorical_feature=cats), num_boost_round=args.rounds)
        p = model.predict(X[evm & ok])
        if target_scale is not None:
            p = p * target_scale[evm & ok]
        p = np.clip(p, 0, None)
        e = np.abs(y[evm & ok] - p)
        bands = pd.cut(o[evm & ok], [-50, 10, 15, 20], right=False)
        res[name] = dict(mae=float(e.mean()), n=int(len(e)), pred_mean=float(p.mean()), true_mean=float(y[evm & ok].mean()),
                         by_band={str(k): float(v) for k, v in pd.Series(e).groupby(bands, observed=True).mean().items()})
        log(args.target, "coldx", name, json.dumps(res[name]), f"{time.time()-t0:.0f}s")
    (out / "coldx.json").write_text(json.dumps(res, indent=1))


LOSS_SPECS = {
    "l1": dict(objective="l1"),
    "huber2": dict(objective="huber", alpha=2.0),
    "huber2_linear": dict(objective="huber", alpha=2.0, linear_tree=True, linear_lambda=1.0),
    "l1_then_huberlinear_cold": None,  # evaluated as a regime switch, see below
}


def losscmp(args):
    """Separate the loss from the linear leaves, on cold-extrapolation and grouped-winter folds,
    reporting cold (<25F) and other rows separately."""
    train, test, xtr, xte, traits = load(args.threads)
    out = OUT / args.target
    out.mkdir(parents=True, exist_ok=True)
    y = train[args.target].to_numpy(dtype=float)
    o = train[O].to_numpy()
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    early = np.array(sorted(np.unique(hh[m <= 3])))
    perm = np.random.RandomState(0).permutation(early)
    groups = [set(perm[::2]), set(perm[1::2])]
    folds = [("coldx", o >= 25, o < 20)]
    for k, B in enumerate(groups):
        inB = np.isin(hh, list(B))
        folds.append((f"grouped{k}", ~((m <= 3) & inB), (m <= 3) & inB))
    X = design(xtr, train, traits, args.variant)
    cats = [c for c in CATEGORICAL if c in X.columns]
    ok = ~np.isnan(y)
    res = {}
    for fname, fitm, evm in folds:
        preds = {}
        for name in ["l1", "huber2", "huber2_linear"]:
            t0 = time.time()
            p_ = dict(params(args.target, args.threads), **LOSS_SPECS[name])
            model = lgb.train(p_, lgb.Dataset(X[fitm & ok], y[fitm & ok], categorical_feature=cats), num_boost_round=args.rounds)
            preds[name] = np.clip(model.predict(X[evm & ok]), 0, None)
            log(args.target, fname, name, f"{time.time()-t0:.0f}s")
        cold = o[evm & ok] < 25
        preds["l1_then_huberlinear_cold"] = np.where(cold, preds["huber2_linear"], preds["l1"])
        yt = y[evm & ok]
        for name, p in preds.items():
            e = np.abs(yt - p)
            res[f"{fname}/{name}"] = dict(all=float(e.mean()), cold=float(e[cold].mean()) if cold.any() else None,
                                         other=float(e[~cold].mean()) if (~cold).any() else None,
                                         n=int(len(e)), n_cold=int(cold.sum()), pred_mean=float(p.mean()))
            log(args.target, fname, name, json.dumps(res[f"{fname}/{name}"]))
        (out / f"losscmp_{args.variant}.json").write_text(json.dumps(res, indent=1))


def fit_full(args):
    train, test, xtr, xte, traits = load(args.threads)
    out = OUT / args.target
    out.mkdir(parents=True, exist_ok=True)
    X = design(xtr, train, traits, args.variant)
    XT = design(xte, test, traits, args.variant)
    assert list(X.columns) == list(XT.columns)
    y = train[args.target].to_numpy(dtype=float)
    ok = ~np.isnan(y)
    cats = [c for c in CATEGORICAL if c in X.columns]
    a = anchor_for(args.target, X)
    preds = []
    for s in range(args.seeds):
        p_ = dict(params(args.target, args.threads), seed=SEED + s)
        t0 = time.time()
        model = lgb.train(p_, lgb.Dataset(X[ok], (y - a)[ok], categorical_feature=cats), num_boost_round=args.rounds)
        p = model.predict(XT) + anchor_for(args.target, XT)
        if args.target != T:
            p = np.clip(p, 0, None)
        preds.append(p)
        model.save_model(str(out / f"full_{args.variant}{'_linear' if LINEAR else ''}{'' if LOSS == 'l1' else '_' + LOSS}_r{args.rounds}_s{s}.txt"))
        log(args.target, args.variant, "seed", s, f"{time.time()-t0:.0f}s", "mean pred", round(float(p.mean()), 4))
    pred = np.mean(preds, axis=0)
    stem = f"test_{args.variant}{'_linear' if LINEAR else ''}{'' if LOSS == 'l1' else '_' + LOSS}_r{args.rounds}_x{args.seeds}"
    np.save(out / f"{stem}.npy", pred)
    np.save(out / "test_ids.npy", test.id.to_numpy())
    (out / f"{stem}.json").write_text(json.dumps(
        dict(target=args.target, variant=args.variant, rounds=args.rounds, seeds=args.seeds,
             features=list(X.columns), params=params(args.target, args.threads),
             fit_rows=int(ok.sum()), test_mean=float(pred.mean())), indent=1))
    log("saved", args.target, pred.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "fit", "coldx", "losscmp"])
    ap.add_argument("--target", required=True, choices=[T, C, H, F])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--variant", default="noannual_traits_noid")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--max-rounds", type=int, default=4000)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--loss", default="l1", choices=["l1", "huber2", "huber2_linear"])
    args = ap.parse_args()
    LINEAR = args.linear
    LOSS = args.loss
    {"validate": validate, "fit": fit_full, "coldx": coldx, "losscmp": losscmp}[args.mode](args)
