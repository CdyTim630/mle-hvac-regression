"""v21: a neural HURDLE for heating and cooling, to be averaged with the tree hurdle quantity by quantity.

Finding of 2026-11-30 (Public): averaging model classes / seeds transfers 1:1 from the forward fold to the leaderboard
(October temperature, cooling, fan).  Heating is the one target that still rests on a single LightGBM hurdle.  The
shared four-target L1 network cannot help there (its heating output is an unconditional median, mostly zero), and the
one earlier occurrence MLP (v11: one seed, weight .5, April fold) was a single noisy net.

This network predicts the SAME statistical quantities as the tree hurdle:
    occurrence logit                      binary cross-entropy on  y > 0
    positive-part quantiles .1 / .3 / .5  pinball loss on the rows with y > 0  (amount / 10)
for heating and cooling at once (8 outputs), so logits can be averaged with logits and quantiles with quantiles before
the usual mixture median.  Inputs: the 139 annual-free features of the heating hurdle + the future-setpoint (lead)
features of v16_lead_features.py; residual MLP of the frozen neural component (household / schedule embeddings,
household bias per output, 5% household dropout, 28 fixed epochs, no validation monitoring).

Simulations (rows identical to the tree-hurdle scripts, so the saved probabilities / quantiles can be blended):
    gap / s2 / s3 : partial winter, three household folds each          (v16_heat_stage1_lead.py --what partial)
    trunc         : truncated history, hidden months before the simulated join (v16_heat_trunc_lead.py)
    blind         : fit April-September, predict January-March           (v16_heat_stage1_lead.py --what blind)
    fsep          : fit January-August, predict September                (v13_forward_sep.py)
    cold30        : labelled rows with outdoor temperature < 30F removed from the fit and predicted (v18_cold_holdout.py)
    test          : fit all labelled rows, predict the test set
Run in its own process (PyTorch only; LightGBM must not train in the same process).
Output: results/optimization_v21/nn_hurdle/{sim}_{config}.npz  (pos | ids, heat_logit, heat_q, cool_logit, cool_q)

Experiment options (2026-12-01; defaults reproduce the submitted nets exactly):
    --hh-drop P    household dropout rate in training (submitted: .05); use with --tag, e.g. --hh-drop 0.2 --tag _hd20
    --null-pred    also save the predictions made for the generic household (id 0, the dropout state):
                   heat_logit_null, heat_q_null, cool_logit_null, cool_q_null
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import neural_baseline as architecture  # noqa: E402
from experiments import neural_frozen as nf  # noqa: E402
from experiments.v13_shift_stack2 import assignment  # noqa: E402
from experiments.v16_lead_features import ALL_LEADS, lead_features  # noqa: E402

OUT = ROOT / "experiments/results/optimization_v21/nn_hurdle"
HEAT_SPEC = ROOT / "optimized/frozen_v4/test/models/heating_energy/heating_energy__hurdle_thermal_noannual/manifest.json"
NN_SPEC = ROOT / "optimized/frozen_v4/test/models/neural/spec.json"
PARTIAL = {"gap": ((1,), (2,)), "s2": ((1,), (1,)), "s3": ((1, 2), (1, 2))}   # (join months of the simulated households, hidden months)
CATS = ["household_id", "schedule_code", "schedule_kind"]
TARGETS = ["heating_energy", "cooling_energy"]
LEVELS = (0.1, 0.3, 0.5)
AMOUNT_SCALE = 10.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class HurdleMLP(nn.Module):
    def __init__(self, n_numeric, counts, n_out, width=512, depth=3, dropout=0.05, hh_drop=0.05):
        super().__init__()
        self.hh_drop = hh_drop
        dims = [16, 8, 4]
        self.embeddings = nn.ModuleList([nn.Embedding(n, d, padding_idx=0) for n, d in zip(counts, dims)])
        self.household_bias = nn.Embedding(counts[0], n_out, padding_idx=0)
        nn.init.zeros_(self.household_bias.weight)
        layers, size = [], n_numeric * 2 + sum(dims)
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.SiLU(), nn.LayerNorm(width), nn.Dropout(dropout)]
            size = width
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(width, n_out)
        nn.init.normal_(self.head.weight, std=0.005)
        nn.init.zeros_(self.head.bias)

    def forward(self, numeric, categories, null=False):
        ids = categories
        if self.training:                                   # household dropout: the unseen-house fallback
            ids = categories.clone()
            ids[:, 0] = torch.where(torch.rand(ids.shape[0], device=ids.device) < self.hh_drop, 0, ids[:, 0])
        elif null:                                          # prediction for the generic household (id 0 = the dropout state)
            ids = categories.clone()
            ids[:, 0] = 0
        emb = [e(ids[:, j]) for j, e in enumerate(self.embeddings)]
        return self.head(self.network(torch.cat([numeric, *emb], dim=1))) + self.household_bias(ids[:, 0])


class Data:
    """Numeric matrix, categorical frame and labels of one frame (train or test), rows in the frame's order."""

    def __init__(self, raw, feats, numeric_features):
        self.numeric = feats[numeric_features].to_numpy(dtype="float32", copy=True)
        self.cats = feats[CATS].reset_index(drop=True)
        self.y = raw[TARGETS].to_numpy("float32") if TARGETS[0] in raw else None
        self.fan = None
        if "fan_energy" in raw:                             # four fan states of the tree classifier: 0 / 5 / interior / 30; -1 = missing
            f = raw.fan_energy.to_numpy(float)
            self.fan = np.where(np.isnan(f), -1, np.where(f == 0, 0, np.where(f == 5, 1, np.where(f == 30, 3, 2)))).astype("int64")


def fit_predict(D, fit_idx, PD, pred_idx, seed, width, epochs_lr, device, lam=1.0, fan=False, hh_drop=0.05, null_pred=False):
    """Fit on rows fit_idx of D (labels finite), predict rows pred_idx of PD.  Returns [n, 8]: per target logit, q.1, q.3, q.5
    (+ 4 fan-state logits when fan=True: cross-entropy on the states 0 / 5 / interior / 30 as a third task)."""
    torch.manual_seed(seed)
    if device.type == "mps" and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    means, scales = architecture.numeric_statistics(D.numeric, fit_idx)
    vocab = {c: sorted(int(v) for v in D.cats[c].iloc[fit_idx].unique()) for c in CATS}
    enc = lambda frame, idx: np.column_stack([pd.Categorical(frame[c].iloc[idx], categories=vocab[c]).codes.astype("int64") + 1 for c in CATS])  # noqa: E731
    counts = [len(vocab[c]) + 1 for c in CATS]
    lab = D.y[fit_idx]
    use = np.isfinite(lab).all(axis=1)
    if fan:
        use &= D.fan[fit_idx] >= 0
    tr = fit_idx[use]
    lab = lab[use]
    tx = torch.from_numpy(architecture.normalized_rows(D.numeric, tr, means, scales)).to(device)
    tc = torch.from_numpy(enc(D.cats, tr)).to(device)
    ty = torch.from_numpy(lab).to(device)
    T = len(TARGETS)
    n_out = 4 * T + (4 if fan else 0)
    model = HurdleMLP(D.numeric.shape[1], counts, n_out, width=width, hh_drop=hh_drop).to(device)
    bias = np.zeros(n_out, dtype="float32")
    if fan:
        tf = torch.from_numpy(D.fan[tr]).to(device)
        bias[4 * T:] = np.log(np.maximum(np.bincount(D.fan[tr], minlength=4) / len(tr), 1e-6))
    for t in range(T):
        p = float((lab[:, t] > 0).mean())
        bias[4 * t] = np.log(p) - np.log1p(-p)
        bias[4 * t + 1:4 * t + 4] = np.quantile(lab[lab[:, t] > 0, t], LEVELS) / AMOUNT_SCALE
    with torch.no_grad():
        model.head.bias.copy_(torch.from_numpy(bias).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=epochs_lr[0], weight_decay=1e-4)
    lv = torch.tensor(LEVELS, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    for epoch, lr in enumerate(epochs_lr, 1):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr
        order = rng.permutation(len(tr))
        total = seen = 0.0
        for s in range(0, len(order), 4096):
            ix = torch.from_numpy(order[s:s + 4096]).to(device)
            opt.zero_grad(set_to_none=True)
            out = model(tx[ix], tc[ix])
            yb = ty[ix]
            loss = 0.0
            for t in range(T):
                z = (yb[:, t] > 0).float()
                loss = loss + nn.functional.binary_cross_entropy_with_logits(out[:, 4 * t], z)
                d = (yb[:, t] / AMOUNT_SCALE)[:, None] - out[:, 4 * t + 1:4 * t + 4]
                pin = torch.maximum(lv * d, (lv - 1) * d).sum(dim=1)
                loss = loss + lam * (pin * z).sum() / z.sum().clamp(min=1.0)
            if fan:
                loss = loss + nn.functional.cross_entropy(out[:, 4 * T:], tf[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.detach().cpu()) * len(ix)
            seen += len(ix)
        if not np.isfinite(total):
            raise ValueError("non-finite training loss")
    model.eval()
    res = np.empty((len(pred_idx), n_out * (2 if null_pred else 1)), dtype="float32")   # with null_pred: second block = generic household
    with torch.inference_mode():
        for s in range(0, len(pred_idx), 16384):
            part = pred_idx[s:s + 16384]
            x = torch.from_numpy(architecture.normalized_rows(PD.numeric, part, means, scales)).to(device)
            c = torch.from_numpy(enc(PD.cats, part)).to(device)
            res[s:s + len(part), :n_out] = model(x, c).cpu().numpy()
            if null_pred:
                res[s:s + len(part), n_out:] = model(x, c, null=True).cpu().numpy()
    del model, opt, tx, tc, ty
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    for j in range(2 if null_pred else 1):
        for t in range(T):
            res[:, j * n_out + 4 * t + 1:j * n_out + 4 * t + 4] *= AMOUNT_SCALE
    return res, total / seen


def frames(split):
    raw = pd.read_pickle(ROOT / f"experiments/cache/{split}.pkl")
    feats = pd.concat([nf.load_features(split), lead_features(raw)], axis=1)
    feats["half_hour_slot"] = raw.timestamp.dt.minute.eq(30).to_numpy(dtype="float32")
    return raw, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", nargs="+", default=["gap"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the pinball (amount) loss against the cross-entropy")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fan", action="store_true", help="third task: the four fan states (adds half_hour_slot to the inputs); config suffix _fan")
    ap.add_argument("--hh-drop", type=float, default=0.05, help="household dropout rate in training (use with --tag)")
    ap.add_argument("--null-pred", action="store_true", help="also save the predictions for the generic household (heat_logit_null, heat_q_null, ...)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    hspec = json.loads(HEAT_SPEC.read_text())["spec"]
    lrs = json.loads(NN_SPEC.read_text())["learning_rates"]
    numeric_features = [f for f in hspec["features"] if f not in CATS] + ALL_LEADS + (["half_hour_slot"] if a.fan else [])
    train, feats = frames("train")
    D = Data(train, feats, numeric_features)
    del feats
    m = train.timestamp.dt.month.to_numpy()
    hh = train.household_id.to_numpy()
    join = train.groupby("household_id").timestamp.min().dt.month
    allrows = np.arange(len(train))
    TD = None

    def save(path, key, idx, res):
        extra = {"fan_logits": res[:, 8:12]} if a.fan else {}
        if a.null_pred:
            o = 12 if a.fan else 8
            extra.update(heat_logit_null=res[:, o], heat_q_null=res[:, o + 1:o + 4], cool_logit_null=res[:, o + 4], cool_q_null=res[:, o + 5:o + 8])
        np.savez(path, **{key: idx}, heat_logit=res[:, 0], heat_q=res[:, 1:4], cool_logit=res[:, 4], cool_q=res[:, 5:8], **extra)

    for sim in a.sims:
        for seed in a.seeds:
            cfg = f"w{a.width}_s{seed}{'_fan' if a.fan else ''}{a.tag}"
            path = OUT / f"{sim}_{cfg}.npz"
            if path.exists():
                continue
            t0 = time.time()
            if sim == "test":
                if TD is None:
                    test, tfeats = frames("test")
                    TD = Data(test, tfeats, numeric_features)
                    del tfeats
                res, tl = fit_predict(D, allrows, TD, np.arange(len(test)), seed, a.width, lrs, device, a.lam, a.fan, a.hh_drop, a.null_pred)
                save(path, "ids", test.id.to_numpy(), res)
                log(sim, cfg, f"{time.time()-t0:.0f}s", f"training loss {tl:.4f}")
                continue
            if sim in ("fsep", "blind") or sim.startswith("cold"):
                if sim.startswith("cold"):                    # cold30: labelled rows with outdoor < 30F removed from the fit and predicted (v18_cold_holdout.py)
                    hide = (train.Outdoor_Temperature.to_numpy(float) < float(sim[4:])) & np.isfinite(D.y[:, 0])
                else:                                         # forward September / fit April-September, predict January-March
                    hide = (m == 9) if sim == "fsep" else (m <= 3)
                pos = np.flatnonzero(hide)
                fit_rows = np.flatnonzero(~hide if sim != "fsep" else m <= 8)
                res, tl = fit_predict(D, fit_rows, D, pos, seed, a.width, lrs, device, a.lam, a.fan, a.hh_drop, a.null_pred)
            else:
                if sim == "trunc":
                    fold, start = assignment(train)
                    hfold = np.array([fold.get(int(h), -1) for h in hh])
                    hstart = np.array([start.get(int(h), 0) for h in hh])
                    target = (hfold >= 0) & (m < hstart)
                else:
                    joins, hidden = PARTIAL[sim]
                    members = np.array(sorted(join.index[join.isin(joins)]))
                    perm = np.random.RandomState(20261126).permutation(members)
                    fold = {int(h): i % 3 for i, h in enumerate(perm)}
                    hfold = np.array([fold.get(int(h), -1) for h in hh])
                    target = (hfold >= 0) & np.isin(m, hidden)
                pos = np.flatnonzero(target)
                res = np.zeros((len(pos), (12 if a.fan else 8) * (2 if a.null_pred else 1)), dtype="float32")
                for k in range(3):
                    hide = target & (hfold == k)
                    idx = np.flatnonzero(hide)
                    r, tl = fit_predict(D, np.flatnonzero(~hide), D, idx, seed, a.width, lrs, device, a.lam, a.fan, a.hh_drop, a.null_pred)
                    res[np.searchsorted(pos, idx)] = r
                    log(sim, cfg, "fold", k, f"{time.time()-t0:.0f}s", f"training loss {tl:.4f}")
            save(path, "pos", pos, res)
            y = D.y[pos]
            okh = np.isfinite(y[:, 0])
            z = y[okh, 0] > 0
            p = 1 / (1 + np.exp(-res[okh, 0].astype(float)))
            ll = -np.mean(np.where(z, np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1))))
            log(sim, cfg, f"{time.time()-t0:.0f}s", f"heating logloss {ll:.4f}  rate {z.mean():.3f}  mean p {p.mean():.3f}")


if __name__ == "__main__":
    main()
