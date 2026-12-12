"""One fixed single-target indoor MLP replacing the existing 25% NN share.

Pure Torch process, train-only preprocessing, fixed 28-epoch schedule. This
changes task specialization and finite-label cohort, not the causal features.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
import time
for key in ['OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/indoor_specialist_mlp'
CACHE = ROOT / 'experiments/cache'
RECIPE = ROOT / 'experiments/recipes/neural_frozen_v1.json'
CATS = ['household_id', 'schedule_code', 'schedule_kind']
TARGET = 'indoor_temperature'
FOLDS = {'april': 4, 'september': 9}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)


def array(path, value, replay):
    if replay:
        np.testing.assert_array_equal(np.load(path), value)
    else:
        assert not path.exists(), path
        np.save(path, value)


def baseline_paths(fold):
    base = ROOT / 'experiments/results/neural'
    return {'ids': base / f'residual_mlp_long/{fold}_ids.npy',
            'old_neural': base / f'residual_mlp_long/{fold}_predictions.npy',
            'baseline': base / f'{fold}_frozen_v3_development.npy'}


class IndoorMLP(nn.Module):
    def __init__(self, n_numeric, counts):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, d, padding_idx=0) for n, d in zip(counts, [16, 8, 4]))
        self.household_bias = nn.Embedding(counts[0], 1, padding_idx=0)
        layers = []; size = 2 * n_numeric + 28
        for _ in range(3):
            layers.extend([nn.Linear(size, 256), nn.SiLU(), nn.LayerNorm(256), nn.Dropout(.05)])
            size = 256
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(256, 1)
        nn.init.normal_(self.head.weight, std=.005); nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.household_bias.weight)

    def forward(self, x, cats, anchor):
        ids = cats
        if self.training:
            ids = cats.clone()
            ids[:, 0] = torch.where(torch.rand(ids.shape[0], device=ids.device) < .05, 0, ids[:, 0])
        embedded = [embedding(ids[:, j]) for j, embedding in enumerate(self.embeddings)]
        h = self.network(torch.cat([x, *embedded], dim=1))
        return self.head(h).squeeze(1) + self.household_bias(ids[:, 0]).squeeze(1) + anchor


def statistics(values):
    count = np.zeros(values.shape[1], dtype=np.int64)
    total = np.zeros(values.shape[1]); square = np.zeros(values.shape[1])
    for start in range(0, len(values), 32768):
        block = values[start:start+32768].astype(np.float64)
        present = np.isfinite(block); block = np.where(present, block, 0.)
        count += present.sum(axis=0); total += block.sum(axis=0); square += (block * block).sum(axis=0)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(square, count, out=np.ones_like(total), where=count > 0) - mean * mean
    scale = np.sqrt(np.maximum(variance, 0.)); scale[scale < 1e-4] = 1.
    return mean.astype(np.float32), scale.astype(np.float32)


def encode(frame, vocab):
    return np.column_stack([pd.Categorical(frame[c], categories=vocab[c]).codes.astype(np.int64) + 1 for c in CATS])


def normalize(values, mean, scale):
    missing = ~np.isfinite(values)
    return np.concatenate([np.where(missing, 0., (values-mean)/scale).clip(-10, 10), missing], axis=1).astype(np.float32)


def anchor(frame):
    midpoint = (frame.Indoor_CoolSetpoint + frame.Indoor_HeatSetpoint) / 2
    a = frame.thermal_tau72_gain10_state.fillna(midpoint).fillna(72.).to_numpy(np.float32)
    assert np.isfinite(a).all()
    return a


def infer(model, xv, vocab, mean, scale, numeric, device):
    model.eval(); out = []
    with torch.inference_mode():
        for start in range(0, len(xv), 16384):
            part = xv.iloc[start:start+16384]
            inputs = [normalize(part[numeric].to_numpy(np.float32), mean, scale), encode(part, vocab), anchor(part)]
            pred = model(*[torch.from_numpy(a).to(device) for a in inputs])
            out.append(pred.cpu().numpy())
    result = np.concatenate(out)
    assert result.shape == (len(xv),) and np.isfinite(result).all()
    return result


def selfcheck():
    torch.set_num_threads(2); torch.manual_seed(123)
    model = IndoorMLP(2, [3, 4, 2]).eval()
    x = torch.tensor([[0., 1., 0., 0.], [2., 3., 0., 0.]])
    cats = torch.tensor([[1, 2, 1], [0, 0, 0]]); a = torch.tensor([70., 72.])
    with torch.inference_mode():
        before = model(x, cats, a); model.load_state_dict(model.state_dict()); after = model(x, cats, a)
    assert torch.equal(before, after) and torch.isfinite(after).all()
    values = np.array([[1., np.nan], [3., np.nan]], np.float32)
    mean, scale = statistics(values)
    np.testing.assert_array_equal(mean, [2., 0.]); np.testing.assert_array_equal(scale, [1., 1.])
    np.testing.assert_array_equal(normalize(values, mean, scale), [[-1., 0., 0., 1.], [1., 0., 0., 1.]])
    return {'passed': True, 'synthetic_only': True, 'missing_allmissing_statistics_and_flags': True,
            'one_output_unknown_categories_and_state_reload_exact': True, 'no_other_target_interface': True}


def prepare():
    assert not (OUT / 'plan.json').exists()
    review = read(OUT / 'prefit_source_review.json')
    assert review['passed'] and review['source_sha256'] == sha(__file__)
    spec = read(RECIPE)
    assert len(spec['features']) == 141 and spec['epochs'] == 28 and spec['categorical_features'] == CATS
    assert spec['architecture'] == {'width': 256, 'depth': 3, 'dropout': .05}
    files = [Path(__file__), RECIPE, OUT / 'prefit_source_review.json',
             ROOT / 'experiments/neural_baseline.py', ROOT / 'experiments/neural_frozen.py',
             ROOT / 'train_hvac.py', ROOT / 'experiments/feature_search.py',
             ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv']
    files += [CACHE / n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for f in FOLDS:
        files.extend(baseline_paths(f).values())
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Specializing a one-output MLP to temperature may avoid negative transfer from the existing joint 4-target loss and scaled energy heads.',
        'features': spec['features'], 'numeric_features': spec['numeric_features'], 'categorical_features': CATS,
        'architecture': spec['architecture'], 'epochs': 28, 'learning_rates': spec['learning_rates'], 'seed': 20261008,
        'optimizer': 'AdamW lr from frozen original28 schedule, weight_decay .0001, gradient clip5, batch4096',
        'preprocessing': 'All outer-fit covariates only: original float64 mean/square algorithm, zclip10+missing flags, train vocabulary unknown0. Anchor original thermal_tau72_gain10_state -> setpoint midpoint ->72.',
        'initial_intercept': 'Median finite-fit T minus anchor per household; global median for unknown or no finite own T. Household dropout.05, embedding padding0.',
        'fit_labels': 'Finite indoor_temperature only, never C/H/F labels. One-output MAE in Fahrenheit, loss scale1. Fixed28 epochs, no validation/earlystop.',
        'folds': FOLDS, 'backend': 'mps', 'cpu_threads': 2,
        'candidate': 'For households with at least one finite outer-fit T label: baseline indoor + .25*(specialistNN-originalNN); replaces existing25percent neural share. Otherwise exact baseline fallback. No clip/rounding. Other3targets unchanged.',
        'known_household_scope': 'Declared before any specialist fits/outcomes. Q4 households all appeared in training; development also contains unseen households. No support threshold, learned gate, or query-label eligibility.',
        'baseline_limitation': 'April development oldNN selected33 epochs; September28. Existing development ensemble remains unchanged. Extra-fold confirmation will use original frozen28 recipe and matching fixed models.',
        'gates': {'each_indoor_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .4},
        'failure_policy': 'April worsening stopsSeptember. No architecture/epoch/weight rescue. If dev passes separate seasonal confirmation before production.',
        'adaptive_history': 'Existing TCN, learnedRC, indoorOOFenergy, noannual, local-bias and absolute58-feature CatBoost results are known; not pristine holdouts.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT / 'plan.json', plan); print('SPECIALIST_FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    assert 'lightgbm' not in sys.modules and 'catboost' not in sys.modules
    plan = read(OUT / 'plan.json')
    for p, h in plan['source_sha256'].items():
        assert sha(ROOT / p) == h, p
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']}
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['indoor_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed'] and read(OUT / 'independent_april_audit.json')['passed']
    if replay:
        def forbidden(*args, **kwargs):
            raise AssertionError('Training forbidden on saved checkpoint replay')
        torch.optim.AdamW.step = forbidden
    raw = pd.read_pickle(CACHE / 'train.pkl')
    blocks = [pd.read_pickle(CACHE / n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(block.index.equals(raw.index) for block in blocks)
    blocks[1] = blocks[1].loc[:, ~blocks[1].columns.str.startswith('future_')]
    x = pd.concat(blocks, axis=1)[plan['features']]
    fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', 'household_id', TARGET]].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp', 'household_id']].reset_index(drop=True)
    assert fit.timestamp.max() < query.timestamp.min() and set(fit.id).isdisjoint(query.id)
    xx = x.loc[fm].reset_index(drop=True); xv = x.loc[vm].reset_index(drop=True)
    del x, blocks; gc.collect()
    observed = np.isfinite(fit[TARGET].to_numpy(float)); numeric = plan['numeric_features']
    known = query.household_id.isin(fit.loc[observed, 'household_id']).to_numpy()
    values = xx[numeric].to_numpy(np.float32); mean, scale = statistics(values)
    vocab = {c: sorted(int(v) for v in xx[c].unique()) for c in CATS}
    categories = encode(xx, vocab); counts = [len(vocab[c])+1 for c in CATS]
    aa = anchor(xx); yy = fit.loc[observed, TARGET].to_numpy(np.float32)
    residual = yy - aa[observed]; cc = categories[observed]
    bias = np.full((counts[0], 1), np.median(residual), dtype=np.float32)
    for k in range(1, counts[0]):
        own = residual[cc[:, 0] == k]
        if len(own): bias[k, 0] = np.median(own)
    paths = baseline_paths(fold); ids = query.id.to_numpy()
    np.testing.assert_array_equal(ids, np.load(paths['ids']))
    baseline = np.load(paths['baseline'])[:, 0].astype(np.float64)
    old_nn = np.load(paths['old_neural'])[:, 0].astype(np.float64)
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fold': fold,
        'fit_ids_sha256': ah(fit.id.to_numpy()), 'fit_observed_ids_sha256': ah(fit.loc[observed, 'id'].to_numpy()),
        'fit_T_sha256': ah(yy), 'fit_features_sha256': ah(xx.to_numpy()), 'query_features_sha256': ah(xv.to_numpy()),
        'feature_dtypes': [str(xx[c].dtype) for c in xx], 'query_ids_sha256': ah(ids),
        'mean_sha256': ah(mean), 'scale_sha256': ah(scale), 'initial_bias_sha256': ah(bias),
        'vocabulary': vocab, 'counts': counts, 'baseline_sha256': ah(baseline), 'old_nn_sha256': ah(old_nn),
        'known_household_mask_sha256': ah(known)}
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); device = torch.device('mps'); assert torch.backends.mps.is_available()
    if not replay:
        assert not (d / 'model.pt').exists() and not (d / 'manifest.json').exists()
        torch.manual_seed(plan['seed']); torch.mps.manual_seed(plan['seed'])
        model = IndoorMLP(len(numeric), counts).to(device)
        with torch.no_grad(): model.household_bias.weight.copy_(torch.from_numpy(bias).to(device))
        train_inputs = [normalize(values[observed], mean, scale), cc, aa[observed], yy]
        tx, tc, ta, ty = [torch.from_numpy(a).to(device) for a in train_inputs]
        optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rates'][0], weight_decay=.0001)
        rng = np.random.default_rng(plan['seed']); history = []; start = time.monotonic()
        for epoch, lr in enumerate(plan['learning_rates'], 1):
            model.train(); total = 0.; seen = 0
            for group in optimizer.param_groups: group['lr'] = lr
            order = rng.permutation(len(yy))
            for first in range(0, len(order), 4096):
                ix = torch.from_numpy(order[first:first+4096]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = (model(tx[ix], tc[ix], ta[ix])-ty[ix]).abs().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step(); total += float(loss.detach().cpu()) * len(ix); seen += len(ix)
            assert np.isfinite(total)
            history.append({'epoch': epoch, 'learning_rate': lr, 'training_mae': total/seen})
            if epoch == 1 or epoch % 5 == 0 or epoch == 28:
                print(fold, epoch, total/seen, flush=True)
        first_prediction = infer(model, xv, vocab, mean, scale, numeric, device)
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'n_numeric': len(numeric), 'counts': counts}, d / 'model.pt')
        np.savez(d / 'preprocessing.npz', mean=mean, scale=scale, initial_bias=bias)
        save(d / 'vocabulary.json', vocab); save(d / 'training_history.json', history)
        save(d / 'manifest.json', {'contract': contract, 'model_sha256': sha(d / 'model.pt'),
            'first_prediction_sha256': ah(first_prediction), 'backend': 'mps', 'seconds': time.monotonic()-start,
            'retraining_bitwise_determinism_claimed': False,
            'artifacts': {n: sha(d / n) for n in ['model.pt', 'preprocessing.npz', 'vocabulary.json', 'training_history.json']}})
        del model, optimizer, tx, tc, ta, ty; gc.collect(); torch.mps.empty_cache()
    manifest = read(d / 'manifest.json'); assert manifest['contract'] == contract
    for name, h in manifest['artifacts'].items(): assert sha(d / name) == h
    state = torch.load(d / 'model.pt', map_location='cpu', weights_only=True)
    assert state['counts'] == counts and state['n_numeric'] == len(numeric)
    model = IndoorMLP(len(numeric), counts).to(device); model.load_state_dict(state['state_dict'])
    prediction = infer(model, xv, vocab, mean, scale, numeric, device)
    assert ah(prediction) == manifest['first_prediction_sha256']
    candidate = baseline.copy()
    candidate[known] += .25 * (prediction[known].astype(np.float64)-old_nn[known])
    for name, v in [('ids', ids), ('fit_ids', fit.id.to_numpy()), ('fit_observed_ids', fit.loc[observed, 'id'].to_numpy()),
                    ('fit_T', yy), ('known_household', known), ('baseline', baseline), ('old_nn', old_nn), ('new_nn', prediction), ('candidate', candidate)]:
        array(d / f'{name}.npy', v, replay)
    truth = raw.loc[vm, TARGET].to_numpy(float); mask = np.isfinite(truth)
    b = float(np.abs(truth[mask]-baseline[mask]).mean()); c = float(np.abs(truth[mask]-candidate[mask]).mean())
    metrics = {'baseline_indoor_mae': b, 'candidate_indoor_mae': c, 'indoor_delta': c-b, 'weighted_delta': .4*(c-b),
        'old_nn_mae': float(np.abs(truth[mask]-old_nn[mask]).mean()),
        'new_nn_mae': float(np.abs(truth[mask]-prediction[mask]).mean()), 'observed_rows': int(mask.sum()),
        'known_household_rows': int(known.sum()), 'unseen_exact_baseline': bool(np.array_equal(candidate[~known], baseline[~known]))}
    save(d / 'metrics.json', metrics)
    if replay: save(d / 'replay.json', {'passed': True, 'optimizer_step_forbidden': True, 'all_predictions_metrics_exact': True})
    if c > b or fold == 'september':
        results = {f: read(OUT / f / 'metrics.json')['indoor_delta'] for f in FOLDS if (OUT / f / 'metrics.json').exists()}
        value = .4 * float(np.mean(list(results.values())))
        save(OUT / 'selection.json', {'passed': len(results) == 2 and max(results.values()) <= 0 and value <= -.001,
            'deltas': results, 'mean_equal_month_weighted_delta': value, 'production_eligible': False})
    print(fold, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); a = p.parse_args()
    if a.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif a.mode == 'prepare': prepare()
    else: run(a.fold, replay=a.mode == 'replay')
