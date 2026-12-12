"""One dedicated heating-occurrence BCE MLP; pure Torch, fixed training budget."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import importlib.metadata
import json
import os
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiments import v10_neural_fan_noannual as pure
from experiments import v10_heating_oof_sigmoid as decoder

OUT = ROOT/'experiments/results/optimization_v11/heating_occurrence_mlp'
CACHE = ROOT/'experiments/cache'
RECIPE = ROOT/'experiments/recipes/neural_frozen_v1.json'
FOLDS = {'april': 4, 'september': 9}
CATS = pure.CATS
sha, ah, read, save = decoder.sha, decoder.ah, decoder.read, decoder.save


class OccurrenceMLP(nn.Module):
    def __init__(self, n_numeric, counts):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(counts, [16, 8, 4]))
        self.network = nn.Sequential(nn.Linear(2*n_numeric+28, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.05),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.05),
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, numeric, categories):
        parts = [numeric]
        for j, embedding in enumerate(self.embeddings):
            ids = categories[:, j]
            if self.training and j == 0:
                ids = torch.where(torch.rand(ids.shape, device=ids.device) < .05, 0, ids)
            parts.append(embedding(ids))
        return self.network(torch.cat(parts, dim=1)).squeeze(1)


def predict(model, frame, numeric, prep, device):
    model.eval(); out = np.empty(len(frame), dtype='float32')
    with torch.inference_mode():
        for start in range(0, len(frame), 8192):
            a, c = pure.encode(frame.iloc[start:start+8192], numeric, prep)
            out[start:start+len(a)] = model(torch.from_numpy(a).to(device), torch.from_numpy(c).to(device)).sigmoid().cpu().numpy()
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
    return out


def selfcheck():
    torch.set_num_threads(2); torch.manual_seed(9021)
    frame = pd.DataFrame({'x': [1., np.nan, 3., 4.], 'household_id': [1, 1, 2, 2],
                          'schedule_code': [-1, 0, 3, 3], 'schedule_kind': [0, 1, 3, 3]})
    prep = pure.preprocess_fit(frame, ['x']); q = frame.iloc[:2].copy(); q.household_id = 999
    a, c = pure.encode(q, ['x'], prep); assert (c[:, 0] == 0).all() and a[1, 1] == 1.
    m = OccurrenceMLP(1, [len(prep[2][k])+1 for k in CATS]); m.eval()
    p = predict(m, q, ['x'], prep, torch.device('cpu'))
    restored = OccurrenceMLP(1, [len(prep[2][k])+1 for k in CATS]); restored.load_state_dict(m.state_dict())
    np.testing.assert_array_equal(predict(restored, q, ['x'], prep, torch.device('cpu')), p)
    logits = torch.tensor([0., -1., 2.]); labels = torch.tensor([0., 1., 1.])
    expected = (torch.logaddexp(torch.zeros(3), logits)-labels*logits).mean()
    torch.testing.assert_close(nn.functional.binary_cross_entropy_with_logits(logits, labels), expected)
    poison = q.assign(heating_energy=[-1e30, 1e30]); np.testing.assert_array_equal(predict(m, poison, ['x'], prep, torch.device('cpu')), p)
    return {'passed': True, 'synthetic_only': True, 'unknown_household_zero_and_numeric_missing_flags': True,
        'CPU_saved_state_eval_probabilities_exact': True, 'BCE_is_unweighted_binary_NLL': True,
        'query_target_poison_invariance': True}


def prepare():
    assert not (OUT/'plan.json').exists() and not list(OUT.glob('*/model.pt'))
    review = read(OUT/'prefit_source_review.json'); assert review['passed'] and review['source_sha256'] == sha(__file__)
    original = read(ROOT/'experiments/recipes/frozen_v4.json')['components'][decoder.KEY]
    spec = read(RECIPE); features = original['features']; assert len(features) == 139
    assert not any(c in features for c in ['year_sin', 'year_cos'])
    files = [Path(__file__), Path(pure.__file__), Path(decoder.__file__), RECIPE,
        ROOT/'experiments/recipes/frozen_v4.json', ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv', OUT/'prefit_source_review.json']
    files += [CACHE/n for n in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in FOLDS: files += list(decoder.paths(fold).values())
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'hypothesis': 'Dedicated heating BCE occurrence learning can use smooth nonlinear household/covariate interactions not optimized by the earlier shared four-target absolute-error MLP.',
        'features': features, 'categorical_features': CATS,
        'architecture': '256/128/64GELU,LayerNormfirst2,dropout.05,embeddings16/8/4,HHdropout.05;onebinarylogit;noHHprior/intercept',
        'epochs': 28, 'learning_rates': spec['learning_rates'], 'batch_size': 4096, 'seed': spec['seed'], 'cpu_threads': 2,
        'optimizer': {'name': 'AdamW', 'weight_decay': .0001, 'gradient_clip_norm': 5.},
        'loss': 'Unweighted BCEWithLogits, finite-Hfitrow label>0 only. No class balancing, other targets unused.',
        'initialization': 'Original Torch linear initialweights; finalbiaslogit(globalfiniteHfitprevalence), no household prior.',
        'preprocessing': 'Allouterfitcovariates only mean/std per numeric feature;missingimpute0afterstandardization plusflags;clip10;allmissingmean0scale1. Outerfitcatvocabunknown0.',
        'prediction': '.5originalH p+.5NN probability; originalrawq.1/.3/.5 and hurdlemedian/cap60/quarter. FanHinputs/other3targets unchanged.',
        'folds': FOLDS, 'gates': {'each_heating_delta_le': 0., 'mean_equal_month_weighted_delta_le': -.001, 'target_weight': .2},
        'failure_policy': 'AprilworseningstopsSeptember;noepochs/loss/weightrescue. Devpassrequiresnewseasonalconfirmation.',
        'device': 'mps_if_available_elseCPU;checkpointreplayrequiresrecordeddevice;no_retraining_bitwise_claim',
        'prior_history': 'Earlier4targetL1MLPHweight0, FanCE/ordinal/auxiliarymodels and mirrorednativeH/GAM are distinct rejectedmodels. DedicatedHoccurrenceBCE not previouslyfit.',
        'limitations': 'BCE not MAE; smooth NN neednotextrapolatecoldregime. Shareddevmonths adaptive; initialprevalence changes withseason.',
        'production_eligible': False, 'selfcheck': selfcheck(),
        'versions': {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}}
    save(OUT/'plan.json', plan); print('H_MLP_FROZEN', sha(OUT/'plan.json'), flush=True)


def run(fold, replay=False):
    assert not any(n in sys.modules for n in ['lightgbm', 'xgboost', 'catboost'])
    plan = read(OUT/'plan.json'); torch.set_num_threads(2)
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT/name) == digest, name
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']}
    if fold == 'september': assert read(OUT/'april/metrics.json')['heating_delta'] <= 0 and read(OUT/'april/replay.json')['passed']
    if replay:
        def forbidden(*a, **kw): raise AssertionError('AdamW fitting forbidden on replay')
        torch.optim.AdamW = forbidden
    raw = pd.read_pickle(CACHE/'train.pkl')
    parts = [pd.read_pickle(CACHE/n) for n in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(x.index) for x in parts)
    x = pd.concat([parts[0], parts[1].loc[:, ~parts[1].columns.str.startswith('future_')], parts[2]], axis=1)[plan['features']]
    fm, vm = raw.timestamp.dt.month.lt(FOLDS[fold]), raw.timestamp.dt.month.eq(FOLDS[fold])
    fit = raw.loc[fm, ['id', 'timestamp', 'heating_energy']].reset_index(drop=True)
    query = raw.loc[vm, ['id', 'timestamp']].reset_index(drop=True)
    assert fit.timestamp.max() < query.timestamp.min() and not fit.id.isin(query.id).any()
    xx, xv = x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True)
    observed = np.isfinite(fit.heating_energy.to_numpy(float)); y = fit.loc[observed, 'heating_energy'].gt(0).to_numpy('float32')
    assert set(np.unique(y)) == {0., 1.}
    numeric = [c for c in plan['features'] if c not in CATS]
    src = decoder.paths(fold); ids = query.id.to_numpy(); np.testing.assert_array_equal(ids, np.load(src['ids']))
    p, q = np.load(src['p']), np.load(src['q']); baseline = decoder.final(p, q)
    np.testing.assert_array_equal(baseline, np.load(src['baseline']))
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    contract = {'plan_sha256': sha(OUT/'plan.json'), 'fit_ids_sha256': ah(fit.loc[observed, 'id'].to_numpy()),
        'fit_binary_labels_sha256': ah(y), 'fit_design_sha256': ah(xx.to_numpy()), 'query_design_sha256': ah(xv.to_numpy()),
        'query_ids_sha256': ah(ids), 'original_p_sha256': ah(p), 'original_q_sha256': ah(q), 'device': str(device)}
    d = OUT/fold; d.mkdir(parents=True, exist_ok=True); meta = d/'manifest.json'
    if not replay:
        assert not meta.exists() and not (d/'model.pt').exists()
        started = time.monotonic(); torch.manual_seed(plan['seed'])
        if device.type == 'mps': torch.mps.manual_seed(plan['seed'])
        prep = pure.preprocess_fit(xx, numeric); means, scales, vocab = prep
        a, c = pure.encode(xx.loc[observed], numeric, prep)
        tx, tc, ty = torch.from_numpy(a).to(device), torch.from_numpy(c).to(device), torch.from_numpy(y).to(device)
        counts = [len(vocab[k])+1 for k in CATS]; model = OccurrenceMLP(len(numeric), counts).to(device)
        prevalence = float(y.astype('float64').mean()); initial_logit = float(np.log(prevalence)-np.log1p(-prevalence))
        with torch.no_grad(): model.network[-1].bias.fill_(initial_logit)
        optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rates'][0], weight_decay=.0001)
        rng = np.random.default_rng(plan['seed']); history = []
        for epoch, lr in enumerate(plan['learning_rates'], 1):
            model.train()
            for group in optimizer.param_groups: group['lr'] = lr
            order = rng.permutation(len(y)); total = 0.
            for start in range(0, len(y), 4096):
                ix = torch.from_numpy(order[start:start+4096]).to(device); optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(model(tx[ix], tc[ix]), ty[ix])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
                total += float(loss.detach().cpu())*len(ix)
            assert np.isfinite(total); history.append({'epoch': epoch, 'lr': lr, 'training_BCE': total/len(y)})
            if epoch == 1 or epoch % 5 == 0 or epoch == 28: print(fold, json.dumps(history[-1]), flush=True)
        first = predict(model, xv, numeric, prep, device)
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'n_numeric': len(numeric), 'category_counts': counts}, d/'model.pt')
        np.savez(d/'preprocessing.npz', means=means, scales=scales)
        save(d/'vocabulary.json', vocab); save(d/'training_history.json', history)
        decoder.array(d/'probability.npy', first, False)
        save(meta, {'contract': contract, 'initial_prevalence': prevalence, 'initial_logit': initial_logit,
            'artifacts': {n: sha(d/n) for n in ['model.pt', 'preprocessing.npz', 'vocabulary.json', 'training_history.json', 'probability.npy']},
            'seconds': time.monotonic()-started, 'query_labels_used_in_fit': False})
        del model, optimizer, tx, tc, ty; gc.collect()
        if device.type == 'mps': torch.mps.empty_cache()
    record = read(meta); assert record['contract'] == contract
    for name, digest in record['artifacts'].items(): assert sha(d/name) == digest, name
    checkpoint = torch.load(d/'model.pt', map_location='cpu', weights_only=True)
    model = OccurrenceMLP(checkpoint['n_numeric'], checkpoint['category_counts']).to(device); model.load_state_dict(checkpoint['state_dict'])
    with np.load(d/'preprocessing.npz') as z: prep = (z['means'], z['scales'], read(d/'vocabulary.json'))
    neural = predict(model, xv, numeric, prep, device); np.testing.assert_array_equal(neural, np.load(d/'probability.npy'))
    mixed = .5*p+.5*neural.astype('float64'); candidate = decoder.final(mixed, q)
    for name, value in [('ids', ids), ('fit_ids', fit.loc[observed, 'id'].to_numpy()), ('fit_binary_labels', y),
        ('baseline', baseline), ('mixed_probability', mixed), ('candidate', candidate)]: decoder.array(d/f'{name}.npy', value, replay)
    truth = raw.loc[vm, 'heating_energy'].to_numpy(float); valid = np.isfinite(truth)
    a, b = [float(abs(truth[valid]-values[valid]).mean()) for values in [baseline, candidate]]
    metrics = {'baseline_heating_mae': a, 'candidate_heating_mae': b, 'heating_delta': b-a,
               'weighted_delta': .2*(b-a), 'observed_rows': int(valid.sum())}
    save(d/'metrics.json', metrics)
    if replay: save(d/'replay.json', {'passed': True, 'AdamW_forbidden': True, 'checkpoint_probability_arrays_metrics_exact': True})
    if b > a or fold == 'september':
        deltas = {f: read(OUT/f/'metrics.json')['heating_delta'] for f in FOLDS if (OUT/f/'metrics.json').exists()}
        mean = .2*float(np.mean(list(deltas.values())))
        save(OUT/'selection.json', {'passed': len(deltas) == 2 and max(deltas.values()) <= 0 and mean <= -.001,
             'heating_deltas': deltas, 'mean_equal_month_weighted_delta': mean, 'production_eligible': False})
    print(fold, json.dumps(metrics), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    p.add_argument('--fold', choices=FOLDS, default='april'); args = p.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
