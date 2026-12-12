"""One fixed household-prior CE fan distribution, pooled with accepted S10.

Pure Torch process: no LightGBM imports. Fixed epochs, train-only preprocessing,
quarter-unit labels, a fixed fit-only household logit offset, and 25% NN +75% S10 CDF.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/optimization_v10/neural_fan_hh_bias'
CACHE = ROOT/'experiments/cache'
POOL = ROOT/'experiments/results/optimization_v9/distribution_pool'
FOUR = ROOT/'experiments/results/optimization_v7/fan_four_mass/development'
S10 = ROOT/'experiments/results/optimization_v10/fan_half_hour'
BASE = ROOT/'experiments/results/hurdle/base'
CATS = ['household_id', 'schedule_code', 'schedule_kind']
GRID = np.arange(121, dtype=float)/4


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert json.loads(path.read_text()) == obj, f'Immutable result changed: {path}'
    else:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def array(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        np.testing.assert_array_equal(np.load(path), x)
    else:
        np.save(path, x)


def quantile_cdf(q, levels, x, right):
    # Integrate each linear quantile segment, including zero-width atoms.
    knots = np.column_stack([np.zeros(len(q)), np.sort(q.clip(0, 30), axis=1), np.full(len(q), 30.)])
    da = np.diff([0., *levels, 1.])
    result = np.zeros_like(x)
    for j, mass in enumerate(da):
        lo, hi = knots[:, j, None], knots[:, j+1, None]
        width = hi-lo
        frac = np.divide(x-lo, width, out=np.zeros_like(x), where=width > 0).clip(0, 1)
        atom = (x >= lo) if right else (x > lo)
        result += mass*np.where(width > 0, frac, atom)
    return result


def mix_median(bp, bq, p, q, neural, neural_weight=.25):
    result = np.empty(len(p))
    for start in range(0, len(p), 1500):
        sl = slice(start, start+1500)
        nbp, nbq, np4, nq, pn = bp[sl], bq[sl], p[sl], q[sl], neural[sl].astype(float)
        pn /= pn.sum(axis=1, keepdims=True)
        cum = pn.cumsum(axis=1)
        n = len(pn)
        x = np.sort(np.column_stack([np.broadcast_to(GRID, (n, 121)), nbq.clip(0, 30), nq.clip(0, 30)]), axis=1)
        rows = np.arange(n)[:, None]
        def evaluate(right):
            indicator = (lambda a: x >= a) if right else (lambda a: x > a)
            base = (1-nbp[:, None])*indicator(0)+nbp[:, None]*quantile_cdf(nbq, [.1, .3, .5], x, right)
            four = np4[:, 0, None]*indicator(0)+np4[:, 1, None]*indicator(5)+np4[:, 3, None]*indicator(30)
            four += np4[:, 2, None]*quantile_cdf(nq, [.1, .3, .5, .7, .9], x, right)
            index = (np.floor(x*4) if right else np.ceil(x*4)-1).astype(int)
            discrete = np.where(index < 0, 0., cum[rows, index.clip(0, 120)])
            return (1-neural_weight)*(.25*base+.75*four)+neural_weight*discrete
        fr, fl = evaluate(True), evaluate(False)
        assert (fr[:, -1] >= .5).all()
        ix = np.argmax(fr >= .5, axis=1); previous = np.maximum(0, ix-1); r = np.arange(n)
        lo, hi = x[r, previous], x[r, ix]
        flo, fhi = fr[r, previous], fl[r, ix]
        fraction = np.divide(.5-flo, fhi-flo, out=np.zeros(n), where=fhi > flo).clip(0, 1)
        interpolate = (ix > 0) & (fhi >= .5) & (fhi > flo)
        result[sl] = np.where(interpolate, lo+fraction*(hi-lo), hi)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 30)).all()
    return result


class DistributionMLP(nn.Module):
    def __init__(self, n_numeric, counts):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(counts, [16, 8, 4]))
        self.network = nn.Sequential(nn.Linear(2*n_numeric+28, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.05),
                                     nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.05),
                                     nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 121))
        self.register_buffer('household_logit_offset', torch.zeros((counts[0],121), dtype=torch.float32))

    def forward(self, numeric, categories):
        parts = [numeric]
        for j, embedding in enumerate(self.embeddings):
            ids = categories[:, j]
            if self.training and j == 0:
                ids = torch.where(torch.rand(ids.shape, device=ids.device) < .05, 0, ids)
            if j == 0:
                household_ids = ids
            parts.append(embedding(ids))
        return self.network(torch.cat(parts, dim=1)) + self.household_logit_offset[household_ids]


def preprocess_fit(x, numeric):
    values = x[numeric].to_numpy(dtype='float32', copy=True)
    values[~np.isfinite(values)] = np.nan
    means = np.nanmean(values, axis=0); scales = np.nanstd(values, axis=0)
    means = np.nan_to_num(means, nan=0.); scales = np.where(np.isfinite(scales) & (scales > 1e-6), scales, 1.)
    vocab = {c: sorted(x[c].dropna().unique().tolist()) for c in CATS}
    return means.astype('float32'), scales.astype('float32'), vocab


def encode(x, numeric, prep):
    means, scales, vocab = prep
    values = x[numeric].to_numpy(dtype='float32', copy=True)
    missing = ~np.isfinite(values)
    normalized = ((values-means)/scales).clip(-10, 10)
    normalized[missing] = 0
    features = np.concatenate([normalized, missing.astype('float32')], axis=1)
    categories = np.column_stack([x[c].astype(object).map({v: i+1 for i, v in enumerate(vocab[c])}).fillna(0).to_numpy(dtype='int64') for c in CATS])
    assert np.isfinite(features).all()
    return features, categories


def predict(model, x, numeric, prep, device):
    model.eval(); values = np.empty((len(x), 121), dtype='float32')
    with torch.inference_mode():
        for start in range(0, len(x), 8192):
            a, c = encode(x.iloc[start:start+8192], numeric, prep)
            values[start:start+len(a)] = model(torch.from_numpy(a).to(device), torch.from_numpy(c).to(device)).softmax(1).cpu().numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    assert (values <= 1).all()
    np.testing.assert_allclose(values.sum(1), 1, atol=1e-5, rtol=0)
    return values


def distribution_loss(logits, labels):
    """Unweighted121-class CE, identical objective to the original v9 NN."""
    return nn.functional.cross_entropy(logits, labels)


def household_prior(fit, vocabulary):
    """Direct supervised parameters from this outer fit, never held targets."""
    observed = np.isfinite(fit.fan_energy.to_numpy())
    y = fit.loc[observed, 'fan_energy'].to_numpy(dtype=float)
    assert len(y) and ((y >= 0) & (y <= 30)).all() and np.equal(y*4, np.rint(y*4)).all()
    label = np.rint(y*4).astype('int64')
    household = fit.loc[observed, 'household_id'].map({v:i+1 for i,v in enumerate(vocabulary)}).fillna(0).to_numpy(dtype='int64')
    counts = np.zeros((len(vocabulary)+1,121), dtype='int64')
    np.add.at(counts, (household,label), 1)
    global_counts = np.bincount(label, minlength=121)
    global_prior = (global_counts+1.)/(len(y)+121.)
    n = counts.sum(axis=1)
    prior = (counts+128.*global_prior[None,:])/(n[:,None]+128.)
    prior[0] = global_prior
    center = lambda a:a-a.mean(axis=-1,keepdims=True)
    offset = center(np.log(prior))-center(np.log(global_prior))
    offset[n==0] = 0.; offset[0] = 0.
    offset = offset.astype('float32')
    assert np.isfinite(offset).all() and np.isfinite(prior).all() and (prior > 0).all()
    np.testing.assert_allclose(prior.sum(1),1.,rtol=0,atol=1e-14)
    np.testing.assert_allclose(offset.mean(1),0.,rtol=0,atol=1e-6)
    return {'global_counts':global_counts, 'household_counts':counts, 'household_n':n,
            'global_prior':global_prior, 'household_prior':prior, 'offset':offset}


def offset_selfcheck():
    import ast
    torch.set_num_threads(2)
    fit = pd.DataFrame({'household_id':[1,1,2,2,2,3], 'fan_energy':[30.,30.,0.,5.,5.,np.nan]})
    table = household_prior(fit,[1,2,3])
    np.testing.assert_array_equal(table['household_n'],[0,2,3,0])
    np.testing.assert_array_equal(table['offset'][[0,3]],np.zeros((2,121)))
    assert table['global_counts'].sum()==5 and table['global_counts'][120]==2
    np.testing.assert_allclose(table['household_prior'][1],(table['household_counts'][1]+128*table['global_prior'])/130,rtol=0,atol=0)
    # Existing architecture and all original parameter RNG draws are unchanged.
    tree=ast.parse((ROOT/'experiments/v9_neural_fan_distribution.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DistributionMLP')
    ns={'nn':nn,'torch':torch}; exec(compile(ast.Module(body=[cls],type_ignores=[]),'<frozen-v9-class>','exec'),ns)
    torch.manual_seed(20261015); old=ns['DistributionMLP'](138,[4,3,2]); old_rng=torch.get_rng_state().clone()
    torch.manual_seed(20261015); new=DistributionMLP(138,[4,3,2]); new_rng=torch.get_rng_state().clone()
    np.testing.assert_array_equal(old_rng.numpy(),new_rng.numpy())
    for key,value in old.state_dict().items():torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
    assert 'household_logit_offset' not in dict(new.named_parameters())
    numeric=torch.zeros((1000,276)); categories=torch.ones((1000,3),dtype=torch.long)
    old.train();new.train()
    torch.manual_seed(7); a=old(numeric,categories); state_a=torch.get_rng_state().clone()
    torch.manual_seed(7); b=new(numeric,categories); state_b=torch.get_rng_state().clone()
    torch.testing.assert_close(a,b,rtol=0,atol=0);torch.testing.assert_close(state_a,state_b,rtol=0,atol=0)
    new.household_logit_offset.copy_(torch.from_numpy(table['offset']))
    captured={}
    hook1=new.embeddings[0].register_forward_pre_hook(lambda module,args:captured.update({'hh':args[0].clone()}))
    hook2=new.network.register_forward_hook(lambda module,args,value:captured.update({'trunk':value.clone()}))
    torch.manual_seed(7); actual=new(numeric,categories)
    assert (captured['hh']==0).any() and (captured['hh']==1).any()
    torch.testing.assert_close(actual,captured['trunk']+new.household_logit_offset[captured['hh']],rtol=0,atol=0)
    hook1.remove();hook2.remove()
    new.eval(); categories[:,0]=0
    torch.testing.assert_close(new(numeric,categories),new.network(torch.cat([numeric,*[emb(categories[:,j]) for j,emb in enumerate(new.embeddings)]],dim=1)),rtol=0,atol=0)
    assert torch.isfinite(new(numeric,categories).softmax(1)).all()
    return {'fit_only_count_formula':True,'unknown_and_zero_observed_offset_exact_zero':True,
            'original_parameter_initialization_and_RNG_state_exact':True,
            'zero_offset_train_forward_and_RNG_state_exact':True,'offset_buffer_nontrainable':True,
            'shared_HH_dropout_mask_empirically_exact':True,'unknown_global_context_path_exact':True}


def selfcheck():
    z = torch.zeros((3,121), dtype=torch.float64, requires_grad=True)
    loss = distribution_loss(z, torch.tensor([0,20,120])); loss.backward()
    np.testing.assert_allclose(float(loss.detach()), np.log(121.), rtol=0, atol=1e-14)
    assert torch.isfinite(z.grad).all()
    n = 6; p = np.tile([0., 0., 1., 0.], (n, 1)); bp = np.ones(n)
    bq = np.tile(np.array([.1, .3, .5])*30, (n, 1)); q = np.tile(np.array([.1, .3, .5, .7, .9])*30, (n, 1))
    neural = np.zeros((n, 121)); neural[np.arange(n), [0, 4, 20, 40, 119, 120]] = 1
    np.testing.assert_allclose(mix_median(bp, bq, p, q, neural, 0), 15., atol=1e-12)
    np.testing.assert_array_equal(mix_median(bp, bq, p, q, neural, 1), [0., 1., 5., 10., 29.75, 30.])
    # 75% Uniform(0,30),25% atom: analytic median is the atom clipped to [10,20].
    atom = np.array([0., 1., 5., 10., 29.75, 30.])
    expected = np.where(atom < 10, 10., np.where(atom > 20, 20., atom))
    np.testing.assert_allclose(mix_median(bp, bq, p, q, neural), expected, atol=1e-12)
    qflat = np.full((1, 3), 5.); x = np.array([[0., 5., 30.]])
    np.testing.assert_allclose(quantile_cdf(qflat, [.1, .3, .5], x, True), [[0., .5, 1.]])
    np.testing.assert_allclose(quantile_cdf(qflat, [.1, .3, .5], x, False), [[0., .1, 1.]])
    train = pd.DataFrame({'x': [1., np.nan, 3.], 'household_id': [1, 1, 2], 'schedule_code': [1, 2, 1], 'schedule_kind': [0, 0, 0]})
    prep = preprocess_fit(train, ['x'])
    query = train.iloc[:1].copy(); query.household_id = 99; query.x = np.nan
    a, c = encode(query, ['x'], prep)
    np.testing.assert_array_equal(a, [[0., 1.]])
    assert c[0, 0] == 0
    return {'household_offset':offset_selfcheck(), 'uniform_plus_point_atom_analytic': True, 'weight_endpoints': True, 'flat_quantile_atoms': True,
            'uniform_class_CE_log121': True, 'crossentropy_gradient_finite': True,
            'train_only_preprocessing': True, 'unknown_category_and_missing_numeric': True}


def prepare():
    if not (OUT/'plan.json').exists():
        assert not list(OUT.glob('*/model.pt')) and not list(OUT.glob('*/metrics.json'))
    assert json.loads((S10/'confirmation/acceptance.json').read_text())['production_eligible']
    spec = json.loads((ROOT/'experiments/recipes/neural_frozen_v1.json').read_text())
    assert len(spec['features']) == 141 and len(spec['numeric_features']) == 138
    files = [Path(__file__), ROOT/'experiments/v10_confirm_neural_hh_bias.py', ROOT/'experiments/v9_neural_fan_distribution.py', ROOT/'experiments/recipes/neural_frozen_v1.json', POOL/'plan.json', POOL/'confirmation/acceptance.json', S10/'plan.json', S10/'confirmation/acceptance.json', S10/'confirmation/independent_audit.json']
    files += [CACHE/f for f in ['train.pkl', 'train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    for fold in ['april', 'september']:
        files += [FOUR/fold/(n+'.npy') for n in ['ids', 'probability', 'quantiles']]
        files += [BASE/f'{fold}_id.npy']
        files += [BASE/f'{fold}_fan_energy_{n}.npy' for n in ['probability', 'quantiles']]
        files += [S10/'development'/fold/(name+'.npy') for name in ['ids','probability','candidate']]
    plan = {'hypothesis': 'A fixed outer-fit household class-prior logit shortcut may improve policy extrapolation; integrated in advance with S10, not S09. Existing fit-only evidence does not show broad constant-policy underfitting, so expected benefit is conservative.',
            'features': spec['features'], 'numeric_features': spec['numeric_features'], 'categories': CATS,
            'support': GRID.tolist(), 'loss': 'Unweighted121class crossentropy; finite fan fitting labels only; no auxiliary target or ordinal term',
            'initial_output_bias': 'Original center(log(global observed fit counts+1)); original RNG draws unchanged. Fixed HH offset adds center(log((HHcounts+128*pi_global)/(HHn+128)))-center(log(pi_global)); pi_global=(globalcounts+1)/(N+121).',
            'household_offset': {'smoothing':128., 'trainable':False, 'unknown_row':0, 'unknown_and_no_observed_label_rows':'exact zero', 'same_HH_dropout_mask_as_embedding':True, 'centering':'class mean; float64 then float32 buffer', 'global_prior_pseudocount_per_class':1.},
            'prior_provenance':'Only finite outer-fit fan labels; full and observed fit ID/label/HH hashes, exact count/prior/offset NPZ, checkpoint nontrainable buffer, manifest per-array hashes. Saved replay rebuilds counts from the same fit and verifies them before prediction. Q1 reuses the hash-verified winter buffer and tables.',
            'architecture': '256/128/64 GELU MLP; LayerNorm first2; dropout.05; embeddings16/8/4; household dropout.05',
            'seed': 20261015, 'epochs': 28, 'learning_rates': spec['learning_rates'], 'batch_size': 4096,
            'prediction_batch_size': 8192, 'optimizer': 'AdamW, weight_decay=.0001, gradient_norm_clip=5',
            'normalization': 'Fit covariates only: nanmean/nanstd, scale floor1e-6->1, clip+-10, missing->0 plus missing indicator; vocab from fit only; unseen0',
            'neural_CDF_weight': .25, 'baseline_CDF_weight': .75,
            'baseline': 'Current accepted S10 CDF:25%base+75%half-hour-parity four-state; original positive quantiles and tails. Sole candidate is25%newNN+75%S10. All acceptance scores compare S10.',
            'median': 'Exact union of neural quarter-grid atoms and old continuous-CDF knots, then nearest.25',
            'candidate_count': 1, 'early_stopping': False, 'development': {'april': 4, 'september': 9},
            'gates': {'each_fan_delta_le': 0., 'mean_weighted_delta_le': -.001},
            'early_failure': 'Reject after April if nonworse condition fails; do not fit September or rescue weight/epochs.',
            'confirmation': 'Only after gates and saved-checkpoint replay: separately freeze4forwardfolds+winter and same-modelQ1; forwardmean<0,>=3improve,eachdelta<=.01,winter<=0,Q1<0,eachmonth<=.01.',
            'prior_evidence': 'v9CE/ordinal/auxiliary/noannual NN rejected on winter. Fit-only existingNN diagnostic shows nearly-always30 households already fitted; this is a new fixed shortcut and predeclaredS10integration, not a claim of solely offset causal effect. Reused months remain adaptive evidence.',
            'device': 'MPS if available, otherwise CPU; pureTorch process; CPU2threads; no LightGBM imports',
            'replay': 'Same device and batch slicing must reproduce probability arrays and rounded candidate exactly. No claim of bitwise reproducibility of retraining.',
            'validation_labels_for_fit': False, 'test_or_submission_before_confirmation': False,
            'selfcheck': selfcheck(), 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
            'versions': {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}}
    path = OUT/'plan.json'
    plan['declared_utc'] = json.loads(path.read_text())['declared_utc'] if path.exists() else datetime.now(timezone.utc).isoformat()
    save(path, plan)
    print(json.dumps({'prepared': True, 'plan_sha256': sha(path), 'selfcheck': plan['selfcheck']}), flush=True)


def fit_predict(fit, valid_ids, x, xv, plan, folder, replay):
    numeric = plan['numeric_features']; device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    observed = np.isfinite(fit.fan_energy.to_numpy()); y = fit.loc[observed, 'fan_energy'].to_numpy()
    assert ((y >= 0) & (y <= 30)).all() and np.equal(y*4, np.rint(y*4)).all()
    contract = {'fit_ids_sha256': ah(fit.id.to_numpy()), 'fit_households_sha256':ah(fit.household_id.to_numpy()), 'fit_labels_sha256': ah(fit.fan_energy.to_numpy()),
                'observed_fit_ids_sha256': ah(fit.loc[observed, 'id'].to_numpy()), 'evaluation_ids_sha256': ah(valid_ids),
                'plan_sha256': sha(OUT/'plan.json'), 'device': str(device), 'training_rows': len(y)}
    folder.mkdir(parents=True, exist_ok=True); meta = folder/'manifest.json'
    if meta.exists():
        record = json.loads(meta.read_text()); assert record['contract'] == contract
        for name, digest in record['artifacts'].items():
            assert sha(folder/name) == digest
    else:
        assert not replay and not (folder/'model.pt').exists(), 'No implicit fit or overwrite on incomplete checkpoint'
        started = time.monotonic(); torch.manual_seed(plan['seed'])
        if device.type == 'mps':
            torch.mps.manual_seed(plan['seed'])
        prep = preprocess_fit(x, numeric); means, scales, vocab = prep
        prior_table = household_prior(fit, vocab['household_id'])
        a, c = encode(x.loc[observed], numeric, prep)
        tx, tc, ty = torch.from_numpy(a).to(device), torch.from_numpy(c).to(device), torch.from_numpy(np.rint(y*4).astype('int64')).to(device)
        counts = [len(vocab[col])+1 for col in CATS]
        model = DistributionMLP(len(numeric), counts).to(device)
        model.household_logit_offset.copy_(torch.from_numpy(prior_table['offset']).to(device))
        prior = np.log(np.bincount(np.rint(y*4).astype(int), minlength=121)+1.); prior -= prior.mean()
        with torch.no_grad():
            model.network[-1].bias.copy_(torch.from_numpy(prior.astype('float32')).to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rates'][0], weight_decay=.0001)
        rng = np.random.default_rng(plan['seed']); history = []
        for epoch, lr in enumerate(plan['learning_rates'], 1):
            model.train()
            for group in optimizer.param_groups:
                group['lr'] = lr
            order = rng.permutation(len(y)); total = 0.
            for start in range(0, len(y), plan['batch_size']):
                ix = torch.from_numpy(order[start:start+plan['batch_size']]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = distribution_loss(model(tx[ix], tc[ix]), ty[ix])
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
                total += float(loss.detach().cpu())*len(ix)
            assert np.isfinite(total)
            history.append({'epoch': epoch, 'lr': lr, 'training_crossentropy': total/len(y)})
            if epoch == 1 or epoch % 5 == 0 or epoch == plan['epochs']:
                print(json.dumps({'fold': folder.name, **history[-1]}), flush=True)
        original = predict(model, xv, numeric, prep, device)
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'n_numeric': len(numeric), 'category_counts': counts}, folder/'model.pt')
        np.savez(folder/'preprocessing.npz', means=means, scales=scales)
        np.savez(folder/'household_prior.npz', **prior_table)
        save(folder/'vocabulary.json', vocab); save(folder/'training_history.json', history)
        array(folder/'probability.npy', original)
        save(meta, {'contract': contract, 'artifacts': {n: sha(folder/n) for n in ['model.pt', 'preprocessing.npz', 'household_prior.npz', 'vocabulary.json', 'training_history.json', 'probability.npy']},
                    'prior_array_sha256':{name:ah(v) for name,v in prior_table.items()}, 'prior_smoothing':128., 'offset_trainable':False,
                    'seconds': time.monotonic()-started, 'validation_used_in_fit': False})
        del model, optimizer, tx, tc, ty, a, c; gc.collect()
        if device.type == 'mps':
            torch.mps.empty_cache()
    checkpoint = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
    model = DistributionMLP(checkpoint['n_numeric'], checkpoint['category_counts']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    with np.load(folder/'preprocessing.npz') as z:
        prep = (z['means'].copy(), z['scales'].copy(), json.loads((folder/'vocabulary.json').read_text()))
    prior_check = household_prior(fit,prep[2]['household_id'])
    with np.load(folder/'household_prior.npz') as z:
        assert set(z.files)==set(prior_check)
        for name,value in prior_check.items():
            np.testing.assert_array_equal(z[name],value)
            assert ah(value)==json.loads(meta.read_text())['prior_array_sha256'][name]
        np.testing.assert_array_equal(model.household_logit_offset.detach().cpu().numpy(),z['offset'])
    result = predict(model, xv, numeric, prep, device)
    np.testing.assert_array_equal(result, np.load(folder/'probability.npy'))
    del model, checkpoint; gc.collect()
    if device.type == 'mps':
        torch.mps.empty_cache()
    return result


def run(replay=False):
    assert 'lightgbm' not in sys.modules, 'Pure Torch runtime required'
    torch.set_num_threads(2)
    plan = json.loads((OUT/'plan.json').read_text())
    assert plan['versions'] == {'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT/path) == digest, path
    assert len(plan['learning_rates']) == plan['epochs'] == 28
    if replay:
        def forbidden(*args, **kwargs):
            raise RuntimeError('Checkpoint replay forbids fitting')
        torch.optim.AdamW = forbidden
    raw = pd.read_pickle(CACHE/'train.pkl')
    x = pd.read_pickle(CACHE/'train_features.pkl'); extra = pd.read_pickle(CACHE/'extra_features_train.pkl'); thermal = pd.read_pickle(CACHE/'thermal_features_train.pkl')
    assert raw.index.equals(x.index) and x.index.equals(extra.index) and x.index.equals(thermal.index)
    x = pd.concat([x, extra.loc[:, ~extra.columns.str.startswith('future_')], thermal], axis=1)
    del extra, thermal
    assert list(x.columns) == plan['features']
    reports = {}
    for fold, month in plan['development'].items():
        fm, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
        fit = raw.loc[fm, ['id', 'household_id', 'fan_energy']].reset_index(drop=True); valid = raw.loc[vm].reset_index(drop=True)
        np.testing.assert_array_equal(np.load(FOUR/fold/'ids.npy'), valid.id.to_numpy())
        np.testing.assert_array_equal(np.load(BASE/f'{fold}_id.npy'), valid.id.to_numpy())
        folder = OUT/fold
        prob = fit_predict(fit, valid.id.to_numpy(), x.loc[fm].reset_index(drop=True), x.loc[vm].reset_index(drop=True), plan, folder, replay)
        bp = np.load(BASE/f'{fold}_fan_energy_probability.npy'); bq = np.load(BASE/f'{fold}_fan_energy_quantiles.npy')
        np.testing.assert_array_equal(np.load(S10/'development'/fold/'ids.npy'), valid.id.to_numpy())
        p = np.load(S10/'development'/fold/'probability.npy'); q = np.load(FOUR/fold/'quantiles.npy')
        baseline = np.load(S10/'development'/fold/'candidate.npy')
        np.testing.assert_array_equal(np.rint(mix_median(bp, bq, p, q, prob, 0)*4)/4, baseline)
        candidate = np.rint(mix_median(bp, bq, p, q, prob)*4)/4
        y = valid.fan_energy.to_numpy(dtype=float); observed = np.isfinite(y)
        before, after = [float(np.abs(y[observed]-v[observed]).mean()) for v in [baseline, candidate]]
        standalone = GRID[np.argmax(prob.cumsum(1) >= .5, axis=1)]
        report = {'fold': fold, 'observed_rows': int(observed.sum()), 'baseline_mae': before, 'candidate_mae': after,
                  'fan_delta': after-before, 'weighted_delta': .2*(after-before),
                  'neural_standalone_mae_diagnostic_only': float(np.abs(y[observed]-standalone[observed]).mean()),
                  'plan_sha256': sha(OUT/'plan.json'), 'checkpoint_reload_probabilities_exact': True}
        array(folder/'ids.npy', valid.id.to_numpy()); array(folder/'baseline.npy', baseline); array(folder/'candidate.npy', candidate)
        save(folder/'metrics.json', report); reports[fold] = report
        print(json.dumps(report), flush=True)
        if fold == 'april' and after > before:
            save(OUT/'selection.json', {'passed': False, 'reason': 'April nonworse gate failed', 'september_trained': False, 'plan_sha256': sha(OUT/'plan.json')})
            if replay:
                save(OUT/'replay_audit.json', {'passed': True, 'training_calls_forbidden': True, 'folds': ['april'], 'exact_probability_and_candidate_arrays': True})
            return
    deltas = [r['fan_delta'] for r in reports.values()]
    gates = {'both_nonworse': all(v <= 0 for v in deltas), 'mean_weighted_le_minus001': .2*float(np.mean(deltas)) <= -.001}
    save(OUT/'selection.json', {'passed': all(gates.values()), 'gates': gates, 'deltas': deltas,
                              'mean_weighted_delta': .2*float(np.mean(deltas)), 'plan_sha256': sha(OUT/'plan.json')})
    if replay:
        save(OUT/'replay_audit.json', {'passed': True, 'training_calls_forbidden': True, 'folds': list(reports), 'exact_probability_and_candidate_arrays': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'prepare', 'run', 'replay'])
    args = parser.parse_args()
    if args.mode == 'selfcheck':
        print(json.dumps(selfcheck(), indent=2))
    elif args.mode == 'prepare':
        prepare()
    else:
        run(args.mode == 'replay')
