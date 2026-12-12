"""Joint-owned fixed HH-prior neural components; pure Torch subprocess.

Explicit new confirmation contract/output paths. The rejected standalone
parent is read only; its fixed architecture, fit recipe and RNG draws persist.
"""
from pathlib import Path
import argparse
import gc
import importlib.metadata
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_neural_fan_hh_bias as m
import numpy as np
import pandas as pd
import torch

OUT = ROOT / 'experiments/results/optimization_v10/neural_conditional_joint/confirmation'
FOLDS = {'march': 3, 'may': 5, 'july': 7, 'august': 8}


def verify():
    assert 'lightgbm' not in sys.modules
    plan = json.loads((OUT / 'plan.json').read_text())
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy', 'pandas', 'torch']}
    for path, digest in plan['source_sha256'].items(): assert m.sha(ROOT / path) == digest, path
    assert json.loads((OUT.parent / 'initial_acceptance.json').read_text())['initial_gates_passed']
    return plan, json.loads((m.OUT / 'plan.json').read_text())


def load_features():
    raw = pd.read_pickle(m.CACHE / 'train.pkl')
    parts = [pd.read_pickle(m.CACHE / name) for name in ['train_features.pkl', 'extra_features_train.pkl', 'thermal_features_train.pkl']]
    assert all(raw.index.equals(p.index) for p in parts)
    parts[1] = parts[1].loc[:, ~parts[1].columns.str.startswith('future_')]
    return raw, pd.concat(parts, axis=1)


def fit_predict(fit, ids, x, xv, spec, folder, replay):
    numeric = spec['numeric_features']; device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    observed = np.isfinite(fit.fan_energy.to_numpy()); y = fit.loc[observed, 'fan_energy'].to_numpy()
    assert ((y >= 0) & (y <= 30)).all() and np.equal(y * 4, np.rint(y * 4)).all()
    contract = {'confirmation_plan_sha256': m.sha(OUT / 'plan.json'), 'component_spec_sha256': m.sha(m.OUT / 'plan.json'),
        'fit_ids_sha256': m.ah(fit.id.to_numpy()), 'fit_households_sha256': m.ah(fit.household_id.to_numpy()),
        'fit_labels_sha256': m.ah(fit.fan_energy.to_numpy()), 'observed_fit_ids_sha256': m.ah(fit.loc[observed, 'id'].to_numpy()),
        'evaluation_ids_sha256': m.ah(ids), 'device': str(device), 'training_rows': len(y)}
    folder.mkdir(parents=True, exist_ok=True); metadata = folder / 'manifest.json'
    if metadata.exists():
        record = json.loads(metadata.read_text()); assert record['contract'] == contract
        for name, digest in record['artifacts'].items(): assert m.sha(folder / name) == digest
    else:
        assert not replay and not (folder / 'model.pt').exists(), 'No implicit fit on replay or incomplete checkpoint'
        started = time.monotonic(); torch.manual_seed(spec['seed'])
        if device.type == 'mps': torch.mps.manual_seed(spec['seed'])
        prep = m.preprocess_fit(x, numeric); means, scales, vocab = prep
        prior_table = m.household_prior(fit, vocab['household_id'])
        a, c = m.encode(x.loc[observed], numeric, prep)
        tx, tc, ty = torch.from_numpy(a).to(device), torch.from_numpy(c).to(device), torch.from_numpy(np.rint(y * 4).astype('int64')).to(device)
        counts = [len(vocab[col]) + 1 for col in m.CATS]
        model = m.DistributionMLP(len(numeric), counts).to(device)
        model.household_logit_offset.copy_(torch.from_numpy(prior_table['offset']).to(device))
        prior = np.log(np.bincount(np.rint(y * 4).astype(int), minlength=121) + 1.); prior -= prior.mean()
        with torch.no_grad(): model.network[-1].bias.copy_(torch.from_numpy(prior.astype('float32')).to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec['learning_rates'][0], weight_decay=.0001)
        rng = np.random.default_rng(spec['seed']); history = []
        for epoch, lr in enumerate(spec['learning_rates'], 1):
            model.train()
            for group in optimizer.param_groups: group['lr'] = lr
            order = rng.permutation(len(y)); total = 0.
            for start in range(0, len(y), spec['batch_size']):
                ix = torch.from_numpy(order[start:start + spec['batch_size']]).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = m.distribution_loss(model(tx[ix], tc[ix]), ty[ix])
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
                total += float(loss.detach().cpu()) * len(ix)
            assert np.isfinite(total)
            history.append({'epoch': epoch, 'lr': lr, 'training_crossentropy': total / len(y)})
            if epoch == 1 or epoch % 5 == 0 or epoch == spec['epochs']:
                print(json.dumps({'fold': folder.name, **history[-1]}), flush=True)
        original = m.predict(model, xv, numeric, prep, device)
        torch.save({'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            'n_numeric': len(numeric), 'category_counts': counts}, folder / 'model.pt')
        np.savez(folder / 'preprocessing.npz', means=means, scales=scales)
        np.savez(folder / 'household_prior.npz', **prior_table)
        m.save(folder / 'vocabulary.json', vocab); m.save(folder / 'training_history.json', history)
        m.array(folder / 'probability.npy', original); m.array(folder / 'ids.npy', ids)
        names = ['model.pt', 'preprocessing.npz', 'household_prior.npz', 'vocabulary.json', 'training_history.json', 'probability.npy', 'ids.npy']
        m.save(metadata, {'contract': contract, 'artifacts': {name: m.sha(folder / name) for name in names},
            'prior_array_sha256': {name: m.ah(v) for name, v in prior_table.items()}, 'prior_smoothing': 128.,
            'offset_trainable': False, 'seconds': time.monotonic() - started, 'validation_used_in_fit': False})
        del model, optimizer, tx, tc, ty, a, c; gc.collect()
        if device.type == 'mps': torch.mps.empty_cache()
    checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    model = m.DistributionMLP(checkpoint['n_numeric'], checkpoint['category_counts']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    with np.load(folder / 'preprocessing.npz') as z:
        prep = (z['means'].copy(), z['scales'].copy(), json.loads((folder / 'vocabulary.json').read_text()))
    prior_check = m.household_prior(fit, prep[2]['household_id'])
    with np.load(folder / 'household_prior.npz') as z:
        assert set(z.files) == set(prior_check)
        for name, value in prior_check.items():
            np.testing.assert_array_equal(z[name], value)
            assert m.ah(value) == json.loads(metadata.read_text())['prior_array_sha256'][name]
        np.testing.assert_array_equal(model.household_logit_offset.detach().cpu().numpy(), z['offset'])
    result = m.predict(model, xv, numeric, prep, device)
    np.testing.assert_array_equal(result, np.load(folder / 'probability.npy'))
    np.testing.assert_array_equal(ids, np.load(folder / 'ids.npy'))
    del model, checkpoint; gc.collect()
    if device.type == 'mps': torch.mps.empty_cache()


def predict_q1(raw, x, spec, plan, replay):
    folder = m.OUT / 'confirmation/winter'
    for name, digest in plan['winter_neural_artifacts'].items(): assert m.sha(folder / name) == digest
    manifest = json.loads((folder / 'manifest.json').read_text())
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    assert manifest['contract']['device'] == str(device)
    checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    model = m.DistributionMLP(checkpoint['n_numeric'], checkpoint['category_counts']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    with np.load(folder / 'preprocessing.npz') as z:
        prep = (z['means'].copy(), z['scales'].copy(), json.loads((folder / 'vocabulary.json').read_text()))
    fit = raw.loc[raw.timestamp.dt.month.between(4, 9)].reset_index(drop=True)
    prior = m.household_prior(fit, prep[2]['household_id'])
    with np.load(folder / 'household_prior.npz') as z:
        for name, value in prior.items():
            np.testing.assert_array_equal(z[name], value); assert m.ah(value) == manifest['prior_array_sha256'][name]
        np.testing.assert_array_equal(model.household_logit_offset.detach().cpu().numpy(), z['offset'])
    vm = raw.timestamp.dt.month.le(3); valid = raw.loc[vm].reset_index(drop=True); xv = x.loc[vm].reset_index(drop=True)
    probability = np.empty((len(valid), 121), dtype='float32')
    for month in [1, 2, 3]:
        use = valid.timestamp.dt.month.eq(month).to_numpy()
        probability[use] = m.predict(model, xv.loc[use].reset_index(drop=True), spec['numeric_features'], prep, device)
    feb = valid.timestamp.dt.month.eq(2).to_numpy()
    np.testing.assert_array_equal(probability[feb], np.load(folder / 'probability.npy'))
    np.testing.assert_array_equal(valid.loc[feb, 'id'].to_numpy(), np.load(folder / 'ids.npy'))
    output = OUT / 'neural/Q1'; output.mkdir(parents=True, exist_ok=True)
    if replay: assert all((output / n).exists() for n in ['probability.npy', 'ids.npy', 'provenance.json'])
    m.array(output / 'probability.npy', probability); m.array(output / 'ids.npy', valid.id.to_numpy())
    m.save(output / 'provenance.json', {'confirmation_plan_sha256': m.sha(OUT / 'plan.json'), 'same_winter_checkpoint': True,
        'artifacts': plan['winter_neural_artifacts'], 'device': str(device), 'monthly_8192_batches': True,
        'February_probability_and_IDs_exact': True, 'probability_sha256': m.sha(output / 'probability.npy')})


def run(fold, replay=False):
    plan, spec = verify(); torch.set_num_threads(2)
    order = [*FOLDS, 'Q1']; assert fold in order
    for previous in order[:order.index(fold)]:
        assert json.loads((OUT / previous / 'metrics.json').read_text())['overall']['fan_delta_vs_S10'] <= .01
        assert json.loads((OUT / previous / 'replay.json').read_text())['passed']
        assert json.loads((OUT / f'independent_{previous}_audit.json').read_text())['passed']
    if fold == 'Q1': assert json.loads((OUT / 'forward_selection.json').read_text())['passed']
    if replay or fold == 'Q1':
        def forbidden(*a, **k): raise AssertionError('Neural fitting forbidden for replay/Q1')
        torch.optim.AdamW = forbidden
    raw, features = load_features(); assert list(features.columns) == spec['features']
    if fold == 'Q1': predict_q1(raw, features, spec, plan, replay)
    else:
        fm = raw.timestamp.dt.month.lt(FOLDS[fold]); vm = raw.timestamp.dt.month.eq(FOLDS[fold])
        fit_predict(raw.loc[fm].reset_index(drop=True), raw.loc[vm, 'id'].to_numpy(),
            features.loc[fm].reset_index(drop=True), features.loc[vm].reset_index(drop=True), spec, OUT / 'neural' / fold, replay)
    if replay: m.save(OUT / 'neural' / fold / 'replay.json', {'passed': True, 'AdamW_forbidden': True, 'probability_IDs_prior_exact': True})
    print('NEURAL_COMPONENT_DONE', fold, 'replay', replay, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('fold', choices=[*FOLDS, 'Q1'])
    parser.add_argument('--replay', action='store_true'); args = parser.parse_args(); run(args.fold, args.replay)
