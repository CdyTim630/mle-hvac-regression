"""Raw-CSV and independent histogram reconstruction; no optimizer/native fit."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'experiments/results/optimization_v11/fan_learned_shrink'
TARGETS = ['cooling_energy', 'heating_energy', 'fan_energy']


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def labels(frame):
    c, h, f = frame[TARGETS].to_numpy(dtype='float64').T
    mode = (c > 0).astype('int64')+2*(h > 0)
    shift = np.minimum(c+h, 30.)
    bins = (shift[:, None] >= np.array([5., 15., 25., 30.])).sum(axis=1)
    cat = np.rint((f-shift)*4).astype('int64')+123
    idle_cat = np.rint(f*4).astype('int64')+123
    for j, atom in enumerate([0., 5., 30.]): cat[f == atom] = idle_cat[f == atom] = j
    schedule = frame.Schedule.fillna('').map({'Home': 0, 'Sleep': 1, 'Away': 2, '': 4}).fillna(3).to_numpy('int64')
    context = 2*schedule+frame.timestamp.dt.minute.eq(30).to_numpy('int64')
    return mode, bins, cat, idle_cat, context


def counts(frame):
    mode, bins, cat, idle_cat, context = labels(frame)
    vocab, inverse = np.unique(frame.household_id.to_numpy(dtype='int64'), return_inverse=True)
    hi = inverse+1; size = len(vocab)+1; active = mode > 0
    index = (((mode[active]-1)*size+hi[active])*5+bins[active])*244+cat[active]
    ac = np.bincount(index, minlength=3*size*5*244).reshape(3, size, 5, 244).astype(float)
    index = (hi[~active]*10+context[~active])*244+idle_cat[~active]
    ic = np.bincount(index, minlength=size*10*244).reshape(size, 10, 244).astype(float)
    pooled = np.bincount(cat[active], minlength=244).astype(float)
    if pooled.sum(): pooled /= pooled.sum()
    else: pooled[123] = 1.
    idle = np.bincount(idle_cat[~active], minlength=244).astype(float)
    if not idle.sum(): idle = np.bincount(idle_cat, minlength=244).astype(float)
    idle /= idle.sum()
    return dict(households=vocab, pooled_active=pooled, active_counts=ac, idle_counts=ic, global_idle=idle)


def tables(data, s):
    size = len(data['households'])+1; out = np.empty((size, 25, 244))
    def smooth(n, p): return (n+s*p)/(n.sum(axis=-1, keepdims=True)+s)
    for j, hc in enumerate(data['active_counts']):
        gm = smooth(hc.sum(axis=(0, 1))[None], data['pooled_active'])[0]
        gb, gh = smooth(hc.sum(axis=0), gm), smooth(hc.sum(axis=1), gm)
        local = smooth(hc, .5*gh[:, None, :]+.5*gb[None, :, :]); local[0] = gb
        out[:, j*5:j*5+5] = local
    hc = data['idle_counts']; prior = data['global_idle']
    gc, gh = smooth(hc.sum(axis=0), prior), smooth(hc.sum(axis=1), prior)
    local = smooth(hc, .5*gh[:, None, :]+.5*gc[None, :, :]); local[0] = gc
    out[:, 15:] = local; out = out.reshape(size*25, 244)
    assert np.isfinite(out).all() and (out >= 0).all()
    np.testing.assert_allclose(out.sum(axis=1), 1., atol=2e-15, rtol=0)
    return out


def audit(fold):
    plan = read(OUT/'plan.json')
    for name, digest in plan['source_sha256'].items(): assert sha(ROOT/name) == digest, name
    d = OUT/fold; frozen = read(d/'strength.json'); strength = frozen['strength']; c = frozen['contract']
    replay = read(d/'replay.json'); assert replay['passed'] and replay['strength_selection_forbidden']
    cols = ['id', 'household_id', 'Schedule', 'timestamp', *TARGETS]
    raw = pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv', usecols=cols,
        dtype={'id': 'int64', 'household_id': 'int16', **{t: 'float32' for t in TARGETS}})
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    month = {'april': 4, 'september': 9}[fold]
    fit = raw.loc[raw.timestamp.dt.month.lt(month)].reset_index(drop=True)
    times = np.sort(fit.timestamp.unique()); cut = times[(2*len(times))//3]
    fit = fit.loc[np.isfinite(fit[TARGETS].to_numpy(float)).all(axis=1)].reset_index(drop=True)
    early, late = fit.loc[fit.timestamp.lt(cut)], fit.loc[fit.timestamp.ge(cut)]
    assert c['inner_time_cut'] == str(cut) and early.timestamp.max() < late.timestamp.min()
    for name, frame in [('fit', fit), ('early', early), ('late', late)]:
        assert c[name+'_ids_sha256'] == ah(frame.id.to_numpy())
        assert c[name+'_C_H_F_sha256'] == ah(frame[TARGETS].to_numpy())
        np.testing.assert_array_equal(np.load(d/f'{name}_ids.npy'), frame.id.to_numpy())
    inner, outer = counts(early), counts(fit)
    for name, data in [('inner', inner), ('outer', outer)]:
        with np.load(d/f'{name}_counts.npz') as saved:
            for key, value in data.items(): np.testing.assert_array_equal(saved[key], value)
    mode, bins, cat, _, ctx = labels(late)
    vocab = inner['households']; values = late.household_id.to_numpy('int64'); at = np.searchsorted(vocab, values)
    hi = np.where((at < len(vocab)) & (vocab[np.minimum(at, len(vocab)-1)] == values), at+1, 0)
    index = hi*25+np.where(mode == 0, 15+ctx, (mode-1)*5+bins)
    for name, value in [('held_table', index), ('held_category', cat)]:
        assert c[name+'_sha256'] == ah(value); np.testing.assert_array_equal(np.load(d/f'{name}.npy'), value)
    for name, data, s in [('inner128', inner, 128.), ('inner_selected', inner, strength), ('tables', outer, strength)]:
        with np.load(d/f'{name}.npz') as saved:
            np.testing.assert_array_equal(saved['households'], data['households'])
            np.testing.assert_array_equal(saved['pmf'], tables(data, s))
    with np.load(ROOT/f'experiments/results/optimization_v10/fan_conditional/{fold}/tables.npz') as old:
        np.testing.assert_array_equal(old['pmf'], tables(outer, 128.))
    loss = lambda s: float(-np.log(np.maximum(tables(inner, s)[index, cat], 1e-12)).mean())
    initial, selected = loss(128.), loss(strength)
    if not frozen['selection']['fallback']:
        assert 672 <= len(early) and 672 <= len(late)
        np.testing.assert_allclose([initial, selected], [frozen['selection']['initial_inner_logloss'], frozen['selection']['optimizer_inner_logloss']], rtol=0, atol=1e-14)
        assert selected < initial-1e-10
    lo, hi = max(1., strength*np.exp(-1e-5)), min(4096., strength*np.exp(1e-5))
    gradient = (loss(hi)-loss(lo))/(np.log(hi)-np.log(lo))
    pg = 0. if (strength == 1. and gradient > 0) or (strength == 4096. and gradient < 0) else abs(gradient)
    if not frozen['selection']['fallback']: assert pg <= 2e-7
    query = raw.loc[raw.timestamp.dt.month.eq(month)]; ids = query.id.to_numpy()
    np.testing.assert_array_equal(np.load(d/'ids.npy'), ids)
    support = query.household_id.map(fit.groupby('household_id').size()).fillna(0).to_numpy('int64')
    np.testing.assert_array_equal(np.load(d/'support.npy'), support)
    np.testing.assert_array_equal(np.load(d/'weight.npy'), .5*support/(support+672.))
    baseline, candidate, continuous = [np.load(d/f'{name}.npy') for name in ['baseline', 'candidate', 'raw_candidate']]
    np.testing.assert_array_equal(candidate, np.rint(continuous*4)/4)
    np.testing.assert_array_equal(baseline, np.load(ROOT/f'experiments/results/optimization_v10/conditional_confidence/{fold}/candidate.npy'))
    truth = query.fan_energy.to_numpy(float); valid = np.isfinite(truth)
    a, b = [float(abs(truth[valid]-value[valid]).mean()) for value in [baseline, candidate]]
    metrics = {'baseline_fan_mae': a, 'candidate_fan_mae': b, 'fan_delta': b-a, 'weighted_delta': .2*(b-a),
               'observed_rows': int(valid.sum()), 'selected_strength': strength}
    assert read(d/'metrics.json') == metrics
    report = {'passed': True, 'auditor_sha256': sha(__file__), 'fold': fold,
        'raw_CSV_inner_temporal_cohorts_and244class_counts_exact': True,
        'independent_all_inner_outer_PMFs_and_original128_identity_exact': True,
        'saved_strength_inner_logloss_and_finite_difference_KKT_no_optimizer': True,
        'inner_numerical_projected_gradient': pg, 'all_support_weights_rounding_and_MAE_exact': True,
        'CDF_reproduction_evidence': 'Unchanged hash-pinned S11 integration; saved-strength replay regenerates all continuous predictions exactly.',
        'early_rows': len(early), 'late_rows': len(late), 'metrics': metrics}
    path = OUT/f'independent_{fold}_audit.json'; text = json.dumps(report, indent=2)+'\n'
    if path.exists(): assert path.read_text() == text
    else: path.write_text(text)
    print(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--fold', choices=['april', 'september'], required=True)
    audit(p.parse_args().fold)
