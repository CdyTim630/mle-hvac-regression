"""One fixed monotone OOF occurrence calibration, isolated cooling output.

Reuse the frozen heating branch's numerical solver, never its fitted parameters.
No native fitting, weights search, or fan input changes. The idea is adaptive to
the heating April result, but all cooling parameters precede cooling outcomes.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import importlib.metadata
import json
import os
import re
import sys
import time
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments import v10_heating_oof_sigmoid as math

OUT = ROOT / 'experiments/results/optimization_v10/cooling_oof_sigmoid'
BASE = OUT.parent
CONTROL = ROOT / 'experiments/results/optimization_v9/cooling_four_mass'
KEY = 'cooling_energy__hurdle_thermal'
MONTHS = dict(math.MONTHS)
FIT_MONTHS = dict(math.FIT_MONTHS)
sha, ah, read, save, array = math.sha, math.ah, math.read, math.save, math.array


def paths(fold):
    if fold in FIT_MONTHS:
        d = CONTROL / fold
        return {'ids': d / 'ids.npy', 'p': d / 'baseline_probability.npy',
                'q': d / 'baseline_quantiles.npy', 'neural': d / 'neural_predictions.npy',
                'baseline': d / 'baseline_final.npy'}
    d = BASE / ('fan_conditional' if fold == 'march' else 'conditional_confidence/confirmation') / fold
    return {'ids': d / 'ids.npy', 'p': d / 'cooling_p.npy'}


def final(p, q, neural):
    neural = np.asarray(neural, float)
    assert neural.shape == p.shape and np.isfinite(neural).all()
    tree = np.clip(math.median(p, q), 0, 60)
    return np.round(np.clip(.9 * tree + .1 * neural, 0, 60) * 4) / 4


def load(raw, fold):
    sub = raw.loc[raw.timestamp.dt.month.eq(MONTHS[fold])]
    pp = paths(fold)
    np.testing.assert_array_equal(np.load(pp['ids']), sub.id.to_numpy())
    p = math.valid_probability(np.load(pp['p']))
    assert len(p) == len(sub)
    return sub, p


def sh(a):
    a = np.ascontiguousarray(a)
    import hashlib
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def inventory():
    """Raw CSV and saved-source verification, no calibration or new score."""
    assert not (OUT / 'plan.json').exists()
    cache = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    cols = ['id', 'timestamp', 'cooling_energy']
    raw = pd.read_csv(ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv', usecols=cols,
                      dtype={k: cache[k].dtype for k in cols if k != 'timestamp'})
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    for col in cols: np.testing.assert_array_equal(raw[col].to_numpy(), cache[col].to_numpy())
    recipe = read(ROOT / 'experiments/recipes/frozen_v4.json')
    spec = recipe['components'][KEY]
    assert spec['rounds'] == {'classifier': 998, '0.1': 776, '0.3': 999, '0.5': 999}
    assert len(spec['features']) == 141 and recipe['neural']['weights'][1] == .1
    assert recipe['targets']['cooling_energy']['local_weight'] == 0
    files = [Path(__file__), Path(math.__file__), ROOT / 'experiments/recipes/frozen_v4.json',
             ROOT / 'experiments/cache/train.pkl', ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv',
             ROOT / 'train_optimized.py', ROOT / 'experiments/hurdle.py',
             ROOT / 'experiments/v9_cooling_four_mass.py',
             ROOT / 'experiments/v10_confirm_conditional_confidence.py']
    details = {}
    for fold, month in MONTHS.items():
        sub, p = load(raw, fold); pp = paths(fold); files += list(pp.values())
        fit = raw.loc[raw.timestamp.dt.month.lt(month)]
        finite = np.isfinite(fit.cooling_energy.to_numpy())
        yy = fit.loc[finite, 'cooling_energy'].gt(0).to_numpy(int)
        fi = fit.loc[finite, 'id'].to_numpy()
        if fold in ['march', 'august']:
            d = ROOT / 'optimized/frozen_v4' / fold / 'models/cooling_energy' / KEY
            meta = read(d / 'manifest.json')
            assert meta['spec'] == spec
            assert meta['fit_ids_sha256'] == ah(fit.id.to_numpy())
            assert meta['fit_labels_sha256'] == ah(fit.cooling_energy.to_numpy())
            np.testing.assert_array_equal(p, np.load(d / 'probability.npy'))
            model = d / 'classifier.txt'
            files += [d / n for n in ['manifest.json', 'probability.npy']]
            cohort = 'Original frozen_v4 full fit-ID/labels manifest; finite filter follows pinned runner and previous replay.'
        elif fold in ['may', 'july']:
            d = BASE / 'conditional_confidence/confirmation' / fold / 'energy_models/cooling'
            meta = read(d / 'classifier.json'); ct = meta['contract']
            assert ct['spec'] == spec and ct['requested_rounds'] == 998
            assert ct['fit_ids_hash'] == sh(fi) and ct['fit_label_hash'] == sh(yy)
            assert ct['validation_ids_hash'] == sh(sub.id.to_numpy())
            model = d / 'classifier.txt'; assert sha(model) == meta['model_sha256']
            files += [d / 'classifier.json']
            cohort = 'Raw finite binary cohort equals exact original native contract.'
        elif fold == 'april':
            model = CONTROL / fold / 'models/control_classifier.txt'
            meta = read(model.with_suffix('.json'))
            assert meta['fit_ids_sha256'] == ah(fi) and meta['labels_sha256'] == ah(yy)
            assert meta['rounds'] == 998 and meta['features'] == spec['features']
            files += [model.with_suffix('.json')]
            cohort = 'Raw finite binary cohort equals isolated matching cooling control contract.'
        else:
            model = ROOT / 'experiments/results/hurdle/thermal/models/september/cooling_energy_classifier.txt'
            cohort = 'Legacy September lacks individual fit-label manifest. Prior fixed model replay and cache/source lineage only; do not fabricate missing proof.'
        text = model.read_text()
        assert text.count('\nTree=') == 998
        assert re.search(r'^feature_names=(.*)$', text, re.M).group(1).split() == spec['features']
        files += [model]
        if fold in FIT_MONTHS:
            for name in ['baseline_model_replay_audit.json', 'independent_saved_prediction_audit.json']:
                proof = CONTROL / name; assert read(proof)['passed']; files += [proof]
            q = np.load(pp['q']); nn = np.load(pp['neural'])[:, 1]
            np.testing.assert_array_equal(final(p, q, nn), np.load(pp['baseline']))
            parent = BASE / 'fan_conditional' / fold
            np.testing.assert_array_equal(p, np.load(parent / 'cooling_p.npy'))
            np.testing.assert_array_equal(q, np.load(parent / 'cooling_q.npy'))
            files += [parent / 'cooling_p.npy', parent / 'cooling_q.npy']
            files += [CONTROL / fold / n for n in ['neural/manifest.json', 'neural_prediction_identity.json']]
        else:
            d = BASE / ('conditional_confidence' if fold == 'march' else 'conditional_confidence/confirmation')
            for proof in [d / fold / 'replay.json', d / f'independent_{fold}_audit.json']:
                assert read(proof)['passed']; files += [proof]
        observed = np.isfinite(sub.cooling_energy.to_numpy())
        details[fold] = {'query_rows': len(sub), 'finite_query_rows': int(observed.sum()),
                         'query_positive_rows': int(sub.loc[observed, 'cooling_energy'].gt(0).sum()),
                         'fit_months': list(range(1, month)), 'cohort_evidence': cohort,
                         'classifier_trees': 998, 'features': 141,
                         'paths': {k: str(v.relative_to(ROOT)) for k, v in pp.items()}}
    save(OUT / 'source_inventory.json', {'passed': True, 'no_calibration_fit_or_new_score': True,
         'raw_CSV_cache_exact': True, 'folds': details,
         'artifact_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}})
    print('SOURCE_INVENTORY_PASSED', flush=True)


def selfcheck():
    proof = math.selfcheck()
    p = np.array([0., .5, 1.]); q = np.tile([2., 6., 10.], (3, 1)); nn = np.array([0., 5., 100.])
    np.testing.assert_array_equal(final(p, q, nn), [0., .5, 19.])
    np.testing.assert_array_equal(final(math.calibrate(p, math.INITIAL), q, nn), final(p, q, nn))
    return {'passed': True, 'shared_synthetic_solver_proof': proof, 'fixed_NN_mix_after_tree_clip_then_quarter': True}


def prepare():
    assert not (OUT / 'plan.json').exists()
    proof = read(OUT / 'source_inventory.json'); review = read(OUT / 'prefit_source_review.json')
    assert proof['passed'] and review['passed'] and review['source_sha256'] == sha(__file__)
    for path, h in proof['artifact_sha256'].items(): assert sha(ROOT / path) == h, path
    sources = dict(proof['artifact_sha256'])
    for name in ['source_inventory.json', 'prefit_source_review.json']:
        sources[str((OUT / name).relative_to(ROOT))] = sha(OUT / name)
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_count': 1,
        'fit_months': FIT_MONTHS, 'features': ['logit(original_cooling_probability)'],
        'calibration': {'ridge': 64., 'bounds_a': [0, None], 'bounds_b': [None, None],
            'initial': [1., 0.], 'epsilon': 1e-12, 'solver': 'L-BFGS-B',
            'options': math.OPTIONS, 'KKT_tolerance': math.KKT_TOLERANCE,
            'objective': 'sum equalmonth N/(M*Nmonth) binary NLL +64*((a-1)^2+b^2); all divided by N'},
        'prediction': 'Original q.1/.3/.5; nonnegative sorted zero-mass median; treeclip60; .9tree+.1originalNN; finalclip60 and nearest.25. Only cooling target changes; fan original cooling p/q immutable.',
        'gates': {'each_delta_le': 0., 'mean_weighted_delta_le': -.001, 'target_weight': .2},
        'confirmation_required': 'New source-reviewed fixed confirmation after dev pass: March identity; May usesMarch; July usesMarchMay; August usesMarchMayJuly; improve>=3/4, meanweighted<0, eachdelta<=.01. Winter<=0 and Q1<0/eachmonth<=.01/Febexact using NEW warm-only998 classifiers and matching original cooling+NN query controls.',
        'failure_policy': 'April worsening stopsSeptember; no tuning slope/penalty/month weights/NN mixture or threshold after outcomes.',
        'adaptive_history': 'Cooling hypothesis chosen after heating April calibration improved. It is a separate target and fit, not an independent discovery. All validation months repeatedly used, not untouched holdouts.',
        'selfcheck': selfcheck(), 'versions': {k: importlib.metadata.version(k) for k in ['numpy','pandas','scipy']},
        'source_sha256': sources, 'production_eligible': False}
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def run(fold, replay=False):
    import scipy.optimize
    plan = read(OUT / 'plan.json')
    assert plan['versions'] == {k: importlib.metadata.version(k) for k in ['numpy','pandas','scipy']}
    for path, h in plan['source_sha256'].items(): assert sha(ROOT / path) == h, path
    if fold == 'september':
        assert read(OUT / 'april/metrics.json')['cooling_delta'] <= 0
        assert read(OUT / 'april/replay.json')['passed'] and read(OUT / 'independent_april_audit.json')['passed']
    if replay:
        def forbidden(*a, **kw): raise AssertionError('Optimizer fitting forbidden')
        scipy.optimize.minimize = forbidden
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    blocks = [[], [], [], []]
    for earlier in FIT_MONTHS[fold]:
        sub, p = load(raw, earlier); use = np.isfinite(sub.cooling_energy.to_numpy())
        for dst, value in zip(blocks, [sub.loc[use, 'id'].to_numpy(), p[use],
                sub.loc[use, 'cooling_energy'].gt(0).to_numpy(np.int8), np.full(use.sum(), MONTHS[earlier], np.int32)]): dst.append(value)
    fi, fp, fy, fm = map(np.concatenate, blocks); fw = math.month_weights(fm)
    sub, p = load(raw, fold); vi = sub.id.to_numpy(); pp = paths(fold)
    q, nn = np.load(pp['q']), np.load(pp['neural'])[:, 1]
    old = final(p, q, nn); np.testing.assert_array_equal(old, np.load(pp['baseline']))
    assert len(np.unique(fi)) == len(fi) and not np.isin(fi, vi).any()
    d = OUT / fold; d.mkdir(parents=True, exist_ok=True)
    contract = {'plan_sha256': sha(OUT / 'plan.json'), 'fit_months': FIT_MONTHS[fold],
        **{k + '_sha256': ah(v) for k, v in [('fit_ids',fi),('fit_p',fp),('fit_binary',fy),('fit_month',fm),('fit_weights',fw),
        ('query_ids',vi),('query_p',p),('query_q',q),('query_neural',nn),('baseline',old)]}}
    start = time.monotonic()
    if not replay:
        assert not (d / 'calibrator.json').exists()
        theta, solver = math.fit_calibrator(fp, fy, fm)
        save(d / 'calibrator.json', {'contract': contract, 'theta': theta.tolist(), 'solver': solver})
    model = read(d / 'calibrator.json'); assert model['contract'] == contract
    theta = np.array(model['theta']); value, grad = math.objective(theta, math.logits(fp), fy, fw)
    assert value == model['solver']['normalized_objective'] and math.projected_gradient(theta, grad) <= math.KKT_TOLERANCE
    calibrated = math.calibrate(p, theta); new = final(calibrated, q, nn)
    for name, value in [('fit_ids',fi),('fit_probability',fp),('fit_binary_labels',fy),('fit_months',fm),('fit_weights',fw),
        ('ids',vi),('original_probability',p),('original_quantiles',q),('neural',nn),('calibrated_probability',calibrated),('baseline',old),('candidate',new)]:
        array(d / f'{name}.npy', value, replay)
    truth = sub.cooling_energy.to_numpy(float); finite = np.isfinite(truth)
    a, b = [float(np.abs(truth[finite] - v[finite]).mean()) for v in [old, new]]
    report = {'observed_rows': int(finite.sum()), 'baseline_cooling_mae': a, 'candidate_cooling_mae': b,
        'cooling_delta': b-a, 'weighted_delta': .2*(b-a), 'theta': theta.tolist(), 'changed_query_rows': int((new != old).sum()),
        'other_targets_and_fan_cooling_inputs_untouched': True}
    save(d / 'metrics.json', report)
    if replay: save(d / 'replay.json', {'passed': True, 'optimizer_forbidden': True, 'all_contracts_arrays_and_metrics_exact': True})
    else: save(d / 'timing.json', {'seconds': time.monotonic()-start})
    if b > a or fold == 'september':
        delta = {f: read(OUT / f / 'metrics.json')['cooling_delta'] for f in FIT_MONTHS if (OUT / f / 'metrics.json').exists()}
        mean = .2 * float(np.mean(list(delta.values())))
        save(OUT / 'selection.json', {'passed': len(delta) == 2 and max(delta.values()) <= 0 and mean <= -.001,
             'deltas': delta, 'mean_weighted_delta': mean, 'production_eligible': False, 'confirmation_not_run': True})
    print(fold, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['selfcheck', 'inventory', 'prepare', 'run', 'replay'])
    parser.add_argument('--fold', choices=FIT_MONTHS, default='april'); args = parser.parse_args()
    if args.mode == 'selfcheck': print(json.dumps(selfcheck()))
    elif args.mode == 'inventory': inventory()
    elif args.mode == 'prepare': prepare()
    else: run(args.fold, args.mode == 'replay')
