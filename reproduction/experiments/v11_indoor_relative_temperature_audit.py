"""Independent raw-cohort and thermostat-coordinate verification; no native fit."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v11/indoor_relative_temperature'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ah(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    text = json.dumps(value, indent=2, allow_nan=False)+'\n'
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


def anchors(x):
    z = x.thermal_tau72_gain10_state.to_numpy(copy=True)
    mid = ((x.Indoor_CoolSetpoint + x.Indoor_HeatSetpoint)/2).to_numpy()
    take = np.isnan(z); z[take] = mid[take]; z[np.isnan(z)] = 72.
    return z


def canonical_independent(x, columns):
    # Construct fields independently with float32 operation order matching the
    # original cached dtype. The source is never imported for this operation.
    cool, heat = x.Indoor_CoolSetpoint.to_numpy(), x.Indoor_HeatSetpoint.to_numpy()
    midpoint = (cool + heat)/np.float32(2.)
    midpoint = midpoint.copy(); midpoint[np.isnan(midpoint)] = np.float32(72.)
    shift = np.float32(72.) - midpoint
    z = x.copy()
    for c in columns:
        z[c] = (x[c].to_numpy() + shift).astype(np.float32)
    z['temperature_humidity'] = (z.Outdoor_Temperature.to_numpy()*z.Outdoor_Humidity.to_numpy()/np.float32(100.)).astype(np.float32)
    return z


def run(fold):
    assert not any(name in sys.modules for name in ['torch', 'lightgbm', 'catboost'])
    plan = read(OUT/'plan.json'); d = OUT/fold
    assert plan['spec']['rounds'] == 1800 and len(plan['spec']['features']) == 141
    assert plan['canonical_center'] == plan['midpoint_fallback'] == 72.
    assert len(plan['absolute_columns']) == len(set(plan['absolute_columns'])) == 63
    for p, h in plan['source_sha256'].items():
        assert sha(ROOT/p) == h, p
    raw = pd.read_csv(ROOT/'ntu-115-1-ml-learning-tech-reg-game/train.csv',
        usecols=['id', 'timestamp', 'household_id', 'indoor_temperature'],
        dtype={'indoor_temperature': 'float32'})
    raw['timestamp'] = pd.to_datetime(raw.timestamp, utc=True)
    month = {'april':4, 'september':9}[fold]
    prefix, vm = raw.timestamp.dt.month.lt(month), raw.timestamp.dt.month.eq(month)
    use = pd.Series(False, index=raw.index)
    use.loc[prefix] = np.isfinite(raw.loc[prefix, 'indoor_temperature'].to_numpy())
    def a(name):
        return np.load(d/f'{name}.npy')
    np.testing.assert_array_equal(a('fit_ids'), raw.loc[use,'id'].to_numpy())
    np.testing.assert_array_equal(a('ids'), raw.loc[vm,'id'].to_numpy())
    assert set(a('fit_ids')).isdisjoint(a('ids'))
    assert raw.loc[prefix,'timestamp'].max() < raw.loc[vm,'timestamp'].min()
    cache = ROOT/'experiments/cache'
    cached_raw = pd.read_pickle(cache/'train.pkl')
    np.testing.assert_array_equal(cached_raw.id.to_numpy(), raw.id.to_numpy())
    assert str(cached_raw.indoor_temperature.dtype) == 'float32'
    np.testing.assert_array_equal(cached_raw.indoor_temperature.to_numpy(), raw.indoor_temperature.to_numpy())
    parts = [pd.read_pickle(cache/n) for n in ['train_features.pkl','extra_features_train.pkl','thermal_features_train.pkl']]
    assert all(v.index.equals(raw.index) for v in parts)
    parts[1] = parts[1].loc[:,~parts[1].columns.str.startswith('future_')]
    x = pd.concat(parts,axis=1)[plan['spec']['features']]
    assert len(x.columns) == 141
    aa, av = anchors(x.loc[use]), anchors(x.loc[vm])
    np.testing.assert_array_equal(a('query_anchor'),av)
    np.testing.assert_array_equal(a('residual_labels'), raw.loc[use,'indoor_temperature'].to_numpy()-aa)
    contract = read(d/'manifest.json')['contract']
    unchanged = [c for c in x if c not in [*plan['absolute_columns'],'temperature_humidity']]
    scalar_count = 0
    for mask,key in [(use,'fit_design_sha256'),(vm,'query_design_sha256')]:
        part = x.loc[mask]; z = canonical_independent(part,plan['absolute_columns'])
        pd.testing.assert_frame_equal(z[unchanged],part[unchanged])
        assert ah(z.to_numpy()) == contract[key],key
        # Explicit scalar endpoint/missing checks supplement the full hash.
        positions = np.unique(np.r_[np.linspace(0,len(part)-1,min(32,len(part)),dtype=int),
            np.flatnonzero(part.Indoor_CoolSetpoint.isna().to_numpy())[:8],
            np.flatnonzero(part.Indoor_HeatSetpoint.isna().to_numpy())[:8]])
        for i in positions:
            row = part.iloc[i]; mid = np.float32((np.float32(row.Indoor_CoolSetpoint)+np.float32(row.Indoor_HeatSetpoint))/np.float32(2.))
            if np.isnan(mid):mid=np.float32(72.)
            for c in plan['absolute_columns']:
                expected = np.float32(np.float32(row[c])+(np.float32(72.)-mid))
                actual = np.float32(z.iloc[i][c])
                assert (np.isnan(expected) and np.isnan(actual)) or expected==actual,(i,c)
                scalar_count+=1
    base = ROOT/'experiments/results'
    old = base/f'global/thermal_residual/{fold}_indoor_temperature.npy'
    np.testing.assert_array_equal(a('old_component'),np.load(old))
    baseline = base/f'neural/{fold}_frozen_v3_development.npy'
    np.testing.assert_array_equal(a('baseline'),np.load(baseline)[:,0])
    available = np.load(base/f'per_household/fixed220/{fold}_available.npy')[:,0]
    np.testing.assert_array_equal(a('coefficient'),.75*.75*(1-.1*available))
    np.testing.assert_array_equal(a('candidate'),a('baseline')+a('coefficient')*(a('new_component')-a('old_component')))
    assert np.isfinite(a('new_component')).all() and np.isfinite(a('candidate')).all()
    for key,value in [('fit_ids_sha256',a('fit_ids')),('ids_sha256',a('ids')),
        ('residual_labels_sha256',a('residual_labels')),('query_original_anchor_sha256',av),
        ('old_component_sha256',a('old_component')),('baseline_sha256',a('baseline')),('coefficient_sha256',a('coefficient'))]:
        assert contract[key]==ah(value),key
    meta = read(d/'manifest.json')
    assert meta['model_sha256']==sha(d/'model.txt') and contract['plan_sha256']==sha(OUT/'plan.json')
    assert contract['rounds']==1800 and contract['parameters']==dict(plan['spec']['parameters'],num_threads=3)
    text=(d/'model.txt').read_text()
    assert text.count('\nTree=')==1800
    feature_line=next(line for line in text.splitlines() if line.startswith('feature_names='))
    assert feature_line.removeprefix('feature_names=').split()==plan['spec']['features']
    assert read(d/'replay.json')['passed']
    truth=raw.loc[vm,'indoor_temperature'].to_numpy(float); finite=np.isfinite(truth)
    b,c=[float(np.abs(truth[finite]-a(n)[finite]).mean()) for n in ['baseline','candidate']]
    metric={'baseline_indoor_mae':b,'candidate_indoor_mae':c,'indoor_delta':c-b,'weighted_delta':.4*(c-b),'observed_rows':int(finite.sum())}
    assert metric==read(d/'metrics.json')
    if (OUT/'selection.json').exists():
        deltas={f:read(OUT/f/'metrics.json')['indoor_delta'] for f in ['april','september'] if (OUT/f/'metrics.json').exists()}
        mean=.4*float(np.mean(list(deltas.values())))
        expected={'passed':len(deltas)==2 and max(deltas.values())<=0 and mean<=-.001,
                  'deltas':deltas,'mean_equal_month_weighted_delta':mean,'production_eligible':False}
        assert expected==read(OUT/'selection.json')
    report={'passed':True,'fold':fold,'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),
        'rawCSV_float32_T_and_full_ID_cohorts_exact':True,'all141transformed_matrix_hashes_exact':True,
        'unchanged77fields_exact':True,'canonical_scalar_field_cases':scalar_count,
        'originalAnchorResidualCoefficientBlendMetrics_exact':True,
        'native1800tree_feature_contract_and_forbiddenTrainingReplay_present':True,
        'finite_fit_rows':int(use.sum()),'query_rows':int(vm.sum()),'metrics':metric}
    save(OUT/f'independent_{fold}_audit.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',choices=['april','september'],default='april')
    run(parser.parse_args().fold)
