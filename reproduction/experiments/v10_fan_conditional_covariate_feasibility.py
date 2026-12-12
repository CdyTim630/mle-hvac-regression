"""Warm fit-label-only associations within household/active-mode/energy bins.

Descriptive counts, no model fit, candidate score, cold-period/test labels.
The source folder named winter supplies only its Apr-Sep training labels.
"""
from pathlib import Path
import hashlib
import json
import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/fan_conditional_covariate_feasibility'
WARM = ROOT / 'experiments/results/optimization_v10/fan_conditional/winter'
CLASSES = ['F0', 'F5', 'F30', 'R0', 'R0.75', 'other']
MIN_CELL = 32


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def ah(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def summarize(frame, feature, keys, name):
    use = frame.loc[frame[feature].ge(0)]
    counts = use.groupby(keys+['period', feature, 'category'], observed=True).size().unstack('category', fill_value=0).reindex(columns=range(6), fill_value=0)
    count = counts.sum(axis=1); rates = counts.div(count, axis=0)
    pieces = []
    for period in [0, 1]:
        try:
            lo = rates.xs((period, 0), level=['period', feature]); hi = rates.xs((period, 1), level=['period', feature])
            nl = count.xs((period, 0), level=['period', feature]); nh = count.xs((period, 1), level=['period', feature])
        except KeyError: continue
        common = lo.index.intersection(hi.index)
        common = common[(nl.loc[common] >= MIN_CELL) & (nh.loc[common] >= MIN_CELL)]
        difference = hi.loc[common]-lo.loc[common]
        for index, row in difference.iterrows():
            values = row.to_numpy(); values0 = lo.loc[index].to_numpy(); values1 = hi.loc[index].to_numpy()
            result = dict(zip(keys, index if isinstance(index, tuple) else [index])); result.update(period=period,
                n_low=int(nl.loc[index]), n_high=int(nh.loc[index]), total_variation=float(np.abs(values).sum()/2))
            for k, cls in enumerate(CLASSES): result[f'delta_{cls}'] = float(values[k]); result[f'p_low_{cls}'] = float(values0[k]); result[f'p_high_{cls}'] = float(values1[k])
            pieces.append(result)
    result = pd.DataFrame(pieces)
    if result.empty: return {'eligible_period_contexts': 0, 'matched_across_periods': 0}, result
    early = result.loc[result.period.eq(0)].set_index(keys); late = result.loc[result.period.eq(1)].set_index(keys)
    match = early.index.intersection(late.index); e, l = early.loc[match], late.loc[match]
    delta_cols = [f'delta_{c}' for c in CLASSES]
    de = e[delta_cols].to_numpy(); dl = l[delta_cols].to_numpy()
    cosine = np.divide((de*dl).sum(axis=1), np.linalg.norm(de, axis=1)*np.linalg.norm(dl, axis=1),
        out=np.zeros(len(match)), where=(np.linalg.norm(de, axis=1)*np.linalg.norm(dl, axis=1))>0)
    strongest = np.argmax(np.abs(de), axis=1) if len(match) else np.zeros(0, int)
    early_effect = de[np.arange(len(match)), strongest]; late_effect = dl[np.arange(len(match)), strongest]
    strong = np.abs(early_effect) >= .10
    by_mode = {}
    for mode in [1, 2, 3]:
        selected = result['mode'].eq(mode)
        across = np.array([v[keys.index('mode')] == mode for v in match], bool)
        by_mode[str(mode)] = {'eligible_period_contexts': int(selected.sum()), 'matched_across_periods': int(across.sum()),
            'early_dominant_abs_ge_point10': int((strong & across).sum()),
            'early_strong_late_same_sign': int((strong & across & (early_effect*late_effect > 0)).sum())}
    report = {'eligible_period_contexts': len(result), 'households': int(result.household_id.nunique()),
        'median_total_variation': float(result.total_variation.median()), 'contexts_TV_ge_point10': int(result.total_variation.ge(.10).sum()),
        'contexts_TV_ge_point20': int(result.total_variation.ge(.20).sum()), 'matched_across_periods': len(match),
        'matched_households': len(set(v[0] for v in match)), 'direction_cosine_positive': int((cosine > 0).sum()),
        'median_direction_cosine': float(np.median(cosine)) if len(cosine) else None,
        'early_dominant_abs_ge_point10': int(strong.sum()), 'early_strong_late_same_sign': int((strong & (early_effect*late_effect > 0)).sum()),
        'early_strong_late_same_sign_abs_ge_point05': int((strong & (early_effect*late_effect > 0) & (np.abs(late_effect) >= .05)).sum()),
        'matched_rows_total_both_conditions_periods': int(e[['n_low','n_high']].to_numpy().sum()+l[['n_low','n_high']].to_numpy().sum()), 'by_mode': by_mode}
    result['feature'] = feature; result['stratification'] = name
    return report, result


def main():
    assert not (OUT / 'description.json').exists()
    covpath = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
    # Parsing only these columns means no held cold-period target is read.
    cov = pd.read_csv(covpath, usecols=['id','timestamp','household_id','Schedule','Outdoor_Temperature','Outdoor_Humidity','Indoor_CoolSetpoint','Indoor_HeatSetpoint'],
        dtype={'id':'int64','household_id':'int16'})
    cov.timestamp = pd.to_datetime(cov.timestamp, utc=True)
    ids = np.load(WARM / 'observed_fit_ids.npy'); labels = np.load(WARM / 'observed_fit_C_H_F.npy')
    meta = json.loads((WARM / 'tables_manifest.json').read_text())['contract']
    assert ah(ids) == meta['observed_fit_ids_hash'] and ah(labels) == meta['observed_fit_C_H_F_hash']
    index = pd.Index(cov.id).get_indexer(ids); assert (index >= 0).all()
    x = cov.iloc[index].reset_index(drop=True); np.testing.assert_array_equal(x.id.to_numpy(), ids)
    assert x.timestamp.dt.month.between(4,9).all() and np.isfinite(labels).all()
    extra_path = ROOT / 'experiments/cache/extra_features_train.pkl'; extra = pd.read_pickle(extra_path)
    smooth = extra.Outdoor_Temperature_ewm_24.to_numpy()[index]
    assert len(extra) == len(cov)
    c, h, f = labels.astype(float).T; shift = np.minimum(c+h,30.)
    mode = (c>0).astype(int)+2*(h>0); bins = np.searchsorted([5.,15.,25.,30.],shift,side='right')
    category = np.full(len(x),5,int); category[f-shift==0] = 3; category[f-shift==.75] = 4
    for i, v in enumerate([0.,5.,30.]): category[f==v] = i
    x['mode'] = mode; x['bin'] = bins; x['category'] = category; x['shift_floor'] = np.floor(shift).astype(int)
    x['period'] = x.timestamp.dt.month.ge(7).astype(int)
    contrasts = {'outdoor_ge80': (x.Outdoor_Temperature, 80.), 'humidity_ge60': (x.Outdoor_Humidity,60.),
        'cooling_gap_ge5': (x.Outdoor_Temperature-x.Indoor_CoolSetpoint,5.),
        'heating_gap_ge5': (x.Indoor_HeatSetpoint-x.Outdoor_Temperature,5.),
        'outdoor_minus_ewm24_ge5': (x.Outdoor_Temperature-smooth,5.),
        'half_hour_30': (x.timestamp.dt.minute.astype(float),30.)}
    for name, (a, threshold) in contrasts.items():
        values=np.asarray(a,float); x[name]=np.where(np.isfinite(values),(values>=threshold).astype(int),-1)
    active = x.loc[x['mode'].gt(0)].copy(); all_results = []; summary = {}
    for name, keys in {'HH_mode_bin':['household_id','mode','bin'], 'HH_mode_bin_shiftfloor1':['household_id','mode','bin','shift_floor']}.items():
        summary[name] = {}
        for feature in contrasts:
            report, table = summarize(active,feature,keys,name); summary[name][feature] = report
            if len(table): all_results.append(table)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.concat(all_results,ignore_index=True).to_csv(OUT / 'matched_contexts.csv',index=False)
    counts = active.groupby(['period','mode','category']).size().unstack('category',fill_value=0).reindex(columns=range(6),fill_value=0)
    output = {'scope':'Read only saved Apr-Sep outer-fit joint C/H/F labels; entire CSV only covariate columns; no Jan-Mar/test labels, model fit, candidate prediction or candidate score.',
        'hypothesis':'Within-HH/mode/bin covariate associations in atom/residual labels can motivate one conditional distribution model, not demonstrate achievable validation gain.',
        'labels_scope_verified_months': sorted(x.timestamp.dt.month.unique().tolist()), 'joint_warm_fit_rows':len(x),'active_rows':len(active),
        'class_precedence':CLASSES,'shift':'min(C+H,30), R=F-shift; F0/F5/F30 override residual labels.',
        'periods':{'0':'Apr-Jun','1':'Jul-Sep'},'minimum_per_binary_cell':MIN_CELL,
        'fixed_contrasts':{k:float(v[1]) for k,v in contrasts.items()},'context_counts':len(pd.concat(all_results)),
        'class_counts_by_period_mode':{f'{i[0]}_{i[1]}':{CLASSES[j]:int(v) for j,v in row.items()} for i,row in counts.iterrows()},
        'summaries':summary,'limitations':['Descriptive conditional associations, not causal effects or validation scores.','Half-hour observations are correlated; counts are not independent samples.','Apr-Sep supports cooling much more than heating; no winter transfer claim.','Coarse or one-unit energy conditioning can leave residual confounding. No data-driven household exception or threshold sweep.'],
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),covpath,extra_path,WARM/'observed_fit_ids.npy',WARM/'observed_fit_C_H_F.npy',WARM/'tables_manifest.json']}}
    (OUT/'description.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'scope':output['scope'],'active_rows':len(active),'summaries':summary}),flush=True)


if __name__ == '__main__': main()
