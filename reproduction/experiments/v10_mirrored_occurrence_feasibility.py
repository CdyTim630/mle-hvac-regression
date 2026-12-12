"""Descriptive Apr-Aug signed-gap overlap only; no candidate fitting/scoring.

Raw CSV targets are parsed only for the prespecified warm rows. Comparisons
match household and gap bin, omitting other covariates; no causal interpretation.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/mirrored_occurrence_feasibility'
DATA = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
EDGES = np.array([-np.inf, -30., -15., 0., 5., 15., 30., np.inf])
LABELS = ['[-inf,-30)', '[-30,-15)', '[-15,0)', '[0,5)', '[5,15)', '[15,30)', '[30,inf)']
MIN_ROWS = 64


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, allow_nan=False) + '\n'
    if path.exists(): assert path.read_text() == text
    else: path.write_text(text)


def csv(path, frame):
    text = frame.to_csv(index=False, float_format='%.17g')
    if path.exists(): assert path.read_text() == text
    else: path.write_text(text)


def prepare():
    assert not (OUT / 'description.json').exists()
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Original April-August only. EarlyAprJun versus lateJulAug. No September,Q1,test labels or candidate predictions.',
        'data': 'First rawCSV pass reads only ID/timestamp/household/temperature/setpoints; second pass skiprows excludes all non-AprAug data rows before parsingC/H targets.',
        'gaps': {'H': 'Indoor_HeatSetpoint - Outdoor_Temperature', 'C': 'Outdoor_Temperature - Indoor_CoolSetpoint'},
        'bins': LABELS, 'bin_convention': 'Leftclosed,rightopen; fixed full curve, no selected bins.',
        'cohort': 'Per-mode finite target AND finite corresponding gap; binary label=energy>0. No jointfinite requirement.',
        'comparability': 'Within samehousehold/gapbin, at least64 rows in eachmode. Crossperiod requires at least64 in allfour mode×period cells.',
        'tables': ['FullHH×mode×period×all7bins, includingzero counts', 'FullHH×period×bin pairedcounts/rates', 'Allcrossperiodpairedcells withfixedeligibility'],
        'summaries': 'Coverage counts/fullbin pooledrates, all eligible pairedrate correlations, allcrossperiod relation stability; no significance or candidateerror claims.',
        'limitations': ['MatchingHHandgap omits humidity,setpoint level/schedule/history and season.', 'Halfhour rows are dependent;64rows are not64independent events.', 'Observedlabel association is not transferperformance or equipmentidentity.', 'No diagnostic threshold/bin/weight changes from these outcomes.'],
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), DATA]}}
    if (OUT / 'plan.json').exists(): plan['declared_utc'] = json.loads((OUT / 'plan.json').read_text())['declared_utc']
    save(OUT / 'plan.json', plan); print('FROZEN', sha(OUT / 'plan.json'), flush=True)


def correlation(a, b, ranks=False):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    if len(a) < 3 or a.nunique() < 2 or b.nunique() < 2: return None
    if ranks: a, b = a.rank(), b.rank()
    return float(a.corr(b))


def run():
    plan = json.loads((OUT / 'plan.json').read_text())
    for p, h in plan['source_sha256'].items(): assert sha(ROOT / p) == h
    cols = ['id', 'timestamp', 'household_id', 'Indoor_CoolSetpoint', 'Indoor_HeatSetpoint', 'Outdoor_Temperature']
    cov = pd.read_csv(DATA, usecols=cols)
    cov.timestamp = pd.to_datetime(cov.timestamp, utc=True)
    use = cov.timestamp.dt.month.between(4, 8).to_numpy()
    label = pd.read_csv(DATA, usecols=['id', 'cooling_energy', 'heating_energy'],
        skiprows=lambda row: row > 0 and (row > len(use) or not use[row - 1]))
    frame = cov.loc[use].reset_index(drop=True)
    np.testing.assert_array_equal(frame.id.to_numpy(), label.id.to_numpy())
    frame = frame.assign(cooling_energy=label.cooling_energy, heating_energy=label.heating_energy)
    households = np.sort(frame.household_id.unique()); records = []; scope = {}
    for mode, target, gap in [('H', 'heating_energy', frame.Indoor_HeatSetpoint-frame.Outdoor_Temperature),
                              ('C', 'cooling_energy', frame.Outdoor_Temperature-frame.Indoor_CoolSetpoint)]:
        y = frame[target].to_numpy(float); g = gap.to_numpy(float)
        good = np.isfinite(y) & np.isfinite(g)
        assert ((y[np.isfinite(y)] >= 0) & (y[np.isfinite(y)] <= 60)).all()
        rows = pd.DataFrame({'household_id': frame.loc[good, 'household_id'].to_numpy(),
            'month': frame.loc[good, 'timestamp'].dt.month.to_numpy(),
            'gap_bin': np.searchsorted(EDGES[1:-1], g[good], side='right'), 'positive': (y[good] > 0).astype(int)})
        scope[mode] = {'finite_targets': int(np.isfinite(y).sum()), 'missing_gap_among_finite_target': int((np.isfinite(y) & ~np.isfinite(g)).sum()),
            'usable_rows': len(rows), 'positive_rows': int(rows.positive.sum())}
        for period, mask in [('all', np.ones(len(rows), bool)), ('early', rows.month.le(6).to_numpy()), ('late', rows.month.ge(7).to_numpy())]:
            grouped = rows.loc[mask].groupby(['household_id', 'gap_bin']).positive.agg(['size', 'sum'])
            idx = pd.MultiIndex.from_product([households, range(7)], names=['household_id', 'gap_bin'])
            grouped = grouped.reindex(idx, fill_value=0).reset_index().rename(columns={'size': 'rows', 'sum': 'positive_rows'})
            grouped['rate'] = grouped.positive_rows / grouped.rows.replace(0, np.nan)
            grouped['mode'] = mode; grouped['period'] = period; grouped['gap_interval'] = grouped.gap_bin.map(dict(enumerate(LABELS)))
            records.append(grouped)
    table = pd.concat(records, ignore_index=True)
    pairs = table.pivot(index=['household_id', 'period', 'gap_bin'], columns='mode', values=['rows', 'positive_rows', 'rate'])
    pairs.columns = [f'{a}_{b}' for a, b in pairs.columns]; pairs = pairs.reset_index()
    pairs['comparable'] = pairs.rows_H.ge(MIN_ROWS) & pairs.rows_C.ge(MIN_ROWS)
    pairs['C_minus_H'] = pairs.rate_C - pairs.rate_H
    pairs['gap_interval'] = pairs.gap_bin.map(dict(enumerate(LABELS)))
    cross = pairs.loc[pairs.period != 'all'].pivot(index=['household_id', 'gap_bin'], columns='period', values=['rows_H', 'rows_C', 'rate_H', 'rate_C', 'C_minus_H', 'comparable'])
    cross.columns = [f'{a}_{b}' for a, b in cross.columns]; cross = cross.reset_index()
    cross['comparable_both_periods'] = cross.comparable_early & cross.comparable_late
    cross['gap_interval'] = cross.gap_bin.map(dict(enumerate(LABELS)))
    reports = {}
    for period in ['all', 'early', 'late']:
        allrows = pairs.loc[pairs.period == period]; good = allrows.loc[allrows.comparable]
        reports[period] = {'all_household_gap_cells': len(allrows), 'comparable_cells': len(good),
            'comparable_households': int(good.household_id.nunique()), 'covered_H_rows': int(good.rows_H.sum()), 'covered_C_rows': int(good.rows_C.sum()),
            'H_under64_C_atleast64_cells': int((allrows.rows_H.lt(64) & allrows.rows_C.ge(64)).sum()),
            'rate_Pearson_H_vs_C': correlation(good.rate_H, good.rate_C), 'rate_Spearman_H_vs_C': correlation(good.rate_H, good.rate_C, True)}
    selected = cross.loc[cross.comparable_both_periods]
    summary = {'passed': True, 'plan_sha256': sha(OUT / 'plan.json'), 'AprAug_rows': len(frame), 'households': len(households), 'scope_by_mode': scope,
        'period_summary': reports, 'crossperiod': {'all_cells': len(cross), 'comparable_both_periods': len(selected),
            'households': int(selected.household_id.nunique()),
            'H_rate_early_late_Spearman': correlation(selected.rate_H_early, selected.rate_H_late, True),
            'C_rate_early_late_Spearman': correlation(selected.rate_C_early, selected.rate_C_late, True),
            'CminusH_early_late_Spearman': correlation(selected.C_minus_H_early, selected.C_minus_H_late, True),
            'CminusH_same_nonzero_sign_cells': int(((selected.C_minus_H_early * selected.C_minus_H_late) > 0).sum())},
        'no_new_fit_or_candidate_scores': True, 'no_nonwarm_target_rows_parsed': True, 'limitations': plan['limitations']}
    pooled = table.groupby(['period', 'mode', 'gap_bin', 'gap_interval'], as_index=False)[['rows', 'positive_rows']].sum()
    pooled['rate'] = pooled.positive_rows / pooled.rows.replace(0, np.nan)
    for name, data in [('full_curve.csv', table), ('paired_curve.csv', pairs), ('crossperiod.csv', cross), ('pooled_curve.csv', pooled)]: csv(OUT / name, data)
    summary['artifact_sha256'] = {name: sha(OUT / name) for name in ['full_curve.csv', 'paired_curve.csv', 'crossperiod.csv', 'pooled_curve.csv']}
    save(OUT / 'description.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['prepare', 'run']); a = p.parse_args()
    prepare() if a.mode == 'prepare' else run()
