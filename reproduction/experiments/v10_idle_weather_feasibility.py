"""Fixed descriptive covariate contrasts inside training-only idle fan rows.

No model, held-month score, future target, or candidate selection is computed.
This distinguishes conditional weather information from earlier clock bins.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/idle_weather_feasibility'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan.json').exists(), 'Preserve fixed diagnostic'
    plan = {
        'declared_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Only April-August joint-finite C/H/F and C=H=0; no new candidate or MAE, no September, Q1, winter or test labels.',
        'periods': ['April-June', 'July-August'],
        'matching': ['household_id', 'schedule_kind', 'minute_30'],
        'contrasts': {'outdoor_ge80': 'Outdoor_Temperature >= 80 F', 'outdoor_ge_cool': 'Outdoor_Temperature >= Indoor_CoolSetpoint', 'RH_ge70': 'Outdoor_Humidity >= 70 percent'},
        'missing': 'Exclude missing values for each individual contrast.',
        'minimum_each_of_four_cells': 64,
        'atoms': [0, 5, 30],
        'strong_absolute_early_gap': .15,
        'later_absolute_same_direction_gap': .10,
        'limitations': ['Oracle idle stratification; no deployment-error estimate.', 'Weather association is not causal.', 'Half-hour samples are dependent.', 'No cold-season transfer evidence.', 'No contrast selected by later period.', 'Original tree already observes these covariates; this tests information missing from the empirical idle kernel.'],
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'experiments/cache/train.pkl']},
    }
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    use = raw.timestamp.dt.month.between(4, 8) & np.isfinite(raw[['cooling_energy', 'heating_energy', 'fan_energy']]).all(axis=1) & raw.cooling_energy.eq(0) & raw.heating_energy.eq(0)
    f = raw.loc[use].copy()
    k = f.Schedule.astype('string').str.lower()
    f['kind'] = np.select([k.eq('home').fillna(False), k.eq('sleep').fillna(False), k.eq('away').fillna(False), k.isna()], [0, 1, 2, 4], default=3)
    f['parity'] = f.timestamp.dt.minute.eq(30).astype(int)
    f['period'] = np.where(f.timestamp.dt.month <= 6, 'early', 'late')
    for v in [0, 5, 30]: f[f'p{v}'] = f.fan_energy.eq(v).astype(float)
    definitions = {
        'outdoor_ge80': (f.Outdoor_Temperature.notna(), f.Outdoor_Temperature.ge(80)),
        'outdoor_ge_cool': (f.Outdoor_Temperature.notna() & f.Indoor_CoolSetpoint.notna(), f.Outdoor_Temperature.ge(f.Indoor_CoolSetpoint)),
        'RH_ge70': (f.Outdoor_Humidity.notna(), f.Outdoor_Humidity.ge(70)),
    }
    keys = ['household_id', 'kind', 'parity']
    reports = {}; rows = []
    for name, (known, above) in definitions.items():
        part = f.loc[known].copy(); part['high'] = above.loc[known].astype(int)
        tab = part.groupby(keys + ['period', 'high'], observed=True).agg(n=('fan_energy', 'size'), p0=('p0', 'mean'), p5=('p5', 'mean'), p30=('p30', 'mean')).reset_index()
        tab.to_csv(OUT / f'{name}_cells.csv', index=False)
        for key, group in tab.groupby(keys, observed=True):
            sub = group.set_index(['period', 'high'])
            if len(sub) != 4 or sub.n.min() < 64: continue
            for atom in ['p0', 'p5', 'p30']:
                early = float(sub.loc[('early', 1), atom] - sub.loc[('early', 0), atom])
                late = float(sub.loc[('late', 1), atom] - sub.loc[('late', 0), atom])
                rows.append(dict(zip(keys, map(int, key))) | {'contrast': name, 'atom': atom, 'early_high_minus_low': early, 'late_high_minus_low': late, 'four_cell_min_n': int(sub.n.min())})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / 'paired_contrasts.csv', index=False)
    for (name, atom), group in pairs.groupby(['contrast', 'atom']):
        strong = group.loc[group.early_high_minus_low.abs() >= .15]
        same = strong.early_high_minus_low * strong.late_high_minus_low > 0
        sustained = same & strong.late_high_minus_low.abs().ge(.10)
        reports[f'{name}__{atom}'] = {
            'contexts': len(group), 'households': int(group.household_id.nunique()),
            'strong_early_contexts': len(strong), 'strong_early_households': int(strong.household_id.nunique()),
            'same_direction_contexts': int(same.sum()),
            'sustained_ge010_contexts': int(sustained.sum()),
            'sustained_households': int(strong.loc[sustained, 'household_id'].nunique()),
            'strong_median_absolute_early_gap': None if strong.empty else float(strong.early_high_minus_low.abs().median()),
            'strong_median_oriented_late_gap': None if strong.empty else float((np.sign(strong.early_high_minus_low) * strong.late_high_minus_low).median()),
        }
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'plan_sha256': sha(OUT / 'plan.json'), 'idle_rows': len(f), 'households': int(f.household_id.nunique()), 'comparisons': reports, 'new_candidate_trained': False, 'candidate_MAE_computed': False, 'artifact_sha256': {p.name: sha(p) for p in sorted(OUT.glob('*.csv'))}}
    (OUT / 'description.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
