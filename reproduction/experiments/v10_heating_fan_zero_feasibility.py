"""Fit-only description of heating-only blower absence; no candidate or scores."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/heating_fan_zero_feasibility'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    path = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
    targets = ['cooling_energy', 'heating_energy', 'fan_energy']
    raw = pd.read_csv(path, usecols=['id', 'timestamp', 'household_id', *targets])
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    fit = raw.loc[raw.timestamp.dt.month.between(4, 9) & np.isfinite(raw[targets].to_numpy()).all(1)].copy()
    heat = fit.loc[fit.cooling_energy.eq(0) & fit.heating_energy.gt(0)].copy()
    heat['zero'] = heat.fan_energy.eq(0).astype(float)
    heat['period'] = np.where(heat.timestamp.dt.month.le(6), 'AprJun', 'JulSep')
    heat['bin'] = np.searchsorted([5., 15., 25., 30.], np.minimum(heat.heating_energy, 30), side='right')
    rows = []
    for hh, g in heat.groupby('household_id'):
        rows.append({'household_id': int(hh), 'n': len(g), 'fan_zero_rate': float(g.zero.mean()),
            'periods': {p: {'n': len(x), 'fan_zero_rate': float(x.zero.mean())} for p, x in g.groupby('period')},
            'bins': {str(b): {'n': len(x), 'fan_zero_rate': float(x.zero.mean())} for b, x in g.groupby('bin')}})
    paired = [r for r in rows if len(r['periods']) == 2 and min(p['n'] for p in r['periods'].values()) >= 16]
    summary = {'heating_only_rows': len(heat), 'households': len(rows), 'overall_fan_zero_rate': float(heat.zero.mean()),
        'households_ge16': sum(r['n'] >= 16 for r in rows),
        'all_zero_households_ge16': sum(r['n'] >= 16 and r['fan_zero_rate'] == 1 for r in rows),
        'never_zero_households_ge16': sum(r['n'] >= 16 and r['fan_zero_rate'] == 0 for r in rows),
        'mixed_households_ge16': sum(r['n'] >= 16 and 0 < r['fan_zero_rate'] < 1 for r in rows),
        'paired_periods_ge16_households': len(paired),
        'paired_zero_rate_max_drift': max([abs(r['periods']['AprJun']['fan_zero_rate'] - r['periods']['JulSep']['fan_zero_rate']) for r in paired], default=None)}
    report = {'source_sha256': sha(__file__), 'raw_csv_sha256': sha(path),
        'scope': 'Apr-Sep jointly finite C/H/F, heating-only, no Q1 labels or validation predictions.',
        'no_candidate_training_predictions_or_validation_scores': True,
        'interpretation': 'Fan=0 under positive heating may reflect equipment or control policy; these columns do not prove equipment type. Sparse warm-period heating limits temporal evidence.',
        'summary': summary, 'households': rows}
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / 'description.json'
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if p.exists(): assert p.read_text() == text
    else: p.write_text(text)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
