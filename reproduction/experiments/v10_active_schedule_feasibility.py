"""Descriptive active-fan context stability within the existing winter-fit slice.

No candidate, model selection, held-out labels, or validation accuracy.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/active_schedule_feasibility'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    path = ROOT / 'ntu-115-1-ml-learning-tech-reg-game/train.csv'
    targets = ['cooling_energy', 'heating_energy', 'fan_energy']
    raw = pd.read_csv(path, usecols=['id', 'timestamp', 'household_id', 'Schedule', *targets])
    raw.timestamp = pd.to_datetime(raw.timestamp, utc=True)
    fit = raw.loc[raw.timestamp.dt.month.between(4, 9) & np.isfinite(raw[targets].to_numpy()).all(1)].copy()
    c, h, f = [fit[t].to_numpy() for t in targets]
    fit['mode'] = (c > 0).astype(int) + 2 * (h > 0)
    fit['bin'] = np.searchsorted([5., 15., 25., 30.], np.minimum(c + h, 30), side='right')
    fit['period'] = np.where(fit.timestamp.dt.month.le(6), 'AprJun', 'JulSep')
    fit['schedule'] = fit.Schedule.where(fit.Schedule.isin(['Home', 'Sleep', 'Away']), 'other')
    fit['zero'] = (f == 0).astype(float)
    fit['five'] = (f == 5).astype(float)
    fit['thirty'] = (f == 30).astype(float)
    fit['aligned'] = ((f == np.minimum(c + h, 30)) | (f == np.minimum(c + h + .75, 30))).astype(float)
    active = fit.loc[fit['mode'].gt(0)]
    groups = active.groupby(['household_id', 'mode', 'bin', 'period', 'schedule']).agg(
        n=('id', 'size'), zero=('zero', 'mean'), five=('five', 'mean'),
        thirty=('thirty', 'mean'), aligned=('aligned', 'mean'))
    report = {
        'source_sha256': sha(__file__), 'raw_csv_sha256': sha(path),
        'scope': 'Apr-Sep jointly finite C/H/F, active modes only; no Q1 labels.',
        'no_candidate_predictions_training_or_validation_scores': True,
        'minimum_count_each_schedule_in_each_period': 32,
        'interpretation': 'Within-fit temporal consistency is descriptive. Coarse energy bins and schedule confounding prevent causal claims; no validation gain has been measured.',
        'active_rows': len(active), 'comparisons': {},
    }
    for s1, s2 in [('Home', 'Away'), ('Home', 'Sleep')]:
        records = []
        for hh, mode, b in groups.index.droplevel(['period', 'schedule']).unique():
            keys = [(hh, mode, b, period, schedule) for period in ['AprJun', 'JulSep'] for schedule in [s1, s2]]
            if not all(k in groups.index and groups.loc[k, 'n'] >= 32 for k in keys):
                continue
            record = {'household_id': int(hh), 'mode': int(mode), 'bin': int(b)}
            for period in ['AprJun', 'JulSep']:
                a, z = [groups.loc[(hh, mode, b, period, schedule)] for schedule in [s1, s2]]
                record[period] = {'counts': [int(a.n), int(z.n)], **{name: float(a[name] - z[name]) for name in ['zero', 'five', 'thirty', 'aligned']}}
            records.append(record)
        summaries = {}
        for name in ['zero', 'five', 'thirty', 'aligned']:
            x = np.array([r['AprJun'][name] for r in records]); y = np.array([r['JulSep'][name] for r in records])
            strong = np.abs(x) >= .1
            summaries[name] = {'paired_groups': len(records), 'first_period_absolute_difference_ge_0_1': int(strong.sum()),
                'strong_same_direction_second_period': int(((x * y > 0) & strong).sum()),
                'median_absolute_drift': float(np.median(np.abs(x - y))) if len(x) else None,
                'correlation': float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else None}
        report['comparisons'][f'{s1}_minus_{s2}'] = {'summary': summaries, 'groups': records}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / 'description.json'; text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if p.exists():
        assert p.read_text() == text
    else:
        p.write_text(text)
    print(json.dumps({k: v['summary'] for k, v in report['comparisons'].items()}, indent=2))


if __name__ == '__main__':
    main()
