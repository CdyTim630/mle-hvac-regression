"""Descriptive training-only stability of fixed six-hour idle fan contexts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/idle_clock_feasibility'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'description.json').exists(), 'Preserve completed diagnostic'
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    frame = raw.loc[raw.timestamp.dt.month.between(4, 8)].copy()
    complete = np.isfinite(frame[['cooling_energy', 'heating_energy', 'fan_energy']]).all(axis=1)
    frame = frame.loc[complete & frame.cooling_energy.eq(0) & frame.heating_energy.eq(0)].copy()
    kind = frame.Schedule.astype('string').str.lower()
    frame['kind'] = np.select([kind.eq('home').fillna(False), kind.eq('sleep').fillna(False), kind.eq('away').fillna(False), kind.isna()], [0, 1, 2, 4], default=3)
    frame['parity'] = (frame.timestamp.dt.minute == 30).astype(int)
    frame['six_hour'] = frame.timestamp.dt.hour // 6
    frame['period'] = np.where(frame.timestamp.dt.month <= 6, 'apr_jun', 'jul_aug')
    for value in [0, 5, 30]: frame[f'atom{value}'] = frame.fan_energy.eq(value).astype(float)
    keys = ['household_id', 'kind', 'parity']
    groups = frame.groupby(keys + ['period', 'six_hour'], observed=True)
    table = groups.agg(rows=('fan_energy', 'size'), fan_median=('fan_energy', 'median'), p0=('atom0', 'mean'), p5=('atom5', 'mean'), p30=('atom30', 'mean')).reset_index()
    table.to_csv(OUT / 'contexts.csv', index=False)
    # Two fixed periods, each six-hour cell at least64 rows; no adaptive bin selection.
    pair_rows = []
    for key, sub in table.groupby(keys, observed=True):
        early = sub.loc[(sub.period == 'apr_jun') & (sub.rows >= 64)].set_index('six_hour')
        later = sub.loc[(sub.period == 'jul_aug') & (sub.rows >= 64)].set_index('six_hour')
        common = early.index.intersection(later.index)
        if len(common) < 2: continue
        early, later = early.loc[common], later.loc[common]
        for atom in ['p0', 'p5', 'p30']:
            # Select an early-period contrast only, then describe its later-period sign.
            high, low = early[atom].idxmax(), early[atom].idxmin()
            if high == low: continue
            pair_rows.append(dict(zip(keys, map(int, key))) | {'atom': atom, 'common_bins': len(common), 'early_high_bin': int(high), 'early_low_bin': int(low), 'early_gap': float(early.loc[high, atom] - early.loc[low, atom]), 'later_same_gap': float(later.loc[high, atom] - later.loc[low, atom]), 'four_cell_min_rows': int(min(early.loc[[high, low], 'rows'].min(), later.loc[[high, low], 'rows'].min()))})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(OUT / 'paired_contrasts.csv', index=False)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'April-August finite idle rows only; no winter/Q1/September/test labels or candidate predictions. Fixed6h bins, no search.', 'idle_rows': len(frame), 'households': int(frame.household_id.nunique()), 'matching': 'Same household, Schedule kind, half-hour parity. Two periods April-June and July-August. Each selected cell at least64 rows; select largest minus smallest rate in first period only.', 'by_atom': {}, 'limitations': ['Association only, not deployable MAE improvement.', 'Strong correlations in half-hour rows;64 rows do not mean64 independent cases.', 'No cold-season transfer evidence.', 'Time of day already available to existing trees; this only motivates finer conditioning of empirical idle tables.'], 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'experiments/cache/train.pkl', OUT / 'contexts.csv', OUT / 'paired_contrasts.csv']}}
    for atom, part in pairs.groupby('atom'):
        strong = part.loc[part.early_gap >= .25]
        report['by_atom'][atom] = {'paired_contexts': len(part), 'households': int(part.household_id.nunique()), 'early_gap_median': float(part.early_gap.median()), 'strong_early_contexts': len(strong), 'strong_early_households': int(strong.household_id.nunique()), 'strong_later_same_direction': int(strong.later_same_gap.gt(0).sum()), 'strong_later_gap_ge_025': int(strong.later_same_gap.ge(.25).sum()), 'strong_later_gap_median': None if strong.empty else float(strong.later_same_gap.median())}
    (OUT / 'description.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
