"""Training-domain description of E/F scaling; no equipment-type assertion.

Current conditional fan uses min(C+H,30). Examine whether half scaling
describes a stable group whose signal may be lost above this clipping point.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/optimization_v10/energy_fan_ratio_feasibility'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan.json').exists()
    plan = {
        'declared_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'April-August only; finite C/H/F; exactly one positive energy mode; E>=5; 0<F<30 and F!=5.',
        'comparators': ['abs(F-E)<=.75', 'abs(F-E/2)<=.75'],
        'exclusive': 'An event counts exclusively for one comparator only when the other distance exceeds .75.',
        'periods': ['April-June', 'July-August'],
        'matching': ['household_id', 'cool-only / heat-only'],
        'minimum_each_period': 64,
        'support_summary': 'All context counts, plus n>=128 aggregate; no inferred ratio applied to predictions.',
        'limitations': ['Units and equipment type unknown; numerical ratios do not identify stages.', 'Excludes atomic fan, so not representative of complete data.', 'Within-house temporal dependence, no significance claim.', 'No candidate MAE, September, winter, Q1 or test labels.', 'Nonatom-only rate is descriptive, not a model-selection score.'],
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT / 'experiments/cache/train.pkl']},
    }
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    r = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    r = r.loc[r.timestamp.dt.month.between(4, 8) & np.isfinite(r[['cooling_energy', 'heating_energy', 'fan_energy']]).all(axis=1)].copy()
    mode = r.cooling_energy.gt(0).astype(int) + 2*r.heating_energy.gt(0).astype(int)
    energy = r.cooling_energy + r.heating_energy
    select = mode.isin([1, 2]) & energy.ge(5) & r.fan_energy.gt(0) & r.fan_energy.lt(30) & r.fan_energy.ne(5)
    f = r.loc[select, ['household_id', 'timestamp', 'fan_energy']].copy()
    f['mode'] = mode.loc[select]; f['energy'] = energy.loc[select]
    f['period'] = np.where(f.timestamp.dt.month <= 6, 'early', 'late')
    d1 = (f.fan_energy-f.energy).abs(); d2 = (f.fan_energy-.5*f.energy).abs()
    f['one'] = (d1.le(.75) & d2.gt(.75)).astype(float)
    f['half'] = (d2.le(.75) & d1.gt(.75)).astype(float)
    f['neither'] = (d1.gt(.75) & d2.gt(.75)).astype(float)
    f['energy_gt30'] = f.energy.gt(30).astype(float)
    f['d1'] = d1; f['dhalf'] = d2
    keys = ['household_id', 'mode']
    aggregation = dict(rows=('energy','size'), p_one=('one','mean'), p_half=('half','mean'), p_neither=('neither','mean'), p_energy_gt30=('energy_gt30','mean'), mean_d_one=('d1','mean'), mean_d_half=('dhalf','mean'))
    aggregate = f.groupby(keys, observed=True).agg(**aggregation).reset_index()
    aggregate.to_csv(OUT / 'household_mode.csv', index=False)
    periods = f.groupby(keys+['period'], observed=True).agg(**aggregation).reset_index()
    periods.to_csv(OUT / 'household_mode_period.csv', index=False)
    pairs = []
    for key, sub in periods.groupby(keys, observed=True):
        sub = sub.set_index('period')
        if len(sub) != 2 or sub.rows.min() < 64: continue
        pairs.append(dict(zip(keys, map(int,key))) | {'early_n': int(sub.loc['early','rows']), 'late_n': int(sub.loc['late','rows']), 'early_p_half': float(sub.loc['early','p_half']), 'late_p_half': float(sub.loc['late','p_half']), 'early_p_one': float(sub.loc['early','p_one']), 'late_p_one': float(sub.loc['late','p_one'])})
    pairs = pd.DataFrame(pairs); pairs.to_csv(OUT / 'matched_periods.csv', index=False)
    summary = {}
    for m in [1,2]:
        part = f.loc[f['mode'] == m]; ag = aggregate.loc[(aggregate['mode'] == m) & aggregate.rows.ge(128)]; pp = pairs.loc[pairs['mode'] == m] if not pairs.empty else pairs
        high = pp.loc[pp.early_p_half.ge(.5)] if not pp.empty else pp
        summary[str(m)] = {'rows': len(part), 'households': int(part.household_id.nunique()), 'exclusive_one_rate': None if part.empty else float(part.one.mean()), 'exclusive_half_rate': None if part.empty else float(part['half'].mean()), 'neither_rate': None if part.empty else float(part.neither.mean()), 'energy_gt30_rows': int(part.energy.gt(30).sum()), 'supported_aggregate_contexts': len(ag), 'supported_half_majority_contexts': int(ag.p_half.ge(.5).sum()), 'paired_contexts': len(pp), 'early_half_majority_contexts': len(high), 'half_majority_both_contexts': 0 if high.empty else int(high.late_p_half.ge(.5).sum())}
    result = {'plan_sha256': sha(OUT/'plan.json'), 'created_utc': datetime.now(timezone.utc).isoformat(), 'scope_joint_rows': len(r), 'by_mode': summary, 'new_candidate_or_MAE': False, 'artifact_sha256': {p.name: sha(p) for p in sorted(OUT.glob('*.csv'))}}
    (OUT/'description.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))


if __name__ == '__main__': main()
