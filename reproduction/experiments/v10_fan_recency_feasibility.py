"""Training-only conditional-frequency proxy for fixed60-day count decay.

Uses observed query mode/energy bins for diagnosis, so this is not a deployable
forecast, candidate MAE or leaderboard estimate. No fitted native models.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import v10_fan_conditional as parent
OUT = ROOT / 'experiments/results/optimization_v10/fan_recency_feasibility'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'plan.json').exists(), 'Preserve single-use diagnostic'
    plan = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Only April-August raw training rows. Describe conditional frequency next-month stability in June/July/August using strictly preceding April-onward rows. No winter/Q1/September/test labels or candidate predictions.', 'comparison': 'Same HH and original25 contexts, true query mode/energy-bin grouping. Laplace prior is frozen same-fit global context PMF with128mass, same for two comparators. Local rawcounts vs samecounts decayed with60day half-life from each query cutoff. No parameter search.', 'support': 'At least64 query rows and128 prior context rows; weighted averages by queryrows. Report total-variation distance to nextmonth empirical frequency, not target MAE or validated forecast quality.', 'limitation': 'Oracle query stratification uses actual C/H to define modes/bins; unavailable at inference. Reused training periods, noisy empirical frequencies and correlated rows limit this proxy.', 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), Path(parent.__file__), Path(parent.math.__file__), ROOT / 'experiments/cache/train.pkl']}}
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    raw = pd.read_pickle(ROOT / 'experiments/cache/train.pkl')
    fit = raw.loc[raw.timestamp.dt.month.between(4, 8)].copy()
    fit = fit.loc[np.isfinite(fit[parent.TARGETS]).all(axis=1)].reset_index(drop=True)
    mode, bins, category = parent.math.label_categories(*[fit[t].to_numpy(float) for t in parent.TARGETS])
    context = np.where(mode > 0, (mode - 1) * 5 + bins, 15 + parent.contexts(fit[parent.COVARIATES]))
    hh, vocab = pd.factorize(fit.household_id, sort=True)
    size = len(vocab) * 25 * 244
    flat = (hh * 25 + context) * 244 + category
    rows = []
    for month in [6, 7, 8]:
        cutoff = pd.Timestamp(f'2017-{month:02d}-01', tz='UTC')
        prior = fit.timestamp.lt(cutoff).to_numpy()
        query = fit.timestamp.dt.month.eq(month).to_numpy()
        weights = np.exp2(-(cutoff - fit.timestamp.loc[prior]).dt.total_seconds().to_numpy() / (86400 * 60))
        counts = np.bincount(flat[prior], minlength=size).reshape(len(vocab), 25, 244)
        decayed = np.bincount(flat[prior], weights=weights, minlength=size).reshape(len(vocab), 25, 244)
        actual = np.bincount(flat[query], minlength=size).reshape(len(vocab), 25, 244)
        global_counts = counts.sum(axis=0)
        global_pmf = np.divide(global_counts, global_counts.sum(axis=1, keepdims=True), out=np.zeros_like(global_counts, dtype=float), where=global_counts.sum(axis=1, keepdims=True) > 0)
        totals, next_totals = counts.sum(axis=2), actual.sum(axis=2)
        eligible = (totals >= 128) & (next_totals >= 64)
        old = (counts + 128 * global_pmf[None]) / (totals[..., None] + 128)
        recent = (decayed + 128 * global_pmf[None]) / (decayed.sum(axis=2)[..., None] + 128)
        truth = np.divide(actual, next_totals[..., None], out=np.zeros_like(actual, dtype=float), where=next_totals[..., None] > 0)
        for hi, ci in zip(*np.where(eligible)):
            a, b = [float(np.abs(truth[hi, ci] - p[hi, ci]).sum() / 2) for p in [old, recent]]
            rows.append({'month': month, 'household_id': int(vocab[hi]), 'context': int(ci), 'idle': bool(ci >= 15), 'fit_rows': int(totals[hi, ci]), 'query_rows': int(next_totals[hi, ci]), 'all_history_TV': a, 'decay60_TV': b, 'delta_TV': b-a})
    frame = pd.DataFrame(rows); frame.to_csv(OUT / 'contexts.csv', index=False)
    summary = {'plan_sha256': sha(OUT / 'plan.json'), 'no_candidate_prediction_or_MAE': True, 'all': {}, 'monthly': {}}
    def summarize(part):
        return {'contexts': len(part), 'households': int(part.household_id.nunique()), 'query_rows': int(part.query_rows.sum()), 'all_history_TV': float(np.average(part.all_history_TV, weights=part.query_rows)), 'decay60_TV': float(np.average(part.decay60_TV, weights=part.query_rows)), 'weighted_delta_TV': float(np.average(part.delta_TV, weights=part.query_rows)), 'improved_contexts': int(part.delta_TV.lt(0).sum())}
    for name, use in [('overall', np.ones(len(frame), bool)), ('active', ~frame.idle), ('idle', frame.idle)]:
        summary['all'][name] = summarize(frame.loc[use])
    for month, part in frame.groupby('month'): summary['monthly'][str(month)] = summarize(part)
    summary['contexts_sha256'] = sha(OUT / 'contexts.csv')
    (OUT / 'description.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
