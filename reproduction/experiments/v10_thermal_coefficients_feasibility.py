"""Describe already-fitted warm-period coefficients; no new fit or forecast."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/results/optimization_v10/thermal_balance_diagnostic'
OUT = ROOT / 'experiments/results/optimization_v10/thermal_coefficients_feasibility'
COEFFICIENTS = ['outdoor_gain', 'heating_gain', 'cooling_gain']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)


def prepare():
    assert not (OUT / 'plan.json').exists()
    files = [Path(__file__), SOURCE / 'households.csv', SOURCE / 'summary.json',
             SOURCE / 'plan.json', ROOT / 'experiments/v10_thermal_balance_diagnostic.py']
    save(OUT / 'plan.json', {
        'declared_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Read existing April-August descriptive per-household OLS coefficients only; no raw target loading, coefficient refit, model prediction, validation or test score.',
        'single_subset': 'energy_lag=1, heating_positive_pairs>=48 and cooling_positive_pairs>=48, inherited unchanged from original diagnostic. All coefficients remain as originally fitted.',
        'source_equation': 'Delta indoor = intercept + a*(current outdoor - previous indoor) + h*previous measured heating - c*previous measured cooling.',
        'descriptions': ['Sample counts and coefficient signs for all lag1 households and the fixed supported subset.',
                         'Equal-household Spearman rank correlations and Pearson correlations of positive log-coefficients a,h,c.',
                         'Fixed .1/.5/.9 quantiles of a,h,c,a/c,a/h,h/c on positive supported households.',
                         'Secondary Spearman of a/c and a/h, explicitly sharing the same fitted numerator; not independent structural evidence.'],
        'missing_or_nonpositive': 'Do not silently drop from support/sign counts. Log and ratio analyses additionally require all three coefficients finite and strictly positive; report excluded count and IDs.',
        'no_search': 'No lag, support threshold, transformation, sign or slice selection after results; no p-values, multiple-model selection, gain estimate or candidate acceptance.',
        'limitations': ['OLS associations are neither true RC parameters nor causal effects.',
                        'Original estimates used the same warm-period observed labels; correlations are in-sample descriptions, not out-of-period stability.',
                        'Shared indoor/outdoor regressors and coefficient-estimation error may induce apparent relationships.',
                        'Warm positive heating support is selective; equal household weighting does not remove confounding.',
                        'a/c and a/h share a numerator, so their correlation cannot by itself show cross-mode transfer.',
                        'Only if evidence warrants it may a separately fixed warm-only temporal repeatability diagnostic follow; no learner authorized here.'],
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files}})
    print('PREPARED_NO_NEW_STATISTICS', sha(OUT / 'plan.json'), flush=True)


def describe():
    plan = read(OUT / 'plan.json')
    for p, digest in plan['source_sha256'].items():
        assert sha(ROOT / p) == digest, p
    original = read(SOURCE / 'summary.json')
    assert original['plan_sha256'] == sha(SOURCE / 'plan.json')
    assert original['artifacts']['households.csv'] == sha(SOURCE / 'households.csv')
    assert original['fit_error_only_not_validation']
    rows = pd.read_csv(SOURCE / 'households.csv')
    rows = rows.loc[rows.energy_lag.eq(1)].copy()
    assert rows.household_id.is_unique and rows.pairs.ge(672).all()
    support = rows.heating_positive_pairs.ge(48) & rows.cooling_positive_pairs.ge(48)
    finite_positive = np.isfinite(rows[COEFFICIENTS]).all(axis=1) & rows[COEFFICIENTS].gt(0).all(axis=1)
    selected = rows.loc[support & finite_positive].copy()
    assert len(selected) >= 3
    selected['a_over_c'] = selected.outdoor_gain / selected.cooling_gain
    selected['a_over_h'] = selected.outdoor_gain / selected.heating_gain
    selected['h_over_c'] = selected.heating_gain / selected.cooling_gain
    names = COEFFICIENTS + ['a_over_c', 'a_over_h', 'h_over_c']
    assert np.isfinite(selected[names]).all().all()
    path = OUT / 'fixed_supported_coefficients.csv'
    text = selected.to_csv(index=False)
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    result = {
        'plan_sha256': sha(OUT / 'plan.json'), 'source_only_no_raw_labels_fit_or_forecast': True,
        'all_lag1_households': len(rows), 'fixed_supported_households': int(support.sum()),
        'all_positive_supported_households': len(selected),
        'excluded_nonpositive_or_nonfinite_supported_households': rows.loc[support & ~finite_positive, 'household_id'].astype(int).tolist(),
        'nonpositive_or_nonfinite_coefficient_counts_all_households': {c: int((~np.isfinite(rows[c]) | rows[c].le(0)).sum()) for c in COEFFICIENTS},
        'equal_household_spearman_coefficients': selected[COEFFICIENTS].rank(method='average').corr().to_dict(),
        'equal_household_log_pearson_coefficients': np.log(selected[COEFFICIENTS]).corr().to_dict(),
        'quantiles': {c: {str(q): float(selected[c].quantile(q)) for q in [.1, .5, .9]} for c in names},
        'secondary_shared_numerator_ratio_spearman': float(selected[['a_over_c', 'a_over_h']].rank(method='average').corr().iloc[0, 1]),
        'source_subset_sha256': sha(path), 'interpretation_limit': plan['limitations'],
        'no_candidate_fit_score_or_acceptance': True}
    save(OUT / 'description.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'describe'])
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else describe()
