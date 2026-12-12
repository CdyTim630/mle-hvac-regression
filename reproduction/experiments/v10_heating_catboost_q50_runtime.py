"""Exact, reviewed CBM parameter-display serialization compatibility wrapper.

Keep the frozen candidate source/plan and the already trained April model.
Only three known float metadata fields may serialize to10 significant digits;
the saved predictions must still replay bitwise. No tolerance on predictions.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import copy
import json
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from experiments import v10_heating_catboost_q50 as candidate
OUT = candidate.OUT
RUN_OUT = OUT / 'runtime_compat'
SOURCE_SHA = 'ca54f36f1644df17602579ab522a97942c18c7e4ca0d782ff433af7ede670e4d'
PLAN_SHA = 'c35e25c21fe5801955b263c2da84e12cfa01582d1aa65e3990ffc208643cd729'
FLOAT_FIELDS = {'bayesian_matrix_reg', 'learning_rate', 'subsample'}


def metadata_equal(reloaded, before):
    assert set(reloaded) == set(before)
    for key, value in before.items():
        if reloaded[key] == value: continue
        assert key in FLOAT_FIELDS and type(value) is float and type(reloaded[key]) is float, key
        assert reloaded[key] == float(format(value, '.10g')), (key, value, reloaded[key])
    return True


def transformed_run():
    path = Path(candidate.__file__); assert candidate.sha(path) == SOURCE_SHA
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run']
    assert len(functions) == 1; function = copy.deepcopy(functions[0]); fit_edits = metadata_edits = 0
    for node in ast.walk(function):
        if isinstance(node, ast.If) and ast.unparse(node.test) == 'not replay' and any(
                isinstance(child, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'train_pool' for t in child.targets)
                for child in node.body):
            # Only April can reuse a model. It is pinned before any score.
            # September retains original no-existing-model assertion and fit.
            node.test = ast.parse("not replay and fold != 'april'", mode='eval').body; fit_edits += 1
        if isinstance(node, ast.Assert) and ast.unparse(node.test) == "model.get_all_params() == meta['actual_all_parameters']":
            node.test = ast.parse("metadata_equal(model.get_all_params(), meta['actual_all_parameters'])", mode='eval').body; metadata_edits += 1
    assert (fit_edits, metadata_edits) == (1, 1)
    tree = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    return tree, {'fit_block_only_April_pinned_model_reuse': fit_edits, 'metadata_assert_known3_float_serialization': metadata_edits}


def prepare():
    assert candidate.sha(OUT / 'plan.json') == PLAN_SHA
    assert not (OUT / 'april/metrics.json').exists() and not (OUT / 'april/candidate.npy').exists()
    assert not (OUT / 'september').exists()
    assert not (RUN_OUT / 'april/metrics.json').exists() and not (RUN_OUT / 'september').exists()
    _, edits = transformed_run()
    known = {'bayesian_matrix_reg': .10000000149011612, 'learning_rate': .05000000074505806, 'subsample': .8999999761581421}
    assert metadata_equal({k: float(format(v, '.10g')) for k, v in known.items()}, known)
    try: metadata_equal({'depth': 6.0000000001}, {'depth': 6.})
    except AssertionError: pass
    else: raise AssertionError('Cannot relax other fields')
    try: metadata_equal({'learning_rate': .06}, {'learning_rate': known['learning_rate']})
    except AssertionError: pass
    else: raise AssertionError('Cannot relax genuine parameter changes')
    files = [Path(__file__), Path(candidate.__file__), OUT / 'plan.json', OUT / 'development.log',
        OUT / 'independent_prefit_source_review.json', OUT / 'april/q50.cbm', OUT / 'april/manifest.json', OUT / 'april/first_q50.npy']
    meta = candidate.read(OUT / 'april/manifest.json'); assert meta['actual_tree_count'] == 1000
    assert {k: meta['actual_all_parameters'][k] for k in FLOAT_FIELDS} == known
    # Byte-identical copies let the unchanged original contract remain valid;
    # every new candidate artifact is isolated under this new output directory.
    for relative in ['plan.json', 'april/q50.cbm', 'april/manifest.json', 'april/first_q50.npy']:
        target = RUN_OUT / relative; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists(): assert candidate.sha(target) == candidate.sha(OUT / relative)
        else: shutil.copy2(OUT / relative, target)
        files.append(target)
    contract = {'declared_utc': datetime.now(timezone.utc).isoformat(), 'candidate_plan_sha256': PLAN_SHA,
        'reason': 'First April fit completed1000trees; before any candidate score, exact get_all_params dictionary assertion failed afterCBM reload because exactly3float display fields round to10significant digits.',
        'change_scope': edits, 'allowed_float_fields': sorted(FLOAT_FIELDS), 'comparison': 'All keys exact; every changed value must be a float in the whitelist and equal float(format(original,.10g)). No numerical closeness tolerance.',
        'resume': 'April uses only the pinned CBM, original manifest and first raw prediction; no April fit. September remains the unchanged original specification, only after April nonworse gate.',
        'new_output': str(RUN_OUT.relative_to(ROOT)), 'copied_inputs': 'Byte-identical original plan and April CBM/manifest/first_q50; all first candidate arrays/metrics and any September fit are written only under runtime_compat. Original directory artifacts never rewritten.',
        'prefit_revision': 'Before any wrapper execution or candidate score, archived the first wrapper/contract then isolated outputs per root review. Original candidate source/plan/model untouched.',
        'unchanged': 'Frozen candidate source/plan, fit labels/features, seed/parameters/count, probability/q1/q3, decoder, target scope, all gates. First predictions and reload remain array_equal.',
        'no_candidate_scores_known': True, 'actual_parameters_before_reload': known,
        'synthetic_checks': {'exact_10_significant_digit_serialization': True, 'nonwhitelist_changes_rejected': True, 'true_parameter_changes_rejected': True},
        'source_sha256': {str(p.relative_to(ROOT)): candidate.sha(p) for p in sorted(set(files))}}
    if (RUN_OUT / 'runtime_contract.json').exists(): contract['declared_utc'] = candidate.read(RUN_OUT / 'runtime_contract.json')['declared_utc']
    candidate.save(RUN_OUT / 'runtime_contract.json', contract)
    print('RUNTIME_PREPARED_NO_SCORE', candidate.sha(RUN_OUT / 'runtime_contract.json'), 'SOURCE', candidate.sha(__file__), flush=True)


def run(replay=False):
    contract = candidate.read(RUN_OUT / 'runtime_contract.json')
    assert contract['candidate_plan_sha256'] == PLAN_SHA
    for p, digest in contract['source_sha256'].items(): assert candidate.sha(ROOT / p) == digest, p
    tree, edits = transformed_run(); assert contract['change_scope'] == edits
    if not replay:
        assert not (RUN_OUT / 'april/metrics.json').exists() and not (RUN_OUT / 'april/candidate.npy').exists()
    namespace = dict(candidate.__dict__); namespace['metadata_equal'] = metadata_equal; namespace['OUT'] = RUN_OUT
    exec(compile(tree, str(Path(candidate.__file__)), 'exec'), namespace)
    namespace['run'](replay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('mode', choices=['prepare', 'run', 'replay']); args = parser.parse_args()
    prepare() if args.mode == 'prepare' else run(args.mode == 'replay')
