"""Combine aligned, already-frozen component predictions without refitting.

The tree recipe must match exactly; this only adds its declared neural mixture
and output quantization. Labels are read after predictions have been assembled.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import train_hvac as core
from train_optimized import finalize_prediction,digest,file_digest,FOLDS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',choices=['march','august'],required=True)
    parser.add_argument('--tree-dir',type=Path,default=ROOT/'optimized/frozen_v2')
    parser.add_argument('--neural-dir',type=Path,default=ROOT/'experiments/results/neural/frozen_v1')
    parser.add_argument('--recipe',type=Path,default=ROOT/'experiments/recipes/frozen_v3.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'optimized/frozen_v3')
    args=parser.parse_args()
    tree=args.tree_dir/args.fold
    recipe=json.loads(args.recipe.read_text())
    previous=json.loads((tree/'recipe.json').read_text())
    if previous.get('neural') or previous.get('energy_quantum') is not None:
        raise ValueError('Tree input is already augmented; refusing to mix or round it twice')
    if any(recipe[key]!=previous[key] for key in ['components','targets']):
        raise ValueError('Tree recipe changed; stored tree predictions are not reusable')
    neural_spec=json.loads((args.neural_dir/args.fold/'spec.json').read_text())
    if recipe['neural']['spec']!=neural_spec:raise ValueError('Neural specification mismatch')
    ids=np.load(tree/'ids.npy')
    if len(np.unique(ids))!=len(ids):raise ValueError('Duplicate IDs')
    np.testing.assert_array_equal(ids,np.load(args.neural_dir/f'{args.fold}_ids.npy'))
    paths=[tree/'predictions.npy',args.neural_dir/f'{args.fold}_predictions.npy']
    prediction=finalize_prediction(np.load(paths[0]),recipe,np.load(paths[1]))
    raw=pd.read_pickle(ROOT/'experiments/cache/train.pkl')
    valid=raw.set_index('id',drop=False).loc[ids]
    start,end=FOLDS[args.fold]
    if not (valid.timestamp.ge(pd.Timestamp(start,tz='UTC'))&valid.timestamp.lt(pd.Timestamp(end,tz='UTC'))).all():
        raise ValueError('Prediction IDs are outside the requested fold')
    seen=valid.household_id.isin(raw.loc[raw.timestamp.lt(pd.Timestamp(start,tz='UTC')),'household_id'].unique())
    out=args.output_dir/args.fold;out.mkdir(parents=True,exist_ok=True)
    np.save(out/'predictions.npy',prediction);np.save(out/'ids.npy',ids)
    core.save_json(out/'recipe.json',recipe)
    report={'recipe_sha256':digest(recipe),'fixed_rounds_no_validation_selection':True,
            'overall':core.score(valid,prediction),'seen':core.score(valid,prediction,seen),
            'cold':core.score(valid,prediction,valid.Outdoor_Temperature.lt(50)),
            'new_households':core.score(valid,prediction,~seen),
            'assembled_from_frozen_components':{str(p.relative_to(ROOT)):file_digest(p) for p in paths}}
    core.save_json(out/'metrics.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
