"""Frozen causal neural component. Validation targets never affect fitting.

Public interface: fit_predict(fit, valid, X, XV, directory, spec,
                             predict_only=False) -> Nx4 predictions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train_hvac import TARGETS,CATEGORICAL,score,log
from experiments import neural_baseline as architecture

CACHE=ROOT/'experiments/cache'
FOLDS={**architecture.FOLDS,'test':('2017-10-01','2018-01-01')}


def digest_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def frame_hash(frame,columns):
    h=hashlib.sha256(json.dumps([(c,str(frame[c].dtype)) for c in columns]).encode())
    for start in range(0,len(frame),32768):
        values=pd.util.hash_pandas_object(frame.iloc[start:start+32768][columns],index=False).to_numpy()
        h.update(values.tobytes())
    return h.hexdigest()


def source_hashes():
    return {str(p.relative_to(ROOT)):digest_file(p) for p in [Path(__file__),Path(architecture.__file__)]}


def make_anchor(frame,spec):
    midpoint=(frame.Indoor_CoolSetpoint+frame.Indoor_HeatSetpoint)/2
    result=np.zeros((len(frame),4),dtype='float32')
    result[:,0]=frame[spec['anchor_feature']].fillna(midpoint).fillna(spec['fallback_indoor_temperature']).to_numpy()
    if not np.isfinite(result).all():raise ValueError('Non-finite neural anchor')
    return result


def encode_known(frame,vocabularies):
    return np.column_stack([pd.Categorical(frame[c],categories=vocabularies[c]).codes.astype('int64')+1 for c in CATEGORICAL])


def device_for(spec):
    requested=spec.get('device','auto')
    name='mps' if requested=='auto' and torch.backends.mps.is_available() else ('cpu' if requested=='auto' else requested)
    return torch.device(name)


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def predict_model(model,frame,preprocess,spec,device):
    model.eval();result=np.empty((len(frame),4),dtype='float32')
    numeric_features=spec['numeric_features'];means=preprocess['means'];scales=preprocess['scales']
    with torch.inference_mode():
        for start in range(0,len(frame),spec['predict_batch_size']):
            part=frame.iloc[start:start+spec['predict_batch_size']]
            values=part[numeric_features].to_numpy(dtype='float32',copy=True)
            normalized=architecture.normalized_rows(values,np.arange(len(part)),means,scales)
            categories=encode_known(part,preprocess['vocabularies'])
            anchor=make_anchor(part,spec)
            p=model(torch.from_numpy(normalized).to(device),torch.from_numpy(categories).to(device),torch.from_numpy(anchor).to(device))
            result[start:start+len(part)]=p.cpu().numpy()
    result[:,1:]=result[:,1:].clip(min=0)
    if not np.isfinite(result).all():raise ValueError('Non-finite frozen neural prediction')
    return result


def fit_predict(fit,valid,X,XV,directory,spec,predict_only=False,feature_signature=None):
    """Fit fixed epochs or strictly load a compatible saved model, then predict.

    All normalization, category vocabulary, and initial intercepts use `fit`/`X`
    only. `valid` is used solely to check prediction row count; its labels are
    never read. Source, spec, training covariates, and training labels are hashed.
    """
    directory=Path(directory)
    if len(fit)!=len(X) or len(valid)!=len(XV):raise ValueError('Raw/features row count mismatch')
    if not fit.index.equals(X.index) or not valid.index.equals(XV.index):raise ValueError('Raw/features indices are not aligned')
    if spec['targets']!=TARGETS or spec['categorical_features']!=CATEGORICAL:raise ValueError('Unsupported target/category schema')
    if spec['early_stopping'] or len(spec['learning_rates'])!=spec['epochs']:raise ValueError('Frozen training requires a fixed complete LR schedule')
    if spec['numeric_clip']!=10.:raise ValueError('Numeric clipping must match the development architecture')
    for frame in (X,XV):
        if not set(spec['features']).issubset(frame.columns):raise ValueError('Missing frozen neural input features')
    X=X.loc[:,spec['features']];XV=XV.loc[:,spec['features']]
    expected={'spec_sha256':canonical_hash(spec),'source_sha256':source_hashes(),'feature_signature':feature_signature,
              'fit_sha256':frame_hash(fit,['id','timestamp','household_id']+TARGETS),
              'fit_features_sha256':frame_hash(X,spec['features'])}
    manifest_path=directory/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    compatible=manifest is not None and all(manifest.get(k)==v for k,v in expected.items())
    if compatible:
        for name,sha in manifest['artifact_sha256'].items():
            if not (directory/name).exists() or digest_file(directory/name)!=sha:
                compatible=False;break
    if predict_only and not compatible:
        raise ValueError('Predict-only neural cache missing or incompatible: refusing to train or reuse stale artifacts')
    torch.set_num_threads(spec['cpu_threads'])
    device=device_for(spec)
    if not compatible:
        directory.mkdir(parents=True,exist_ok=True)
        started=time.monotonic()
        torch.manual_seed(spec['seed'])
        if device.type=='mps' and hasattr(torch.mps,'manual_seed'):torch.mps.manual_seed(spec['seed'])
        numeric=X[spec['numeric_features']].to_numpy(dtype='float32',copy=True)
        fit_indices=np.arange(len(fit));observed=fit[TARGETS].notna().all(axis=1).to_numpy()
        train_indices=np.flatnonzero(observed)
        if not len(train_indices):raise ValueError('No fully observed training targets')
        means,scales=architecture.numeric_statistics(numeric,fit_indices)
        categories,vocabularies=architecture.encode_categories(X[CATEGORICAL],fit_indices)
        counts=[len(vocabularies[c])+1 for c in CATEGORICAL]
        anchor=make_anchor(X,spec)
        train_x=torch.from_numpy(architecture.normalized_rows(numeric,train_indices,means,scales)).to(device)
        train_c=torch.from_numpy(categories[train_indices]).to(device)
        train_anchor=torch.from_numpy(anchor[train_indices]).to(device)
        labels=fit.iloc[train_indices][TARGETS].to_numpy('float32')
        train_y=torch.from_numpy(labels).to(device)
        model=architecture.ResidualMLP(len(spec['numeric_features']),counts,**spec['architecture']).to(device)
        residual=labels-anchor[train_indices]
        bias=np.zeros((counts[0],4),dtype='float32');bias[0]=np.median(residual,axis=0)
        for k in range(1,counts[0]):
            own=residual[categories[train_indices,0]==k]
            bias[k]=np.median(own,axis=0) if len(own) else bias[0]
        with torch.no_grad():model.household_bias.weight.copy_(torch.from_numpy(bias).to(device))
        optimizer=torch.optim.AdamW(model.parameters(),lr=spec['learning_rates'][0],weight_decay=spec['optimizer']['weight_decay'])
        weights=torch.tensor(spec['loss_weights'],dtype=torch.float32,device=device)
        generator=np.random.default_rng(spec['seed']);history=[]
        log(f'Frozen NN: {len(train_indices):,} rows, {spec["epochs"]} fixed epochs, {device}; no validation monitoring')
        for epoch,lr in enumerate(spec['learning_rates'],1):
            model.train()
            for group in optimizer.param_groups:group['lr']=lr
            order=generator.permutation(len(train_indices));total=0.;seen=0
            for position in range(0,len(order),spec['batch_size']):
                idx=torch.from_numpy(order[position:position+spec['batch_size']]).to(device)
                optimizer.zero_grad(set_to_none=True)
                p=model(train_x[idx],train_c[idx],train_anchor[idx])
                loss=((p-train_y[idx]).abs().mean(dim=0)*weights).sum()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),spec['gradient_clip_norm'])
                optimizer.step()
                total+=float(loss.detach().cpu())*len(idx);seen+=len(idx)
            if not np.isfinite(total):raise ValueError('Non-finite neural training loss')
            history.append({'epoch':epoch,'learning_rate':lr,'training_weighted_mae_unclipped':total/seen})
            if epoch==1 or epoch%5==0 or epoch==spec['epochs']:log(f'Frozen NN epoch{epoch}: training MAE={total/seen:.6f}')
        checkpoint={'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    'n_numeric':len(spec['numeric_features']),'category_counts':counts,'architecture':spec['architecture']}
        temporary=directory/'model.pt.tmp';torch.save(checkpoint,temporary);temporary.replace(directory/'model.pt')
        with (directory/'preprocessing.npz.tmp').open('wb') as stream:np.savez(stream,means=means,scales=scales)
        (directory/'preprocessing.npz.tmp').replace(directory/'preprocessing.npz')
        atomic_json(directory/'vocabulary.json',vocabularies);atomic_json(directory/'spec.json',spec)
        atomic_json(directory/'training_history.json',history)
        artifacts=['model.pt','preprocessing.npz','vocabulary.json','spec.json','training_history.json']
        manifest={**expected,'artifact_sha256':{name:digest_file(directory/name) for name in artifacts},
                  'training_rows':len(train_indices),'scaler_rows':len(fit),'epochs':spec['epochs'],
                  'validation_used_for_fitting':False,'torch_version':torch.__version__,'numpy_version':np.__version__,
                  'pandas_version':pd.__version__,'device':str(device),'seconds':time.monotonic()-started,
                  'retraining_bitwise_determinism_claimed':False}
        atomic_json(manifest_path,manifest)
        del model,optimizer,train_x,train_c,train_anchor,train_y,numeric;gc.collect()
        if device.type=='mps':torch.mps.empty_cache()
    else:log('Load compatible frozen neural checkpoint')
    checkpoint=torch.load(directory/'model.pt',map_location='cpu',weights_only=True)
    model=architecture.ResidualMLP(checkpoint['n_numeric'],checkpoint['category_counts'],**checkpoint['architecture']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    with np.load(directory/'preprocessing.npz') as arrays:
        preprocess={'means':arrays['means'].copy(),'scales':arrays['scales'].copy(),
                    'vocabularies':json.loads((directory/'vocabulary.json').read_text())}
    result=predict_model(model,XV,preprocess,spec,device)
    del model,checkpoint;gc.collect()
    if device.type=='mps':torch.mps.empty_cache()
    return result


def load_features(split):
    base=pd.read_pickle(CACHE/f'{split}_features.pkl')
    extra=pd.read_pickle(CACHE/f'extra_features_{split}.pkl')
    thermal=pd.read_pickle(CACHE/f'thermal_features_{split}.pkl')
    return pd.concat([base,extra.loc[:,~extra.columns.str.startswith('future_')],thermal],axis=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,default=ROOT/'experiments/recipes/neural_frozen_v1.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'experiments/results/neural/frozen_v1')
    parser.add_argument('--folds',nargs='+',default=['march','august'],choices=list(FOLDS))
    parser.add_argument('--predict-only',action='store_true')
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    log(f'Use pre-frozen specification {args.spec}; SHA256={canonical_hash(spec)}')
    from train_optimized import checked_cache
    feature_signature=checked_cache()
    raw=pd.read_pickle(CACHE/'train.pkl');features=load_features('train')
    args.output_dir.mkdir(parents=True,exist_ok=True);reports={}
    for fold in args.folds:
        start,end=FOLDS[fold]
        train_mask=raw.timestamp.lt(pd.Timestamp(start,tz='UTC'))
        fit=raw.loc[train_mask].reset_index(drop=True);X=features.loc[train_mask].reset_index(drop=True)
        if fold=='test':valid=pd.read_pickle(CACHE/'test.pkl');XV=load_features('test')
        else:
            val_mask=raw.timestamp.ge(pd.Timestamp(start,tz='UTC'))&raw.timestamp.lt(pd.Timestamp(end,tz='UTC'))
            valid=raw.loc[val_mask].reset_index(drop=True);XV=features.loc[val_mask].reset_index(drop=True)
        destination=args.output_dir/fold
        prediction=fit_predict(fit,valid,X,XV,destination,spec,predict_only=args.predict_only,feature_signature=feature_signature)
        np.save(args.output_dir/f'{fold}_predictions.npy',prediction);np.save(args.output_dir/f'{fold}_ids.npy',valid.id.to_numpy())
        if fold!='test':
            reports[fold]=score(valid,prediction)
            atomic_json(args.output_dir/'metrics.json',reports)
            log(f'Frozen NN {fold}: post-fit weighted MAE={reports[fold]["weighted_mae"]:.6f}; {reports[fold]["mae"]}')


if __name__=='__main__':main()
