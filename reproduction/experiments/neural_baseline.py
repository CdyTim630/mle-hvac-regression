"""Train-only-scaled causal residual MLP, isolated from production artifacts."""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train_hvac import TARGETS,WEIGHTS,CATEGORICAL,score,log

CACHE=ROOT/'experiments/cache'
FOLDS={'april':('2017-04-01','2017-05-01'),'september':('2017-09-01','2017-10-01'),
       'march':('2017-03-01','2017-04-01'),'august':('2017-08-01','2017-09-01')}


class ResidualMLP(nn.Module):
    def __init__(self,n_numeric,category_counts,width=256,depth=3,dropout=.05):
        super().__init__()
        dims=[16,8,4]
        self.embeddings=nn.ModuleList([nn.Embedding(n,d,padding_idx=0) for n,d in zip(category_counts,dims)])
        self.household_bias=nn.Embedding(category_counts[0],4,padding_idx=0)
        nn.init.zeros_(self.household_bias.weight)
        layers=[];size=n_numeric*2+sum(dims)
        for _ in range(depth):
            layers.extend([nn.Linear(size,width),nn.SiLU(),nn.LayerNorm(width),nn.Dropout(dropout)])
            size=width
        self.network=nn.Sequential(*layers)
        self.head=nn.Linear(width,4)
        nn.init.normal_(self.head.weight,std=.005);nn.init.zeros_(self.head.bias)
        self.register_buffer('output_scale',torch.tensor([1.,3.,3.,5.]))

    def forward(self,numeric,categories,anchor):
        ids=categories
        if self.training:
            # A small amount of household dropout learns the unseen-house fallback.
            ids=categories.clone()
            ids[:,0]=torch.where(torch.rand(ids.shape[0],device=ids.device)<.05,0,ids[:,0])
        embedded=[embedding(ids[:,j]) for j,embedding in enumerate(self.embeddings)]
        hidden=self.network(torch.cat([numeric,*embedded],dim=1))
        return self.head(hidden)*self.output_scale+self.household_bias(ids[:,0])+anchor


def numeric_statistics(values,indices):
    count=np.zeros(values.shape[1],dtype=np.int64)
    total=np.zeros(values.shape[1],dtype=np.float64)
    square=np.zeros(values.shape[1],dtype=np.float64)
    for start in range(0,len(indices),32768):
        block=values[indices[start:start+32768]].astype('float64')
        present=np.isfinite(block)
        block=np.where(present,block,0.)
        count+=present.sum(axis=0);total+=block.sum(axis=0);square+=(block*block).sum(axis=0)
    mean=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    variance=np.divide(square,count,out=np.ones_like(total),where=count>0)-mean*mean
    scale=np.sqrt(np.maximum(variance,0.));scale[scale<1e-4]=1.
    return mean.astype('float32'),scale.astype('float32')


def normalized_rows(values,indices,mean,scale):
    out=np.empty((len(indices),values.shape[1]*2),dtype='float32')
    for start in range(0,len(indices),32768):
        block=values[indices[start:start+32768]]
        missing=~np.isfinite(block)
        centered=np.where(missing,0.,(block-mean)/scale).clip(-10,10)
        out[start:start+len(block),:values.shape[1]]=centered
        out[start:start+len(block),values.shape[1]:]=missing
    return out


def encode_categories(category_frame,fit_indices):
    columns=[];vocabularies={}
    for name in CATEGORICAL:
        levels=sorted(int(v) for v in category_frame.iloc[fit_indices][name].unique())
        vocabularies[name]=levels
        columns.append(pd.Categorical(category_frame[name],categories=levels).codes.astype('int64')+1)
    return np.column_stack(columns),vocabularies


def infer(model,numeric,categories,anchor,batch=16384):
    model.eval();parts=[]
    with torch.inference_mode():
        for start in range(0,len(numeric),batch):
            prediction=model(numeric[start:start+batch],categories[start:start+batch],anchor[start:start+batch])
            parts.append(prediction.cpu().numpy())
    prediction=np.concatenate(parts)
    prediction[:,1:]=prediction[:,1:].clip(min=0)
    if not np.isfinite(prediction).all():raise RuntimeError('Non-finite neural predictions')
    return prediction


def fit_fold(args,raw,numeric,categories,anchor,feature_names,fold,device,output):
    # Re-running one fold alone must use the same initialization as a full run.
    torch.manual_seed(args.seed)
    if device.type=='mps' and hasattr(torch.mps,'manual_seed'):torch.mps.manual_seed(args.seed)
    start,end=FOLDS[fold]
    fit_mask=raw.timestamp.lt(pd.Timestamp(start,tz='UTC')).to_numpy()
    valid_mask=(raw.timestamp.ge(pd.Timestamp(start,tz='UTC'))&raw.timestamp.lt(pd.Timestamp(end,tz='UTC'))).to_numpy()
    fit_indices=np.flatnonzero(fit_mask)
    train_indices=np.flatnonzero(fit_mask&raw[TARGETS].notna().all(axis=1).to_numpy())
    valid_indices=np.flatnonzero(valid_mask)
    valid=raw.iloc[valid_indices].reset_index(drop=True)
    means,scales=numeric_statistics(numeric,fit_indices)
    encoded,vocabularies=encode_categories(categories,fit_indices)
    counts=[len(vocabularies[c])+1 for c in CATEGORICAL]
    np.savez(output/f'{fold}_preprocessing.npz',mean=means,scale=scales)
    (output/f'{fold}_preprocessing.json').write_text(json.dumps({'numeric_features':feature_names,
        'categorical_features':CATEGORICAL,'category_vocabularies':vocabularies,
        'fit_before':start,'fit_rows':len(fit_indices)},indent=2))
    train_x=torch.from_numpy(normalized_rows(numeric,train_indices,means,scales)).to(device)
    valid_x=torch.from_numpy(normalized_rows(numeric,valid_indices,means,scales)).to(device)
    train_c=torch.from_numpy(encoded[train_indices]).to(device)
    valid_c=torch.from_numpy(encoded[valid_indices]).to(device)
    train_anchor=torch.from_numpy(anchor[train_indices]).to(device)
    valid_anchor=torch.from_numpy(anchor[valid_indices]).to(device)
    train_y_np=raw.iloc[train_indices][TARGETS].to_numpy('float32')
    train_y=torch.from_numpy(train_y_np).to(device)
    model=ResidualMLP(numeric.shape[1],counts,args.width,args.depth,args.dropout).to(device)
    # These are fitted intercept parameters, using training labels only.
    residual=train_y_np-anchor[train_indices]
    bias=np.zeros((counts[0],4),dtype='float32')
    bias[0]=np.median(residual,axis=0)
    for k in range(1,counts[0]):
        own=residual[encoded[train_indices,0]==k]
        bias[k]=np.median(own,axis=0) if len(own) else bias[0]
    with torch.no_grad():model.household_bias.weight.copy_(torch.from_numpy(bias).to(device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=2,min_lr=3e-5)
    weights=torch.tensor(WEIGHTS,dtype=torch.float32,device=device)
    generator=np.random.default_rng(args.seed)
    best=float('inf');best_epoch=0;best_state=None;best_prediction=None;history=[]
    beginning=time.monotonic()
    log(f'Neural {fold}: fit{len(train_indices):,}, valid{len(valid_indices):,}, device={device}, features={numeric.shape[1]}+missingflags+embeddings')
    for epoch in range(1,args.epochs+1):
        model.train();order=generator.permutation(len(train_indices));loss_sum=0.;seen=0
        epoch_start=time.monotonic()
        for position in range(0,len(order),args.batch_size):
            idx=torch.from_numpy(order[position:position+args.batch_size]).to(device)
            optimizer.zero_grad(set_to_none=True)
            p=model(train_x[idx],train_c[idx],train_anchor[idx])
            loss=((p-train_y[idx]).abs().mean(dim=0)*weights).sum()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            loss_sum+=float(loss.detach().cpu())*len(idx);seen+=len(idx)
        prediction=infer(model,valid_x,valid_c,valid_anchor,args.predict_batch_size)
        metrics=score(valid,prediction);value=metrics['weighted_mae']
        history.append({'epoch':epoch,'training_weighted_mae_unclipped':loss_sum/seen,'validation':metrics,
                        'learning_rate':optimizer.param_groups[0]['lr'],'seconds':time.monotonic()-epoch_start})
        log(f'Neural {fold} epoch{epoch}: train={loss_sum/seen:.6f} val={value:.6f} MAEs={list(metrics["mae"].values())} {history[-1]["seconds"]:.1f}s')
        if value<best-1e-5:
            best=value;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_prediction=prediction.copy()
            torch.save({'state_dict':best_state,'n_numeric':numeric.shape[1],'category_counts':counts,
                        'width':args.width,'depth':args.depth,'dropout':args.dropout},output/f'{fold}_model.pt')
            np.save(output/f'{fold}_predictions.npy',best_prediction)
            np.save(output/f'{fold}_ids.npy',valid.id.to_numpy())
        scheduler.step(value)
        (output/f'{fold}_history.json').write_text(json.dumps(history,indent=2))
        if epoch-best_epoch>=args.patience:break
    model.load_state_dict(best_state)
    replay=infer(model,valid_x,valid_c,valid_anchor,args.predict_batch_size)
    np.testing.assert_allclose(replay,best_prediction,rtol=1e-6,atol=1e-6)
    np.savez(output/f'{fold}_preprocessing.npz',mean=means,scale=scales)
    metadata={'fold':fold,'train_before':start,'valid_before':end,'train_rows':len(train_indices),
              'valid_rows':len(valid_indices),'best_epoch':best_epoch,'metrics':score(valid,best_prediction),
              'seconds':time.monotonic()-beginning,'numeric_features':feature_names,'categorical_features':CATEGORICAL,
              'category_vocabularies':vocabularies,'numeric_scaling_fit_rows':len(fit_indices),
              'numeric_scaling':'training-only mean/std; missing values normalized to0 plus missing flags; z clipped[-10,10]',
              'anchor':'indoor thermal_tau72_gain10_state -> setpoint midpoint ->72F; energies zero',
              'output':'raw scaled residuals + training-fitted household intercept + anchor; HVAC clipped only for evaluation',
              'loss':'0.4 indoor MAE +0.2 cooling MAE +0.2 heating MAE +0.2 fan MAE in original units',
              'prediction_replay_matches':True,'device':str(device),'torch_version':torch.__version__,'arguments':vars(args)}
    (output/f'{fold}_metrics.json').write_text(json.dumps(metadata,indent=2))
    log(f'Neural {fold} best={best:.6f} at epoch{best_epoch}')
    del model,optimizer,scheduler,train_x,valid_x,train_c,valid_c,train_anchor,valid_anchor,train_y
    gc.collect()
    if device.type=='mps':torch.mps.empty_cache()
    return metadata


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    selected='mps' if args.device=='auto' and torch.backends.mps.is_available() else ('cpu' if args.device=='auto' else args.device)
    device=torch.device(selected)
    if device.type=='mps' and hasattr(torch.mps,'manual_seed'):torch.mps.manual_seed(args.seed)
    output=ROOT/'experiments/results/neural'/args.tag;output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_pickle(CACHE/'train.pkl')
    base=pd.read_pickle(CACHE/'train_features.pkl')
    extra=pd.read_pickle(CACHE/'extra_features_train.pkl')
    thermal=pd.read_pickle(CACHE/'thermal_features_train.pkl')
    x=pd.concat([base,extra.loc[:,~extra.columns.str.startswith('future_')],thermal],axis=1)
    del base,extra,thermal
    categories=x[CATEGORICAL].copy()
    feature_names=[c for c in x.columns if c not in CATEGORICAL]
    numeric=x[feature_names].to_numpy(dtype='float32',copy=True)
    midpoint=(x.Indoor_CoolSetpoint+x.Indoor_HeatSetpoint)/2
    anchor=np.zeros((len(x),4),dtype='float32')
    anchor[:,0]=x.thermal_tau72_gain10_state.fillna(midpoint).fillna(72).to_numpy()
    assert np.isfinite(anchor).all()
    del x,midpoint;gc.collect()
    reports={}
    for fold in args.folds:
        reports[fold]=fit_fold(args,raw,numeric,categories,anchor,feature_names,fold,device,output)
        (output/'metrics.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='residual_mlp')
    p.add_argument('--folds',nargs='+',default=['april','september'],choices=list(FOLDS))
    p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=4096);p.add_argument('--predict-batch-size',type=int,default=16384)
    p.add_argument('--width',type=int,default=256);p.add_argument('--depth',type=int,default=3)
    p.add_argument('--dropout',type=float,default=.05);p.add_argument('--learning-rate',type=float,default=.001)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=20261008)
    p.add_argument('--device',choices=['auto','mps','cpu'],default='auto')
    run(p.parse_args())
