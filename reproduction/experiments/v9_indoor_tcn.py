"""Isolated v9 causal indoor TCN: only supplied covariates enter temporal state.

A fixed-length causal history is used for each output. Validation labels are
never passed to preprocessing, packing, fitting, or prediction. No teacher forcing.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

# Pure PyTorch process: never mix LightGBM and convolution OpenMP runtimes.
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'experiments/results/optimization_v9/indoor_tcn'
CATS=['household_id','schedule_code','schedule_kind']
NUMERIC=['Indoor_CoolSetpoint','Indoor_HeatSetpoint','Outdoor_Temperature','Outdoor_Humidity',
         'hour_sin','hour_cos','year_sin','year_cos','weekend','setpoint_gap','inverted_setpoints',
         'thermal_tau72_gain10_state','thermal_tau72_gain10_cooldemand','thermal_tau72_gain10_heatdemand',
         'thermal_tau6_gain0_state','thermal_tau24_gain5_state']
FOLDS={'april':('2017-04-01','2017-05-01'),'september':('2017-09-01','2017-10-01'),
       'march':('2017-03-01','2017-04-01'),'august':('2017-08-01','2017-09-01'),
       'winter':('2017-02-01','2017-03-01')}
SPEC={'seed':20261015,'numeric_features':NUMERIC,'categorical_features':CATS,'channels':48,
      'dilations':[1,2,4,8,16,32,64],'kernel_size':3,'dropout':.05,'household_dropout':.05,
      'embedding_dims':[16,8,4],'epochs':36,'learning_rates':[.001]*18+[.0003]*12+[.0001]*6,
      'optimizer':{'name':'AdamW','weight_decay':.0001},'gradient_clip_norm':5.,'cpu_threads':2,
      'core_length':256,'batch_size':16,'device':'auto','numeric_clip':10.,'early_stopping':False,
      'anchor_feature':'thermal_tau72_gain10_state','fallback_indoor_temperature':72.,
      'blend_weights':[.25,.5,1.],'selection':'Both development indoor MAE deltas <= 0, mean weighted delta <= -0.001; choose smallest mean weighted delta, tie smaller weight.',
      'confirmation':'March and August forward mean indoor delta < 0; each forward <= +0.01; winter <= +0.01. Fixed architecture, epochs, LR and development-selected blend.',
      'loss':'MAE of indoor_temperature in Fahrenheit, observed fit labels only',
      'receptive_field':255,'training_label_initialization':'train-only per-household residual median; unknown uses pooled training residual median',
      'temporal_normalization':'LayerNorm over channels independently per time point; no temporal pooling or BatchNorm'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError(f'Refuse changed artifact overwrite: {path}')
    else:path.write_text(text)


def ahash(a):
    a=np.ascontiguousarray(a);return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def anchor(x,spec):
    return x[spec['anchor_feature']].fillna((x.Indoor_CoolSetpoint+x.Indoor_HeatSetpoint)/2).fillna(spec['fallback_indoor_temperature']).to_numpy('float32')


def preprocessing(x,fit_positions,spec):
    fit=x.iloc[fit_positions];a=fit[spec['numeric_features']].to_numpy('float64')
    means=np.nanmean(a,axis=0);means=np.where(np.isfinite(means),means,0.)
    scales=np.nanstd(a,axis=0);scales=np.where(np.isfinite(scales)&(scales>=1e-4),scales,1.)
    vocab={c:sorted(int(k) for k in fit[c].unique()) for c in CATS}
    return {'means':means.astype('float32').tolist(),'scales':scales.astype('float32').tolist(),'vocabularies':vocab}


class CausalBlock(nn.Module):
    def __init__(self,width,dilation,kernel,dropout):
        super().__init__();self.left=(kernel-1)*dilation
        self.conv=nn.Conv1d(width,width,kernel,dilation=dilation)
        self.norm=nn.LayerNorm(width);self.drop=nn.Dropout(dropout)
    def forward(self,x):
        z=self.conv(F.pad(x,(self.left,0)))
        z=self.norm(z.transpose(1,2)).transpose(1,2)
        return x+self.drop(F.silu(z))


class IndoorTCN(nn.Module):
    def __init__(self,n_numeric,counts,spec):
        super().__init__();self.hh_dropout=spec['household_dropout']
        self.embeddings=nn.ModuleList([nn.Embedding(n,d,padding_idx=0) for n,d in zip(counts,spec['embedding_dims'])])
        self.household_bias=nn.Embedding(counts[0],1);nn.init.zeros_(self.household_bias.weight)
        self.project=nn.Conv1d(n_numeric*2+sum(spec['embedding_dims']),spec['channels'],1)
        self.blocks=nn.ModuleList([CausalBlock(spec['channels'],d,spec['kernel_size'],spec['dropout']) for d in spec['dilations']])
        self.head=nn.Conv1d(spec['channels'],1,1)
        nn.init.normal_(self.head.weight,std=.005);nn.init.zeros_(self.head.bias)
    def forward(self,numeric,categories,offset):
        # One household dropout choice per whole chunk, consistent across its history.
        c=categories
        if self.training and self.hh_dropout:
            c=c.clone();drop=torch.rand((len(c),1),device=c.device)<self.hh_dropout
            c[:,:,0]=torch.where(drop,0,c[:,:,0])
        em=[v(c[:,:,j]) for j,v in enumerate(self.embeddings)]
        x=self.project(torch.cat([numeric,*em],dim=-1).transpose(1,2))
        for block in self.blocks:x=block(x)
        return self.head(x).squeeze(1)+self.household_bias(c[:,:,0]).squeeze(-1)+offset


@dataclass
class Packed:
    numeric:np.ndarray
    categories:np.ndarray
    anchors:np.ndarray
    labels:np.ndarray
    label_mask:np.ndarray
    row_positions:np.ndarray
    groups:list


def pack(raw,x,prep,spec,fit_labels=None):
    """Reindex each home to exact 30min; fit_labels alone supplies optional targets.

    raw is restricted to metadata before access. `fit_labels` is indexed by row
    position and contains only training rows. Missing historical grid positions
    have normalized zero + missing indicators, unknown categories and anchor72.
    """
    raw=raw[['id','timestamp','household_id']].reset_index(drop=True)
    if len(raw)!=len(x) or raw.duplicated(['household_id','timestamp']).any():raise ValueError('Bad row alignment')
    values=x[spec['numeric_features']].to_numpy('float32');missing=~np.isfinite(values)
    norm=np.clip(np.where(missing,0.,(values-np.array(prep['means']))/np.array(prep['scales'])),-spec['numeric_clip'],spec['numeric_clip']).astype('float32')
    norm=np.concatenate([norm,missing.astype('float32')],axis=1)
    cats=np.column_stack([x[c].map({v:i+1 for i,v in enumerate(prep['vocabularies'][c])}).fillna(0).to_numpy('int64') for c in CATS])
    a=anchor(x,spec); nf=norm.shape[1];dummy=np.r_[np.zeros(nf//2),np.ones(nf//2)].astype('float32')
    pieces=[dummy[None,:]];cp=[np.zeros((1,3),dtype='int64')];ap=[np.array([72.],dtype='float32')]
    yp=[np.zeros(1,dtype='float32')];mp=[np.zeros(1,dtype=bool)];positions=np.empty(len(raw),dtype='int64');groups=[];cursor=1
    labels=np.full(len(raw),np.nan,dtype='float32')
    if fit_labels is not None:
        assert fit_labels.index.is_unique
        labels[fit_labels.index.to_numpy(dtype='int64')]=fit_labels.to_numpy('float32')
    for hh,group in raw.groupby('household_id',sort=True):
        group=group.sort_values('timestamp');ticks=((group.timestamp-group.timestamp.min()).dt.total_seconds()/1800).to_numpy()
        if not np.all(ticks==ticks.astype('int64')):raise ValueError('Non-30min grid')
        ticks=ticks.astype('int64');n=int(ticks[-1]+1);ix=group.index.to_numpy()
        xx=np.tile(dummy,(n,1));cc=np.zeros((n,3),dtype='int64');aa=np.full(n,72.,dtype='float32');yy=np.zeros(n,dtype='float32');mm=np.zeros(n,dtype=bool)
        xx[ticks]=norm[ix];cc[ticks]=cats[ix];aa[ticks]=a[ix];observed=np.isfinite(labels[ix]);yy[ticks[observed]]=labels[ix[observed]];mm[ticks[observed]]=True
        positions[ix]=cursor+ticks;groups.append((cursor,cursor+n,int(hh),str(group.timestamp.min())))
        pieces.append(xx);cp.append(cc);ap.append(aa);yp.append(yy);mp.append(mm);cursor+=n
    return Packed(np.concatenate(pieces),np.concatenate(cp),np.concatenate(ap),np.concatenate(yp),np.concatenate(mp),positions,groups)


def chunks(data,selected_rows,spec):
    selected=np.zeros(len(data.labels),dtype=bool);selected[data.row_positions[selected_rows]]=True
    descriptors=[]
    for start,end,hh,stamp in data.groups:
        requested=np.flatnonzero(selected[start:end])
        if not len(requested):continue
        first=int(requested[0]);last=int(requested[-1])+1
        for left in range(first,last,spec['core_length']):
            right=min(left+spec['core_length'],last)
            if selected[start+left:start+right].any():descriptors.append((start+left,start,start+right))
    return np.asarray(descriptors,dtype='int64').reshape(-1,3),selected


def batch(data,descriptors,spec,device):
    burn=spec['receptive_field']-1;length=burn+spec['core_length']
    ix=descriptors[:,0,None]-burn+np.arange(length)[None,:]
    ok=(ix>=descriptors[:,1,None])&(ix<descriptors[:,2,None]);ix=np.where(ok,ix,0)
    xx=torch.from_numpy(data.numeric[ix]).to(device);cc=torch.from_numpy(data.categories[ix]).to(device);aa=torch.from_numpy(data.anchors[ix]).to(device)
    return xx,cc,aa,ix


def predict(model,data,rows,spec,device):
    desc,requested=chunks(data,rows,spec);result=np.full(len(data.labels),np.nan,dtype='float32');burn=spec['receptive_field']-1
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(desc),spec['batch_size']):
            x,c,a,ix=batch(data,desc[start:start+spec['batch_size']],spec,device)
            p=model(x,c,a)[:,burn:].cpu().numpy();out=ix[:,burn:];use=(out!=0)&requested[out]
            result[out[use]]=p[use]
    result=result[data.row_positions[rows]]
    if not np.isfinite(result).all():raise ValueError('Incomplete/nonfinite temporal predictions')
    return result


def fit_model(data,fit_rows,spec,counts,device):
    """Fixed training, no validation access, no validation-based scheduling."""
    torch.manual_seed(spec['seed'])
    if device.type=='mps':torch.mps.manual_seed(spec['seed'])
    model=IndoorTCN(len(spec['numeric_features']),counts,spec).to(device)
    pos=data.row_positions[fit_rows];seen=data.label_mask[pos];pos=pos[seen]
    if not len(pos):raise ValueError('No observed training labels')
    resid=data.labels[pos]-data.anchors[pos];hh=data.categories[pos,0]
    bias=np.full((counts[0],1),np.median(resid),dtype='float32')
    for k in range(1,counts[0]):
        own=resid[hh==k]
        if len(own):bias[k]=np.median(own)
    with torch.no_grad():model.household_bias.weight.copy_(torch.from_numpy(bias).to(device))
    desc,requested=chunks(data,fit_rows,spec);rng=np.random.default_rng(spec['seed']);history=[];burn=spec['receptive_field']-1
    opt=torch.optim.AdamW(model.parameters(),lr=spec['learning_rates'][0],weight_decay=spec['optimizer']['weight_decay'])
    for epoch,lr in enumerate(spec['learning_rates'],1):
        started=time.monotonic();model.train();total=0.;n=0
        for g in opt.param_groups:g['lr']=lr
        order=rng.permutation(len(desc))
        for k in range(0,len(order),spec['batch_size']):
            xx,cc,aa,ix=batch(data,desc[order[k:k+spec['batch_size']]],spec,device);ix=ix[:,burn:]
            use=(ix!=0)&requested[ix]&data.label_mask[ix]
            if not use.any():continue
            yy=torch.from_numpy(data.labels[ix]).to(device);mask=torch.from_numpy(use).to(device)
            opt.zero_grad(set_to_none=True);p=model(xx,cc,aa)[:,burn:];loss=(p[mask]-yy[mask]).abs().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),spec['gradient_clip_norm']);opt.step()
            count=int(use.sum());n+=count;total+=float(loss.detach().cpu())*count
        history.append({'epoch':epoch,'lr':lr,'training_mae':total/n,'observed_labels':n,'seconds':time.monotonic()-started})
        print(json.dumps(history[-1]),flush=True)
    return model,history


def read_features():
    cache=ROOT/'experiments/cache';raw=pd.read_pickle(cache/'train.pkl');a=pd.read_pickle(cache/'train_features.pkl');t=pd.read_pickle(cache/'thermal_features_train.pkl')
    x=pd.concat([a,t],axis=1).loc[:,NUMERIC+CATS]
    assert len(x)==len(raw) and raw.index.equals(x.index)
    return raw,x


def baseline(fold):
    if fold in ['april','september']:
        ip=ROOT/f'experiments/results/neural/residual_mlp_long/{fold}_ids.npy';p=ROOT/f'experiments/results/neural/{fold}_frozen_v3_development.npy';col=0
    elif fold=='winter':ip=ROOT/'optimized/winter_indoor/ids.npy';p=ROOT/'optimized/winter_indoor/blend_25pct_neural.npy';col=None
    else:ip=ROOT/f'optimized/frozen_v4/{fold}/ids.npy';p=ROOT/f'optimized/frozen_v4/{fold}/predictions.npy';col=0
    a=np.load(p);return np.load(ip),a[:,col] if col is not None else a,{'ids':{'path':str(ip.relative_to(ROOT)),'sha256':sha(ip)},'predictions':{'path':str(p.relative_to(ROOT)),'sha256':sha(p)}}


def run(fold,replay=False):
    plan=json.loads((OUT/'plan.json').read_text());spec=plan['spec'];assert plan['source_sha256']==sha(__file__)
    if fold not in plan['development']:
        selection=json.loads((OUT/'selection.json').read_text())
        if not selection['accepted']:raise ValueError('Development rejected; no confirmation fits allowed')
    for name,digest in plan['input_sha256'].items():assert sha(ROOT/name)==digest,name
    torch.set_num_threads(spec['cpu_threads']);device=torch.device('mps' if torch.backends.mps.is_available() and spec['device']=='auto' else 'cpu')
    raw,x=read_features();start,end=map(lambda s:pd.Timestamp(s,tz='UTC'),FOLDS[fold])
    fm=raw.timestamp.lt(start) if fold!='winter' else raw.timestamp.ge(pd.Timestamp('2017-04-01',tz='UTC'))
    vm=raw.timestamp.ge(start)&raw.timestamp.lt(end);fi=np.flatnonzero(fm.to_numpy());vi=np.flatnonzero(vm.to_numpy())
    prep=preprocessing(x,fi,spec);labels=raw.loc[fm,'indoor_temperature'];data=pack(raw,x,prep,spec,labels);counts=[len(prep['vocabularies'][c])+1 for c in CATS]
    d=OUT/fold
    if replay:
        manifest=json.loads((d/'manifest.json').read_text());assert manifest['source_sha256']==sha(__file__)
        for name,digest in manifest['artifact_sha256'].items():assert sha(d/name)==digest,name
        assert json.loads((d/'preprocessing.json').read_text())==prep
        # No call to fit_model/optimizer is permitted in replay mode.
        model=IndoorTCN(len(NUMERIC),counts,spec).to(device)
        state=torch.load(d/'model.pt',map_location='cpu',weights_only=True);model.load_state_dict(state)
    else:
        if (d/'manifest.json').exists():raise ValueError('Existing completed fold; use --replay')
        d.mkdir(parents=True,exist_ok=True);model,history=fit_model(data,fi,spec,counts,device)
        torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},d/'model.pt')
        save(d/'training_history.json',history);save(d/'preprocessing.json',prep)
        # Always generate scored predictions from the stored checkpoint.
        model.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True))
    pred=predict(model,data,vi,spec,device);ids=raw.iloc[vi].id.to_numpy();bid,b,provenance=baseline(fold);np.testing.assert_array_equal(ids,bid)
    if fold in plan['baselines']:assert provenance==plan['baselines'][fold]
    y=raw.iloc[vi].indoor_temperature.to_numpy();observed=np.isfinite(y);base_mae=float(np.mean(abs(y[observed]-b[observed])))
    scores={}
    for w in spec['blend_weights']:
        p=(1-w)*b+w*pred;m=float(np.mean(abs(y[observed]-p[observed])))
        scores[str(w)]={'mae':m,'indoor_delta':m-base_mae,'weighted_delta':.4*(m-base_mae)}
    report={'fold':fold,'baseline_mae':base_mae,'candidate_mae':float(np.mean(abs(y[observed]-pred[observed]))),'blend_scores':scores,'observed_rows':int(observed.sum()),'households':int(raw.iloc[vi].household_id.nunique()),'baseline_sources':provenance}
    if replay:
        np.testing.assert_array_equal(pred,np.load(d/'predictions.npy'));np.testing.assert_array_equal(ids,np.load(d/'ids.npy'))
        assert report==json.loads((d/'metrics.json').read_text());save(d/'replay_audit.json',{'passed':True,'prediction_exact':True,'training_calls':0,'source_sha256':sha(__file__)})
    else:
        np.save(d/'predictions.npy',pred);np.save(d/'ids.npy',ids);save(d/'metrics.json',report)
        names=['model.pt','training_history.json','preprocessing.json','predictions.npy','ids.npy','metrics.json']
        save(d/'manifest.json',{'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),'spec':spec,'device':str(device),'fit_ids_hash':ahash(raw.iloc[fi].id.to_numpy()),'fit_label_hash':ahash(labels.to_numpy()),'evaluation_ids_hash':ahash(ids),'validation_targets_used_by_training':False,'artifact_sha256':{n:sha(d/n) for n in names}})
    print(json.dumps(report,indent=2),flush=True)


def select():
    plan=json.loads((OUT/'plan.json').read_text());spec=plan['spec'];assert plan['source_sha256']==sha(__file__)
    metrics={f:json.loads((OUT/f/'metrics.json').read_text()) for f in plan['development']}
    decisions=[]
    for w in spec['blend_weights']:
        deltas=[metrics[f]['blend_scores'][str(w)]['weighted_delta'] for f in plan['development']]
        decisions.append({'weight':w,'weighted_deltas':deltas,'mean_weighted_delta':float(np.mean(deltas)),
                          'accepted':bool(max(deltas)<=0 and np.mean(deltas)<=-.001)})
    eligible=[d for d in decisions if d['accepted']]
    selected=min(eligible,key=lambda d:(d['mean_weighted_delta'],d['weight'])) if eligible else None
    result={'accepted':bool(eligible),'selected':selected,'candidates':decisions,'no_additional_weight_search':True,
            'source_sha256':sha(__file__),'plan_sha256':sha(OUT/'plan.json'),
            'metrics_sha256':{f:sha(OUT/f/'metrics.json') for f in plan['development']}}
    save(OUT/'selection.json',result);print(json.dumps(result,indent=2))


def prepare():
    files=['experiments/cache/train.pkl','experiments/cache/train_features.pkl','experiments/cache/thermal_features_train.pkl']
    p={'declared_utc':datetime.now(timezone.utc).isoformat(),'spec':SPEC,'source_sha256':sha(__file__),'input_sha256':{p:sha(ROOT/p) for p in files},'development':['april','september'],'confirmations':['march','august','winter'],'no_test_targets':True,'status':'plan_only_no_formal_fits_started'}
    for fold in ['april','september']:p.setdefault('baselines',{})[fold]=baseline(fold)[2]
    save(OUT/'plan.json',p);print(json.dumps({'plan':str(OUT/'plan.json'),'sha256':sha(OUT/'plan.json')},indent=2))


def selfcheck():
    """Synthetic guards use untrained models, no optimizer, no competition labels."""
    torch.set_num_threads(2);torch.manual_seed(SPEC['seed']);spec=copy.deepcopy(SPEC);spec.update(channels=8,dilations=[1,2,4],receptive_field=15,dropout=0.,household_dropout=0.,core_length=16,batch_size=2)
    n=80;raw=pd.DataFrame({'id':np.arange(n),'household_id':np.repeat([1,2],40),'timestamp':list(pd.date_range('2017-01-01',periods=40,freq='30min',tz='UTC'))*2})
    rng=np.random.default_rng(3);x=pd.DataFrame(rng.normal(size=(n,len(NUMERIC))),columns=NUMERIC);x['Indoor_CoolSetpoint']=74;x['Indoor_HeatSetpoint']=66;x[spec['anchor_feature']]=70;x['household_id']=raw.household_id;x['schedule_code']=1;x['schedule_kind']=1
    fi=np.r_[np.arange(24),np.arange(40,64)];vi=np.r_[np.arange(24,40),np.arange(64,80)];prep=preprocessing(x,fi,spec);data=pack(raw,x,prep,spec);model=IndoorTCN(len(NUMERIC),[3,2,2],spec).eval();cpu=torch.device('cpu')
    p=predict(model,data,vi,spec,cpu)
    changed=raw.copy();changed['indoor_temperature']=1e12;changed['fan_energy']=-1e20
    np.testing.assert_array_equal(p,predict(model,pack(changed,x,prep,spec),vi,spec,cpu))
    # Change only future supplied weather for home1 after t32: earlier outputs stable.
    xx=x.copy();xx.loc[32:39,'Outdoor_Temperature']=1000
    future=predict(model,pack(raw,xx,prep,spec),vi,spec,cpu)
    np.testing.assert_array_equal(p[:8],future[:8]);np.testing.assert_array_equal(p[16:],future[16:])
    # Chunk boundary invariance within floating-point reduction tolerance.
    s2=copy.deepcopy(spec);s2['core_length']=11;chunk=predict(model,data,vi,s2,cpu)
    np.testing.assert_allclose(p,chunk,rtol=0,atol=1e-5)
    order=rng.permutation(len(vi));np.testing.assert_array_equal(p[order],predict(model,data,vi[order],spec,cpu))
    # Unknown vocabulary, missing covariates, and a real missing 30min row.
    xx=x.copy();xx.loc[vi,CATS]=999;xx.loc[vi,NUMERIC]=np.nan
    unknown=pack(raw,xx,prep,spec);assert np.isfinite(predict(model,unknown,vi,spec,cpu)).all()
    drop=raw.index!=27;gap=pack(raw.loc[drop].reset_index(drop=True),x.loc[drop].reset_index(drop=True),prep,spec);assert len(gap.numeric)==len(data.numeric)
    # Only train inputs alter preprocessing; validation covariates remain excluded.
    assert preprocessing(xx,fi,spec)==prep
    # Saved weights replay is independent of any optimizer or target value.
    with tempfile.TemporaryDirectory() as temp:
        checkpoint=Path(temp)/'model.pt';torch.save(model.state_dict(),checkpoint)
        saved=IndoorTCN(len(NUMERIC),[3,2,2],spec).eval()
        saved.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        np.testing.assert_array_equal(p,predict(saved,data,vi,spec,cpu))
    # Real chronological prefix: extending the provided frame into the future
    # cannot alter an earlier output. No real labels are used in this check.
    real_raw,real_x=read_features();hh=real_raw.household_id.iloc[0]
    take=real_raw.index[real_raw.household_id.eq(hh)][:1400]
    rr=real_raw.loc[take,['id','timestamp','household_id']].reset_index(drop=True)
    rx=real_x.loc[take].reset_index(drop=True);assert len(rx)>=1200
    rp=preprocessing(rx,np.arange(600),SPEC);real_data=pack(rr,rx,rp,SPEC)
    real_model=IndoorTCN(len(NUMERIC),[len(rp['vocabularies'][c])+1 for c in CATS],SPEC).eval()
    all_rows=np.arange(600,len(rr));full_prediction=predict(real_model,real_data,all_rows,SPEC,cpu)
    prefix_stop=1000
    prefix_data=pack(rr.iloc[:prefix_stop],rx.iloc[:prefix_stop],rp,SPEC)
    prefix_prediction=predict(real_model,prefix_data,np.arange(600,prefix_stop),SPEC,cpu)
    np.testing.assert_allclose(full_prediction[:prefix_stop-600],prefix_prediction,rtol=0,atol=1e-5)
    altered=rx.copy();altered.loc[prefix_stop:,'Outdoor_Temperature']+=200
    changed_prediction=predict(real_model,pack(rr,altered,rp,SPEC),all_rows,SPEC,cpu)
    np.testing.assert_array_equal(full_prediction[:prefix_stop-600],changed_prediction[:prefix_stop-600])
    assert np.max(abs(full_prediction[prefix_stop-600:]-changed_prediction[prefix_stop-600:]))>0
    real_guard={'rows':len(rr),'household':int(hh),'past_preprocessing_rows':600,'prefix_end_exclusive':prefix_stop,
                'prefix_outputs_compared':prefix_stop-600,'prefix_max_abs_difference':float(np.max(abs(full_prediction[:prefix_stop-600]-prefix_prediction))),
                'future_perturbation_prefix_max_abs_difference':float(np.max(abs(full_prediction[:prefix_stop-600]-changed_prediction[:prefix_stop-600]))),
                'future_perturbation_changes_future_outputs':True,'training_labels_read':False,'optimizer_steps':0}
    # CPU device synthetic cost measurement with full architecture, no optimizer.
    benchmark_device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu');full=IndoorTCN(len(NUMERIC),[201,64,5],SPEC).to(benchmark_device)
    length=SPEC['core_length']+SPEC['receptive_field']-1;z=torch.randn(SPEC['batch_size'],length,len(NUMERIC)*2,device=benchmark_device);c=torch.zeros(SPEC['batch_size'],length,3,dtype=torch.long,device=benchmark_device);a=torch.full((SPEC['batch_size'],length),70.,device=benchmark_device)
    def sync():
        if benchmark_device.type=='mps':torch.mps.synchronize()
    sync();times=[]
    for k in range(4):
        begin=time.monotonic();full.zero_grad();loss=full(z,c,a)[:,-SPEC['core_length']:].square().mean();loss.backward();sync();times.append(time.monotonic()-begin)
    cost={'device':str(benchmark_device),'parameters':sum(p.numel() for p in full.parameters()),'batch_size':SPEC['batch_size'],'sequence_length':length,'forward_backward_seconds_excluding_first':float(np.median(times[1:])),'synthetic_only':True,'optimizer_steps':0,'retraining_bitwise_determinism_claimed':False}
    report={'passed':True,'causal_future_covariate_invariance':True,'household_isolation':True,'validation_target_invariance':True,'arbitrary_requested_row_order':True,'different_chunk_boundary_max_difference':float(np.max(abs(p-chunk))),'unknown_missing_finite':True,'missing_time_grid_preserved':True,'preprocessing_training_only':True,'saved_checkpoint_replay_exact':True,'real_prefix_guard':real_guard,'benchmark':cost,'source_sha256':sha(__file__)}
    save(OUT/'selfcheck.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--selfcheck',action='store_true');p.add_argument('--select',action='store_true');p.add_argument('--fold',choices=list(FOLDS));p.add_argument('--replay',action='store_true');args=p.parse_args()
    if args.selfcheck:selfcheck()
    elif args.prepare:prepare()
    elif args.select:select()
    elif args.fold:run(args.fold,args.replay)
    else:p.error('Specify --prepare, --selfcheck or --fold')
