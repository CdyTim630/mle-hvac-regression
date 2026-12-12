# Scratch: how should history depth enter the stage-2 corrector? LHHO on the truncated simulation (+ optional union with the pure-blind simulation).
import sys, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
R=str(Path(__file__).resolve().parents[1]); sys.path.insert(0,R)
from experiments.hurdle import load_features
from experiments.v13_shift_stack import STAGE2, tree_ensemble, stage2_frame, OUT, full_tree_ensemble
from experiments.v13_shift_stack2 import depth_features
train=pd.read_pickle(R+'/experiments/cache/train.pkl'); test=pd.read_pickle(R+'/experiments/cache/test.pkl'); xtr=load_features('train','thermal'); xte=load_features('test','thermal')
yall=train.indoor_temperature.to_numpy(float); hall=train.household_id.to_numpy(); mall=train.timestamp.dt.month.to_numpy()
def sim(path,start=None):
    z=np.load(OUT/path); pos=z['pos']; p=tree_ensemble(z['sp'],z['tr'],z['local'],z['avail']); st=z['start'] if 'start' in z.files else np.full(len(pos),4)
    own,cool=depth_features(train,hall[pos],st); D=stage2_frame(xtr.iloc[pos],p); D['own_months']=own; D['own_cool_rows']=cool; D['short']=(st>=7).astype(float)
    return D.reset_index(drop=True),yall[pos]-p,hall[pos],mall[pos],st
Dt,et,ht,mt,st=sim('stage1_truncated_q1.npz'); Db,eb,hb,mb,sb=sim('stage1_blind_q1.npz')
base=[c for c in Dt.columns if c not in ('own_months','own_cool_rows','short')]
P=dict(STAGE2,num_threads=14)
def lhho(cols,union=False,seeds=(1,2,3)):
    res=[]
    for s in seeds:
        cv=np.zeros(len(Dt))
        for B in np.array_split(np.random.RandomState(s).permutation(np.unique(ht)),5):
            te=np.isin(ht,B); ok=~np.isnan(et)
            if union:
                keep=~np.isin(hb,B)&~np.isnan(eb); Xf=pd.concat([Dt.loc[~te&ok,cols],Db.loc[keep,cols]]); yf=np.concatenate([et[~te&ok],eb[keep]])
            else: Xf,yf=Dt.loc[~te&ok,cols],et[~te&ok]
            cv[te]=lgb.train(P,lgb.Dataset(Xf,yf),num_boost_round=400).predict(Dt.loc[te,cols])
        r=np.abs(et-cv); ok=~np.isnan(et); res.append([r[ok].mean(),r[ok&(st<=6)].mean(),r[ok&(st>=7)].mean()])
    return np.mean(res,axis=0)
ok=~np.isnan(et); print(f'stage-1 truncated: all {np.abs(et[ok]).mean():.4f}  joined Apr-Jun {np.abs(et[ok&(st<=6)]).mean():.4f}  joined Jul-Sep {np.abs(et[ok&(st>=7)]).mean():.4f}')
variants={'no depth feature':base,'own_months + cool rows':base+['own_months','own_cool_rows'],'cool rows only':base+['own_cool_rows'],'short flag (joined Jul-Sep)':base+['short']}
out={}
for u in [False,True]:
    for k,c in variants.items():
        m=lhho(c,u); out[(k,u)]=m; print(f'{k:30s} union_with_blind_sim={u!s:5s}  LHHO all {m[0]:.4f} | Apr-Jun joiners {m[1]:.4f} | Jul-Sep joiners {m[2]:.4f}',flush=True)
# test-time corrections for the main candidates
first=train.groupby('household_id').timestamp.min().dt.month; ts=test.household_id.map(first).to_numpy()
own,cool=depth_features(train,test.household_id.to_numpy(),ts); pf=full_tree_ensemble(test,xte,train)
DT=stage2_frame(xte,pf).reset_index(drop=True); DT['own_months']=np.minimum(10-ts,6).astype(float); DT['own_cool_rows']=cool; DT['short']=(ts>=7).astype(float)
gold=np.load(OUT/'g_indoor_test.npy')
for name,cols,u in [('nodepth_trunc',base,False),('short_union',base+['short'],True),('coolrows_union',base+['own_cool_rows'],True),('nodepth_union',base,True)]:
    okb=~np.isnan(eb); Xf=pd.concat([Dt.loc[ok,cols],Db.loc[okb,cols]]) if u else Dt.loc[ok,cols]; yf=np.concatenate([et[ok],eb[okb]]) if u else et[ok]
    g=lgb.train(P,lgb.Dataset(Xf,yf),num_boost_round=400).predict(DT[cols]); np.save(OUT/f'g3_{name}_test.npy',g)
    print(f'{name:16s} test mean g by join month',{int(j):round(float(g[ts==j].mean()),3) for j in range(1,10)},' corr with old g',round(float(np.corrcoef(g,gold)[0,1]),3))
