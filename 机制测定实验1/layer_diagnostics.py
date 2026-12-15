#!/usr/bin/env python3
"""Offline, training-neutral, layerwise Tanh saturation and task Jacobian diagnostic."""
import sys,math,time,random,argparse
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,'/mnt/data/local_learning_mechanism')
from mechanism import InstrumentedEvent
import run as ref

@torch.no_grad()
def scan(net,x,y,seed,method,epoch):
    H=net.depth;aa,bb=net.fwd(x)
    dims=['shallow_0_15','middle_16_31','deep_32_48']
    bands=[range(0,16),range(16,32),range(32,H)]
    entries=[]
    for b,(acts,branch) in enumerate(((aa,net.a),(bb,net.b))):
        d=ref.output_delta(acts[-1],y)
        records=[]
        for j in range(H-1,-1,-1):
            d=(d@branch.W[j+1])*(1-acts[j+1].square())
            p=acts[j+1]
            records.append({'j':j,'deriv':float((1-p.square()).mean()),
                'saturated':float((p.abs()>.95).float().mean()),
                'activation_rms':float((p.square().mean().sqrt())),
                'task_delta_rms':float((d.square().mean().sqrt())),
                'grad_norm':float((d.T@acts[j]/len(y)).norm())})
        records=sorted(records,key=lambda r:r['j'])
        for name,idx in zip(dims,bands):
            r=dict(seed=seed,method=method,epoch=epoch,branch=b,segment=name)
            for k in ['deriv','saturated','activation_rms','task_delta_rms','grad_norm']:
                r[k]=float(np.mean([records[j][k] for j in idx]))
            r['layer_align']=float(np.mean([.5*(aa[j+1]-bb[j+1]).square().mean().item() for j in idx]))
            entries.append(r)
    return entries

@torch.no_grad()
def go(seed,method,epochs=25,lr=.05):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,_,_=ref.data(seed);H=49;net=ref.Net(Xtr.shape[1],H)
    r=InstrumentedEvent(H,lr,1.,'current',method)
    rows=[];t=0
    for ep in range(epochs+1):
        if ep in [0,3,5,10,15,20,25]:
            rows+=scan(net,Xtr[:128],ytr[:128],seed,method,ep)
        if ep==epochs:break
        ids=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for sub in np.array_split(ids,math.ceil(len(ytr)/32)):
            ii=torch.tensor(sub.copy()).long();x=Xtr[ii];y=ytr[ii]
            r.capture(net,x,y);r.step(net,x,y,t);t+=1
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--methods',nargs='+',default=['none','full','deep_only']);args=p.parse_args()
    torch.set_num_threads(1)
    dest=Path('/mnt/data/local_learning_mechanism/layer_diagnostics.csv')
    for seed in args.seeds:
        for method in args.methods:
            ts=time.perf_counter();rows=go(seed,method)
            pd.DataFrame(rows).to_csv(dest,mode='a',index=False,header=not dest.exists())
            print('END',seed,method,'s',round(time.perf_counter()-ts,1),flush=True)
