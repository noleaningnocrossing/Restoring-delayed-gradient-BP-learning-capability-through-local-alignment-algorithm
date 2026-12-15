#!/usr/bin/env python3
"""Round 6: Does current local alignment stabilize low-LR event-driven delayed task gradients?

Faithfully reuses round 4's original Relay and baseline_step. No global task gradient in
Event, and no historical snapshot unless explicitly selected. Alpha=0 matches Round 5.
Dataset: sklearn Digits; two independent branches; depth 49, Tanh width 64,
batch 32, SGD lr=0.02, 60 epochs, same shuffle/initialization per seed.
"""
from __future__ import annotations
import argparse, csv, gc, json, math, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'reference4'))
import run as fourth

RECORDS={0,1,2,3,4,5,7,10,15,20,25,30,40,50,60}

@torch.no_grad()
def calculate_probe(net, X, y, alpha=1.):
    """Compare current-batch adjacent alignment gradient with full current BP task gradient.
    Offline probe, never applied to model. Measurement is gradient cosine over trainable
    hidden weights and biases, and does not include historical delayed task packet.
    """
    aa,bb=net.fwd(X); H=net.depth; B=len(y)
    da=fourth.output_delta(aa[-1],y); db=fourth.output_delta(bb[-1],y)
    ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
    ownB=[-v for v in ownA]
    values=[]
    for br,act,own,out in [(net.a,aa,ownA,da),(net.b,bb,ownB,db)]:
        dst=[None]*(H+1);dst[H]=out
        for j in reversed(range(H)):
            dst[j]=(dst[j+1]@br.W[j+1])*(1-act[j+1].square())
        for j in range(H):
            p=own[j].clone()
            if j<H-1:p+=(own[j+1]*(1-act[j+2].square()))@br.W[j+1]
            dloc=p*(1-act[j+1].square())
            gtask=(dst[j].T@act[j]/B).flatten()
            gloc=(dloc.T@act[j]/B).flatten()
            values.append((gtask,gloc,j))
    # Aggregate by layers (both branches) avoiding cancellation from net parameter names.
    depth_bins=[list(range(0,5)),list(range(5,20)),list(range(20,35)),list(range(35,H))]
    metrics={}
    for label,inds in zip(['shallow5','near_shallow','near_deep','deep14'],depth_bins):
        ts=torch.cat([t for t,l,j in values if j in inds])
        ls=torch.cat([l for t,l,j in values if j in inds])
        denom=ts.norm()*ls.norm()
        metrics['cos_'+label]=(torch.dot(ts,ls)/denom).item() if denom>1e-18 else float('nan')
        metrics['ratio_'+label]=(ls.norm()/(ts.norm()+1e-20)).item()
    return metrics

@torch.no_grad()
def train(seed,alpha,method='event_current',depth=49,lr=.02,epochs=60,batch_size=32,probe=False):
    assert method in ('event_current','event_snapshot','bp_task','bp_joint')
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=fourth.data(seed)
    net=fourth.Net(Xtr.shape[1],depth)
    relay=None
    if method.startswith('event'):
        relay=fourth.Relay(depth,'snapshot' if method=='event_snapshot' else 'current',hop=depth,lr=lr,alpha=alpha)
    curves=[]; probes=[];t0=time.perf_counter();step=0
    for ep in range(epochs+1):
        if ep in RECORDS or ep==epochs:
            tr=fourth.evaluate(net,Xtr,ytr);te=fourth.evaluate(net,Xte,yte)
            finite=math.isfinite(te['loss'])
            curves.append(dict(seed=seed,alpha=alpha,method=method,depth=depth,lr=lr,
                               epoch=ep,steps=step,train_acc=tr['acc'],test_acc=te['acc'],
                               train_ce=tr['loss'],test_ce=te['loss'],train_last_var=tr['var_last'],
                               test_last_var=te['var_last'],train_last_align=tr['align_last'],
                               test_last_align=te['align_last'],elapsed_sec=time.perf_counter()-t0,finite=finite))
            if probe and ep in (0,5,20,60):
                pr=calculate_probe(net,Xtr[:64],ytr[:64],max(0.000001,alpha))
                probes.append(dict(seed=seed,alpha=alpha,method=method,epoch=ep,**pr))
        if ep==epochs:break
        inds=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for idsnp in np.array_split(inds,math.ceil(len(ytr)/batch_size)):
            ids=torch.from_numpy(idsnp.copy()).long(); x=Xtr[ids];y=ytr[ids]
            if relay is not None:relay.step(net,x,y,step)
            else:fourth.baseline_step(net,x,y,lr,alpha,'bp_joint' if method=='bp_joint' else 'bp_task')
            step+=1
        if any(not torch.isfinite(br.W[-1]).all() for br in (net.a,net.b)):
            print('NONFINITE seed=',seed,'alpha=',alpha,'method=',method,'epoch=',ep+1,flush=True)
            break
    f=curves[-1].copy();f.update(dict(epochs_requested=epochs,pending=(relay.stats()['pending_contexts'] if relay else 0)))
    return curves,f,probes

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    p.add_argument('--alphas',type=float,nargs='+',default=[0,.01,.03,.1,.3,1,3])
    p.add_argument('--methods',nargs='+',default=['event_current'])
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--lr',type=float,default=.02)
    p.add_argument('--depth',type=int,default=49)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--outdir',default='/mnt/data/local_learning_experiment6')
    args=p.parse_args();torch.set_num_threads(1)
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2))
    t0=time.perf_counter()
    for seed in args.seeds:
        for method in args.methods:
            for alpha in args.alphas:
                path=out/'results.csv'
                if path.exists():
                    df=pd.read_csv(path)
                    if len(df[(df.seed==seed)&(df.method==method)&(abs(df.alpha-alpha)<1e-10)&(df.epochs_requested==args.epochs)]):
                        print(f'SKIP {seed} {method} {alpha}',flush=True);continue
                curve,f,probe=train(seed,alpha,method,args.depth,args.lr,args.epochs,probe=args.probe)
                for fn,rows in [('curves.csv',curve),('results.csv',[f]),('probes.csv',probe)]:
                    if not rows:continue
                    pp=out/fn
                    pd.DataFrame(rows).to_csv(pp,mode='a',index=False,header=not pp.exists())
                print(f'SEED={seed} method={method} alpha={alpha:g} ep={f["epoch"]} test={f["test_acc"]*100:.3f}% train={f["train_acc"]*100:.3f}% ce={f["test_ce"]:.3f} var={f["train_last_var"]:.4f} align={f["train_last_align"]:.5f} runtime={f["elapsed_sec"]:.1f}s total={time.perf_counter()-t0:.1f}s',flush=True)
                gc.collect()
if __name__=='__main__': main()
