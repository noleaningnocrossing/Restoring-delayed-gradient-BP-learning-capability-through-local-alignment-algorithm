#!/usr/bin/env python3
"""Round 5: fair one-mini-batch delay / learning-rate sensitivity.

Requires fourth-round run.py and one_step_diagnostic.py (provided in package).
All gradients correspond to α=0, same minibatches and seed. Hidden delay
and full delay precompute exact BP gradients with the original forward weights;
event-current recalculates historical hidden deltas with current weights;
event-snapshot instead uses historical weight snapshots (exact-Jacobian control).

Important timing: at tick t the full-delay implementation computes the
current gradient *before* applying the previous gradient. Both delayed
variants drop the final pending gradient to match the prior diagnostic; the
same training budget is used, but delay schedules have one fewer applied
batch per affected layer. Results disclose this boundary difference.
"""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent / 'reference4'))
import run as fourth
import one_step_diagnostic as old

METHODS=['bp_task','hidden_delay','full_delay','event_current','event_snapshot']

@torch.no_grad()
def task_grads(net, acts_a, acts_b, y):
    return old.task_grads(net, acts_a, acts_b, y)

@torch.no_grad()
def train(seed, lr, method, depth=49, epochs=25, batch_size=32, records=(0,1,2,5,10,15,20,25,40,60)):
    assert method in METHODS
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=fourth.data(seed);net=fourth.Net(Xtr.shape[1],depth)
    relay=None
    if method.startswith('event_'):
        relay=fourth.Relay(depth,mode='snapshot' if method=='event_snapshot' else 'current',hop=depth,lr=lr,alpha=0.)
    prev_grads=None
    curves=[]; step=0; tic=time.perf_counter(); failed=False
    for ep in range(epochs+1):
        if ep in records or ep==epochs:
            train_m=fourth.evaluate(net,Xtr,ytr)
            test_m=fourth.evaluate(net,Xte,yte)
            finite=all(torch.isfinite(w).all().item() and torch.isfinite(b).all().item() for br in (net.a,net.b) for w,b in zip(br.W,br.b))
            curves.append(dict(seed=seed,lr=lr,method=method,depth=depth,epoch=ep,
                train_acc=train_m['acc'] if finite else np.nan,test_acc=test_m['acc'] if finite else np.nan,
                train_loss=train_m['loss'],test_loss=test_m['loss'],var_last=test_m['var_last'],
                finite=finite,elapsed_sec=time.perf_counter()-tic))
        if ep==epochs or failed:break
        inds=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for idsnp in np.array_split(inds, math.ceil(len(ytr)/batch_size)):
            ids=torch.from_numpy(idsnp.copy()).long();x=Xtr[ids];y=ytr[ids]
            if method=='bp_task':
                fourth.baseline_step(net,x,y,lr,0.,'bp_task')
            elif method.startswith('event_'):
                relay.step(net,x,y,step)
            else:
                aa,bb=net.fwd(x)
                cur=task_grads(net,aa,bb,y)
                if method=='hidden_delay':
                    old.apply(net,cur,lr,[depth])
                    if prev_grads is not None:old.apply(net,prev_grads,lr,range(depth))
                elif method=='full_delay':
                    if prev_grads is not None:old.apply(net,prev_grads,lr,range(depth+1))
                prev_grads=cur
            step+=1
            if step%15==0:
                if any(not torch.isfinite(w).all().item() for br in (net.a,net.b) for w in br.W):
                    failed=True;break
        if failed:
            curves.append(dict(seed=seed,lr=lr,method=method,depth=depth,epoch=ep+1,
                train_acc=np.nan,test_acc=np.nan,train_loss=np.nan,test_loss=np.nan,var_last=np.nan,
                finite=False,elapsed_sec=time.perf_counter()-tic))
            break
    if not curves:raise RuntimeError('empty record')
    last=curves[-1]
    final=dict(seed=seed,lr=lr,method=method,depth=depth,epochs_requested=epochs,
        epochs_completed=last['epoch'],test_acc=last['test_acc'],train_acc=last['train_acc'],
        test_loss=last['test_loss'],train_loss=last['train_loss'],var_last=last['var_last'],
        finite=last['finite'],seconds=last['elapsed_sec'],steps=step)
    return curves,final,net

@torch.no_grad()
def reprop_current_jacobian(net,old_acts,y):
    """Recompute an old batch's hidden grads using old activations, current W."""
    out=[];H=net.depth;B=len(y)
    for br,acts in zip((net.a,net.b),old_acts):
        ds=[None]*(H+1);ds[H]=fourth.output_delta(acts[-1],y)
        for j in range(H-1,-1,-1):
            ds[j]=(ds[j+1]@br.W[j+1])*(1-acts[j+1].square())
        out.append([(ds[j].T@acts[j]/B,ds[j].mean(0)) for j in range(H+1)])
    return out

@torch.no_grad()
def audit(seed=11,lr=.05,depth=8,ticks=12):
    """Confirm exact-δ event-snapshot and explicit hidden-delay agree."""
    torch.manual_seed(seed);np.random.seed(seed)
    Xtr,ytr,_,_=fourth.data(seed)
    n1=fourth.Net(Xtr.shape[1],depth)
    torch.manual_seed(seed);n2=fourth.Net(Xtr.shape[1],depth)
    relay=fourth.Relay(depth,mode='snapshot',hop=depth,lr=lr,alpha=0)
    prev=None;inds=np.random.default_rng(123).permutation(len(ytr))
    errors=[]
    for t,ids in enumerate(np.array_split(inds[:ticks*32],ticks)):
        x,y=Xtr[torch.tensor(ids.copy())],ytr[torch.tensor(ids.copy())]
        relay.step(n1,x,y,t)
        aa,bb=n2.fwd(x);g=task_grads(n2,aa,bb,y)
        old.apply(n2,g,lr,[depth])
        if prev is not None:old.apply(n2,prev,lr,range(depth))
        prev=g
        errors.append(max((w1-w2).abs().max().item() for br1,br2 in ((n1.a,n2.a),(n1.b,n2.b)) for w1,w2 in zip(br1.W,br2.W)))
    return max(errors)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    ap.add_argument('--lrs',type=float,nargs='+',default=[.01,.02,.035,.05,.075])
    ap.add_argument('--methods',nargs='+',default=METHODS)
    ap.add_argument('--epochs',type=int,default=25)
    ap.add_argument('--outdir',default='/mnt/data/local_learning_experiment5')
    args=ap.parse_args();torch.set_num_threads(1)
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    allcurves=[];allfinal=[]; t0=time.perf_counter()
    for seed in args.seeds:
        for lr in args.lrs:
            for method in args.methods:
                c,f,n=train(seed,lr,method,epochs=args.epochs)
                allcurves.extend(c);allfinal.append(f)
                pd.DataFrame(allcurves).to_csv(out/'curves.csv',index=False)
                pd.DataFrame(allfinal).to_csv(out/'results.csv',index=False)
                print(f'seed={seed} lr={lr:.4f} {method:17s} acc={f["test_acc"]*100 if f["finite"] else float("nan"):6.2f}% '
                      f'loss={f["test_loss"]:.3f} sec={f["seconds"]:5.1f} elapsed={time.perf_counter()-t0:.1f}s',flush=True)
    print('audit=',audit())
if __name__=='__main__':main()
