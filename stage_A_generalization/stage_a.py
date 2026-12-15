#!/usr/bin/env python3
"""Stage A: fixed data split, independent init/order seeds, paired comparison.
Original 49-layer Relay from experiment4; no changes to update.
Running this script produces partial CSV after each completed run; exact run grid
chosen by CLI. Seeds represent paired (init,order) settings, data split fixed.
"""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import sys,random,time,math,argparse,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'reference4'))
import run as base
DATA_SEED=20261201
RECORD=(0,5,10,15,20,25,40,60)

def one(job):
    seed,lr,method,alpha,epochs=job
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=base.data(DATA_SEED)
    net=base.Net(Xtr.shape[1],49)
    relay=base.Relay(49,'current',hop=49,lr=lr,alpha=alpha) if method=='event' else None
    trace=[];step=0;started=time.perf_counter();reason='complete'
    for ep in range(epochs+1):
        if ep in RECORD or ep==epochs:
            tr=base.evaluate(net,Xtr,ytr);te=base.evaluate(net,Xte,yte)
            trace.append(dict(seed=seed,data_seed=DATA_SEED,order_seed=seed+54321,lr=lr,method=method,alpha=alpha,
                              epoch=ep,train_acc=tr['acc'],test_acc=te['acc'],train_ce=tr['loss'],test_ce=te['loss'],
                              var_last=tr['var_last'],align_last=tr['align_last'],steps=step))
            if not (math.isfinite(te['loss']) and math.isfinite(tr['loss'])):
                reason='nonfinite';break
        if ep==epochs:break
        ids=np.random.default_rng((seed+54321)*100000+ep).permutation(len(ytr))
        for ixnp in np.array_split(ids,math.ceil(len(ytr)/32)):
            ix=torch.from_numpy(ixnp.copy()).long()
            if relay is None:
                base.baseline_step(net,Xtr[ix],ytr[ix],lr,0.,'bp_task')
            else:
                relay.step(net,Xtr[ix],ytr[ix],step)
            step+=1
        if any(not torch.isfinite(b.W[-1]).all() for b in (net.a,net.b)):
            reason='nonfinite';break
    final=trace[-1].copy();final.update(epochs_requested=epochs,reason=reason,runtime_sec=time.perf_counter()-started)
    return final,trace

def append(out,file,rows):
    if not rows:return
    p=out/file;exists=p.exists()
    with p.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));
        if not exists:w.writeheader()
        w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--lrs',nargs='+',type=float,required=True)
    p.add_argument('--alphas',nargs='+',type=float,default=[0,.3,1])
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--outdir',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    out=args.outdir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    import pandas as pd
    existing=set()
    if (out/'results.csv').exists():
        for row in pd.read_csv(out/'results.csv').itertuples():
            existing.add((int(row.seed),float(row.lr),str(row.method),float(row.alpha),int(row.epochs_requested)))
    jobs=[]
    for lr in args.lrs:
        for s in args.seeds:
            for method,alpha in [('bp',0.)]+[('event',a) for a in args.alphas]:
                k=(s,lr,method,alpha,args.epochs)
                if k not in existing:jobs.append(k)
    print(f'START {len(jobs)} jobs, workers {args.workers}',flush=True)
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(one,j) for j in jobs]
        for idx,f in enumerate(as_completed(fs),1):
            final,trace=f.result()
            append(out,'results.csv',[final]);append(out,'curves.csv',trace)
            print(f'{idx}/{len(jobs)} seed={final["seed"]} lr={final["lr"]} {final["method"]} a={final["alpha"]} acc={final["test_acc"]:.3f} ep={final["epoch"]} reason={final["reason"]} seconds={time.perf_counter()-t:.0f}',flush=True)
if __name__=='__main__':main()
