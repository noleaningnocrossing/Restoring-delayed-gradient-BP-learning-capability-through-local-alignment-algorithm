#!/usr/bin/env python3
"""Historical weight snapshot controls for the uniformly staggered delays."""
import sys,json,math,time,random,os,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import experiment as b
import numpy as np,torch

class SnapshotRelay(b.UniformRelay):
    def __init__(self,H,lr,alpha,delay):super().__init__(H,lr,alpha,delay,mode='snapshot')

def run(job):
    old=b.UniformRelay;b.UniformRelay=SnapshotRelay
    try:return b.train(job)
    finally:b.UniformRelay=old

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--depths',nargs='+',type=int,default=[25]);ap.add_argument('--lrs',nargs='+',type=float,default=[.05,.1]);ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,101,102]);ap.add_argument('--delays',nargs='+',type=int,default=[4]);ap.add_argument('--alphas',nargs='+',type=float,default=[0,1]);ap.add_argument('--workers',type=int,default=4);ap.add_argument('--epochs',type=int,default=25)
    args=ap.parse_args();out=ROOT/'snapshot_runs';out.mkdir(exist_ok=True)
    jobs=[(h,lr,s,d,a,args.epochs) for h in args.depths for lr in args.lrs for s in args.seeds for d in args.delays for a in args.alphas]
    todo=[]
    for job in jobs:
        h,lr,s,d,a,e=job
        path=out/f'snapshot_h{h}_lr{lr:.4f}_s{s}_d{d}_a{a:.2f}_ep{e}.json'
        if not path.exists():todo.append((job,path))
    print('SNAPSHOT jobs',len(todo),flush=True);start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs={pool.submit(run,job):(job,path) for job,path in todo}
        for i,f in enumerate(as_completed(fs),1):
            job,path=fs[f];final,curve=f.result();tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(b.safe_json({'config':job,'final':final,'curves':curve}),allow_nan=False));tmp.replace(path)
            print(i,'/',len(todo),'h',final['depth'],'lr',final['lr'],'s',final['seed'],'d',final['max_delay'],'a',final['alpha'],'acc',round(final['test_acc']*100,2),'reason',final['reason'],'sec',round(time.perf_counter()-start),flush=True)
    print('SNAPSHOT DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
