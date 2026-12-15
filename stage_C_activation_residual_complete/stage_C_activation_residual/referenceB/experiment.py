#!/usr/bin/env python3
"""Stage B: depth(13,25) × nearly-uniform layer lag(1,2,4) paired BP/Event.
One tick = one mini-batch; output layer updated synchronously, historical hidden
supervision reaches deepest hidden at lag 1, then extra waits are placed at
D-1 nearly uniformly sized groups of hidden layers to reach lag D at input.
"""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import sys, math, time, json, argparse, random, csv, traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str((ROOT/'reference4') if (ROOT/'reference4'/'run.py').exists() else (ROOT.parent/'local_learning_experiment4')))
import importlib.util
import run as base
_round7_src=(ROOT/'reference7'/'experiment.py') if (ROOT/'reference7'/'experiment.py').exists() else (ROOT.parent/'local_learning_experiment7'/'experiment.py')
_spec=importlib.util.spec_from_file_location('round7_experiment',_round7_src)
_round7=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_round7)
MixedRelay=_round7.MixedRelay

DATA_SEED=20261201
EPOCH_CHECKS={0,1,2,5,10,15,20,25,35,40,50,60}

class UniformRelay(MixedRelay):
    def __init__(self,H,lr,alpha,delay,mode='current'):
        assert 1<=delay<=H
        super().__init__(H,lr=lr,alpha=alpha,mode=mode,schedule='event')
        groups=np.array_split(np.arange(H-1,-1,-1), delay)
        self.boundaries=frozenset(int(g[-1]) for g in groups[:-1])
        self.groups=[[int(i) for i in group] for group in groups]
        self.delay=int(delay)
    def defers(self,j):return j in self.boundaries
    def schedule_map(self):
        lags={};lag=1
        for j in range(self.H-1,-1,-1):
            lags[j]=lag
            if j in self.boundaries:lag+=1
        return lags

def audit():
    torch.set_num_threads(1)
    for H in (13,25):
      for delay in (1,2,4):
        r=UniformRelay(H,.03,.3,delay)
        assert max(r.schedule_map().values())==delay
        group_sizes=list(map(len,r.groups))
        assert max(group_sizes)-min(group_sizes)<=1
        assert len(r.boundaries)==delay-1
        torch.manual_seed(102);nn=base.Net(64,H)
        rng=np.random.default_rng(37)
        for t in range(16):
          x=torch.tensor(rng.normal(size=(12,64)).astype(np.float32));y=torch.tensor(rng.integers(0,10,size=12)).long()
          r.step(nn,x,y,t)
        assert r.stats()['shallow_last_delay']==delay,(delay,r.stats())
        print('AUDIT schedule',H,delay,'groups',group_sizes,'boundaries',sorted(r.boundaries,reverse=True),'lag per layer (input->output)',[r.schedule_map()[j] for j in range(H)],flush=True)
    for alpha in (0,.3,1.):
      torch.manual_seed(101);old=base.Net(64,13)
      torch.manual_seed(101);new=base.Net(64,13)
      ro=base.Relay(13,mode='current',hop=13,lr=.031,alpha=alpha)
      rn=UniformRelay(13,.031,alpha,1)
      rng=np.random.default_rng(29)
      for t in range(14):
        x=torch.tensor(rng.normal(size=(16,64)).astype(np.float32));y=torch.tensor(rng.integers(0,10,size=16)).long()
        ro.step(old,x,y,t);rn.step(new,x,y,t)
      err=max((p-q).abs().max().item() for a,b in ((old.a,new.a),(old.b,new.b)) for p,q in zip(a.W+a.b,b.W+b.b))
      assert err==0,err
      print('AUDIT Event exact equivalence',alpha,err,flush=True)


def train(job):
    H,lr,seed,delay,alpha,epochs=job
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=base.data(DATA_SEED)
    net=base.Net(Xtr.shape[1],H)
    relay=None if delay==0 else UniformRelay(H,lr,alpha,delay)
    start=time.perf_counter();steps=0;curves=[];reason='complete'
    for ep in range(epochs+1):
        if ep in EPOCH_CHECKS or ep==epochs:
            tr=base.evaluate(net,Xtr,ytr);te=base.evaluate(net,Xte,yte)
            curves.append(dict(depth=H,lr=lr,seed=seed,max_delay=delay,alpha=alpha,epoch=ep,steps=steps,
               train_acc=tr['acc'],test_acc=te['acc'],train_ce=tr['loss'],test_ce=te['loss'],
               var_last=tr['var_last'],align_last=tr['align_last']))
            if not (math.isfinite(tr['loss']) and math.isfinite(te['loss'])):
                reason='nonfinite';break
        if ep==epochs:break
        indices=np.random.default_rng((seed+54321)*100000+ep).permutation(len(ytr))
        for indexset in np.array_split(indices,math.ceil(len(ytr)/32)):
            ix=torch.from_numpy(indexset.copy()).long()
            if relay is None:base.baseline_step(net,Xtr[ix],ytr[ix],lr,0.,'bp_task')
            else:relay.step(net,Xtr[ix],ytr[ix],steps)
            steps+=1
            if any(not torch.isfinite(b.W[-1]).all() for b in (net.a,net.b)):
                reason='nonfinite';break
        if reason!='complete':break
    stats=relay.stats() if relay else {}
    last=curves[-1]
    result=dict(**last,epochs_requested=epochs,reason=reason,runtime_sec=time.perf_counter()-start,
        avg_hidden_delay=stats.get('avg_stage_delay',0.),shallow_delay=stats.get('shallow_last_delay',0.),
        peak_packet_count=stats.get('peak_packets',0),peak_context_count=stats.get('peak_contexts',0))
    return result,curves


def safe_json(obj):
    if isinstance(obj,dict):return {k:safe_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [safe_json(v) for v in obj]
    if isinstance(obj,(float,np.floating)) and not math.isfinite(float(obj)):return None
    if isinstance(obj,np.integer):return int(obj)
    return obj

def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true')
    p.add_argument('--depths',nargs='+',type=int,default=[13,25])
    p.add_argument('--lrs',nargs='+',type=float,default=[.02,.05,.075])
    p.add_argument('--seeds',nargs='+',type=int,default=[11,22,33,101,102])
    p.add_argument('--delays',nargs='+',type=int,default=[1,2,4])
    p.add_argument('--alphas',nargs='+',type=float,default=[0.,1.])
    p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',default=str(ROOT))
    args=p.parse_args()
    if args.audit:audit();return
    out=Path(args.out);(out/'runs').mkdir(parents=True,exist_ok=True)
    jobs=[(H,lr,s,0,0.,args.epochs) for H in args.depths for lr in args.lrs for s in args.seeds]
    jobs += [(H,lr,s,d,a,args.epochs) for H in args.depths for lr in args.lrs for s in args.seeds for d in args.delays for a in args.alphas]
    # Resume: JSON checkpoints written atomically per completed configuration.
    todo=[]
    for H,lr,s,d,a,epochs in jobs:
      fn=out/'runs'/f'h{H}_lr{lr:.4f}_seed{s}_delay{d}_alpha{a:.2f}_ep{epochs}.json'
      if not fn.exists():todo.append(((H,lr,s,d,a,epochs),fn))
    print('TODO',len(todo),'of',len(jobs),'workers',args.workers,'epochs',args.epochs,flush=True)
    t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
      futures={pool.submit(train,job):(job,path) for job,path in todo}
      for i,f in enumerate(as_completed(futures),1):
        job,path=futures[f]
        try:
          result,curves=f.result()
          temp=path.with_suffix('.tmp')
          temp.write_text(json.dumps(safe_json(dict(config=dict(zip(['depth','lr','seed','max_delay','alpha','epochs'],job)),final=result,curves=curves)),allow_nan=False),encoding='utf8')
          temp.replace(path)
          print(f'{i}/{len(todo)} H={result["depth"]} lr={result["lr"]} s={result["seed"]} d={result["max_delay"]} a={result["alpha"]} acc={result["test_acc"]:.3f} reason={result["reason"]} total_sec={time.perf_counter()-t:.0f}',flush=True)
        except Exception as e:
          print('ERROR',job,repr(e),flush=True)
          raise
    print('DONE total secs',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
