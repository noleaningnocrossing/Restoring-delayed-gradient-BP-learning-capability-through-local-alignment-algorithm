#!/usr/bin/env python3
"""Quantify one-step staleness vs historical-Jacobian-version error.

For a historical batch x_s, compare g_s=∇loss(θ_s;x_s) with:
  fresh: ∇loss(θ_{s+1};x_s) (accurate current gradient, same batch)
  reprop: original forward activations/output δ repropagated using current W.
No cross-sample mixing and no additional learning steps in probes.
"""
import argparse, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'reference4'))
from run import Net,Relay,data,baseline_step,output_delta, evaluate
from one_step_diagnostic import task_grads, apply

def reprop(net,acts,y):
 H=net.depth;out=[];B=len(y)
 for br,aa in zip([net.a,net.b],acts):
  ds=[None]*(H+1);ds[H]=output_delta(aa[-1],y)
  for j in range(H-1,-1,-1):
   ds[j]=(ds[j+1]@br.W[j+1])*(1-aa[j+1].square())
  out.append([(ds[j].T@aa[j]/B,ds[j].mean(0)) for j in range(H+1)])
 return out

def flat(grads,lo,hi):
 return torch.cat([q.flatten() for branch in grads for j in range(lo,hi) for q in branch[j]])

def similarity(a,b):
 na=torch.linalg.vector_norm(a).item(); nb=torch.linalg.vector_norm(b).item()
 if na<1e-18 or nb<1e-18:return float('nan'),float('nan'),na,nb
 return float(torch.dot(a,b)/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b))),float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)),na,nb

@torch.no_grad()
def diagnose(seed=11,lr=.05,method='event_current',depth=49,epochs=8,batch=32):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 Xtr,ytr,Xte,yte=data(seed);net=Net(Xtr.shape[1],depth)
 relay=Relay(depth,mode='current',hop=depth,lr=lr,alpha=0.) if method=='event_current' else None
 prev=None;prev_x=None;prev_y=None;prev_acts=None;prev_weights=None;tick=0
 rows=[];perf=[]
 regions=[('early',0,depth//4),('middle',depth//4,3*depth//4),('late',3*depth//4,depth),('all',0,depth)]
 for ep in range(epochs):
  perm=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
  for idx in np.array_split(perm,math.ceil(len(ytr)/batch)):
   x,y=Xtr[torch.from_numpy(idx.copy())],ytr[torch.from_numpy(idx.copy())]
   if prev is not None and tick%10==0 and (ep<5 or tick%40==0):
    new_acts=net.fwd(prev_x)
    fresh=task_grads(net,*new_acts,prev_y)
    v=reprop(net,prev_acts,prev_y)
    for name,l,r in regions:
     a=flat(prev,l,r)
     for k,other in [('staleness',fresh),('version',v)]:
      c,re,na,nb=similarity(a,flat(other,l,r))
      rows.append(dict(seed=seed,lr=lr,method=method,epoch=ep,tick=tick,region=name,kind=k,
                       cosine=c,relerr=re,orig_norm=na,new_norm=nb))
   aa,bb=net.fwd(x)
   grad=task_grads(net,aa,bb,y)
   # Original activations are kept ONLY for comparison, not optimization.
   acts=(aa,bb)
   if method=='bp_task':
    baseline_step(net,x,y,lr,0.,method)
   elif method=='hidden_delay':
    apply(net,grad,lr,[depth])
    if prev is not None:apply(net,prev,lr,range(depth))
   elif method=='full_delay':
    if prev is not None:apply(net,prev,lr,range(depth+1))
   elif method=='event_current':
    relay.step(net,x,y,tick)
   else:raise ValueError(method)
   prev,prev_x,prev_y,prev_acts=grad,x,y,acts
   tick+=1
  metric=evaluate(net,Xte,yte)
  perf.append(dict(seed=seed,lr=lr,method=method,epoch=ep+1,**metric))
 return rows,perf

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--lrs',type=float,nargs='+',default=[.02,.05])
 ap.add_argument('--methods',nargs='+',default=['bp_task','hidden_delay','event_current'])
 ap.add_argument('--seed',type=int,default=11)
 ap.add_argument('--epochs',type=int,default=8)
 args=ap.parse_args();torch.set_num_threads(1)
 out=Path('/mnt/data/local_learning_experiment5');rows=[];perf=[]
 for lr in args.lrs:
  for m in args.methods:
   t0=time.perf_counter()
   r,p=diagnose(args.seed,lr,m,epochs=args.epochs)
   rows.extend(r);perf.extend(p)
   pd.DataFrame(rows).to_csv(out/'gradient_probe.csv',index=False)
   pd.DataFrame(perf).to_csv(out/'gradient_probe_performance.csv',index=False)
   sub=pd.DataFrame(r);ss=sub[(sub.region=='all')]
   print('diagnose',lr,m,'acc=',p[-1]['acc'],'median rel',ss.groupby('kind').relerr.median().to_dict(),'secs=',time.perf_counter()-t0,flush=True)
