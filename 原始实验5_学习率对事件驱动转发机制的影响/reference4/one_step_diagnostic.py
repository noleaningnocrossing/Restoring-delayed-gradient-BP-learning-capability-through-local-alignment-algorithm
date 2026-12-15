"""Independent control: exact historical Jacobian, no historical full-W snapshots.
Precompute each batch's exact BP gradients at its own forward time, queue hidden
(or all) layer gradients for one tick, then apply after one tick.
"""
import sys,time, math, random, csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as r
import torch, numpy as np, pandas as pd

torch.set_num_threads(1)

def task_grads(net,aa,bb,y):
 H=net.depth;B=len(y)
 grads=[]
 for br,acts in [(net.a,aa),(net.b,bb)]:
  ds=[None]*(H+1)
  ds[H]=r.output_delta(acts[-1],y)
  for j in range(H-1,-1,-1):
   ds[j]=(ds[j+1]@br.W[j+1])*(1-acts[j+1].square())
  grads.append([(ds[j].T@acts[j]/B,ds[j].mean(0)) for j in range(H+1)])
 return grads

def align_grads(net,aa,bb,alpha):
 H=net.depth; B=aa[0].shape[0]
 ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
 ownB=[-z for z in ownA]
 grads=[]
 for br,acts,own in [(net.a,aa,ownA),(net.b,bb,ownB)]:
  ds=[]
  for j in range(H):
   tmp=own[j].clone()
   if j<H-1:tmp+=(own[j+1]*(1-acts[j+2].square()))@br.W[j+1]
   d=tmp*(1-acts[j+1].square())
   ds.append((d.T@acts[j]/B,d.mean(0)))
  grads.append(ds)
 return grads

def apply(net, gradset, lr, layers):
 for branch,grads in zip([net.a,net.b],gradset):
  for j in layers:
   branch.W[j]-=lr*grads[j][0];branch.b[j]-=lr*grads[j][1]

@torch.no_grad()
def test(seed=11,depth=49,alpha=0,lr=.05,epochs=25,kind='hidden-delay'):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 Xtr,ytr,Xte,yte=r.data(seed); net=r.Net(Xtr.shape[1],depth)
 prev=None;curves=[];tick=0;H=depth
 for ep in range(epochs+1):
  if ep in [0,1,2,5,10,15,20,25]:
   row={'epoch':ep,**r.evaluate(net,Xte,yte)};curves.append(row)
  if ep==epochs:break
  inds=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
  for idsnp in np.array_split(inds,math.ceil(len(ytr)/32)):
   ix=torch.from_numpy(idsnp.copy()).long();aa,bb=net.fwd(Xtr[ix]);cur=task_grads(net,aa,bb,ytr[ix])
   if alpha:
    ag=align_grads(net,aa,bb,alpha)
    for br,gs in zip([net.a,net.b],ag):
     for j in range(H):
      br.W[j]-=lr*gs[j][0]; br.b[j]-=lr*gs[j][1]
   if kind=='hidden-delay':
    apply(net,cur,lr,[H]);
    if prev is not None:apply(net,prev,lr,range(H))
   elif kind=='full-delay':
    if prev is not None:apply(net,prev,lr,range(H+1))
   elif kind=='bp':apply(net,cur,lr,range(H+1))
   prev=cur;tick+=1
 print('result',dict(seed=seed,depth=depth,alpha=alpha,lr=lr,kind=kind,final=curves[-1]),flush=True)
 return curves

if __name__=='__main__':
 res=[]
 for lr in [.05,.02]:
  for kind in ['bp','hidden-delay','full-delay']:
   curves=test(lr=lr,kind=kind)
   res.extend([dict(lr=lr,kind=kind,**row) for row in curves])
   pd.DataFrame(res).to_csv('/mnt/data/local_learning_experiment4/one_step_diagnostic.csv',index=False)
