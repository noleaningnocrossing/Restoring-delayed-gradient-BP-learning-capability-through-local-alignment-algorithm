"""Diagnostics for instantaneous local-vs-task BP gradient directions.
Only used to evaluate a trained state, never used in the local optimizer.
"""
import sys, numpy as np, pandas as pd, torch
from pathlib import Path
sys.path.insert(0,'/mnt/data/local_learning_experiment')
from benchmark import load_dataset, TwoBranchNet, compute_losses, train_step

def flatten(gs):return torch.cat([g.detach().reshape(-1) for g in gs])

def probe(net,X,y,alpha):
    out=net(X)
    task, align=compute_losses(out,y,alpha)
    rows=[]
    for i in range(net.depth):
        params=tuple(net.a[i].parameters())+tuple(net.b[i].parameters())
        if i==net.depth-1: local=task
        elif i==net.depth-2: local=alpha*align[i]+task
        else: local=alpha*(align[i]+align[i+1])
        lo=flatten(torch.autograd.grad(local,params,retain_graph=True))
        bp=flatten(torch.autograd.grad(task,params,retain_graph=True))
        bpjoint=flatten(torch.autograd.grad(task+alpha*sum(align),params,retain_graph=True))
        rows.append(dict(layer=i+1,cos_local_task=float(torch.dot(lo,bp)/(lo.norm()*bp.norm()+1e-12)),
                         cos_local_joint=float(torch.dot(lo,bpjoint)/(lo.norm()*bpjoint.norm()+1e-12)),
                         grad_local_norm=float(lo.norm()),grad_bp_task_norm=float(bp.norm()),
                         grad_bp_joint_norm=float(bpjoint.norm())))
    return rows

def main():
 torch.set_num_threads(1)
 allrows=[]
 for seed in [11,22,33]:
  torch.manual_seed(seed)
  Xtr,ytr,Xte,yte,nc=load_dataset('digits',seed)
  net=TwoBranchNet(Xtr.shape[1],nc,(64,64,64))
  opt=torch.optim.Adam(net.parameters(),lr=.001)
  Xp,yp=Xtr[:256],ytr[:256]
  for ep in range(121):
   if ep in [0,1,2,5,10,20,40,80,120]:
    stats=probe(net,Xp,yp,alpha=1)
    for v in stats: allrows.append({'seed':seed,'epoch':ep,**v})
   if ep==120: break
   order=np.random.default_rng(seed*100000+ep).permutation(len(Xtr))
   for ids in np.array_split(order,int(np.ceil(len(order)/128))):
    train_step(net,Xtr[ids],ytr[ids],opt,'local',1)
 df=pd.DataFrame(allrows)
 out=Path('/mnt/data/local_learning_experiment')
 df.to_csv(out/'gradient_probe.csv',index=False)
 print(df.groupby(['epoch','layer'])[['cos_local_task','cos_local_joint','grad_local_norm','grad_bp_task_norm']].mean().round(4).to_string())

if __name__=='__main__':main()
