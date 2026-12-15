"""Third study: explicitly relayed task delta, one local hop per mini-batch step.

No per-dataset sample-indexed cache: one FIFO message between each pair of layers,
and local activation contexts retained until the corresponding delayed delta returns.
Method delay_joint: current local alignment (own + adjacent) + delayed historical task
signal from output, propagated one layer/step using saved sample activations and
current adjacent weights. Output receives current task gradient.
Method delay_task: same, alignment disabled. Method delay_snapshot: like delay_joint
but uses historical adjacent weights captured during the old forward.

Compared to previous innovation_comp, NO Gram matrix inverse and no ID matching.
This is distributed delayed backpropagation, not implicit local-only credit assignment.
"""
import argparse, random, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def data(seed):
    d=load_digits()
    X=np.array(d.data,dtype=np.float32)
    y=np.array(d.target,dtype=np.int64)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
    sc=StandardScaler()
    return (torch.from_numpy(sc.fit_transform(X[tr]).astype(np.float32)),torch.tensor(y[tr]),
            torch.from_numpy(sc.transform(X[te]).astype(np.float32)),torch.tensor(y[te]))

class Branch:
    def __init__(self,sizes):
        self.W=[]; self.b=[]
        for di,do in zip(sizes[:-1],sizes[1:]):
            limit=(6/(di+do))**.5
            self.W.append((torch.rand(do,di)*2-1)*limit)
            self.b.append(torch.zeros(do))
    def forward(self,x):
        acts=[x]
        for j,(w,b) in enumerate(zip(self.W,self.b)):
            pre=acts[-1]@w.T+b
            acts.append(torch.tanh(pre) if j<len(self.W)-1 else pre)
        return acts

class Net:
    def __init__(self,d,depth,width=64,classes=10):
        self.a=Branch([d]+[width]*depth+[classes])
        self.b=Branch([d]+[width]*depth+[classes])
        self.depth=depth
    def fwd(self,x):
        return self.a.forward(x),self.b.forward(x)

@torch.no_grad()
def eval_net(net,X,y):
    a,b=net.fwd(X)
    ce=.5*(F.cross_entropy(a[-1],y)+F.cross_entropy(b[-1],y)).item()
    acc=.5*((a[-1].argmax(-1)==y).float().mean().item()+(b[-1].argmax(-1)==y).float().mean().item())
    vas=[.5*(a[i].var(0,unbiased=False).mean().item()+b[i].var(0,unbiased=False).mean().item()) for i in range(1,net.depth+1)]
    als=[.5*(a[i]-b[i]).square().mean().item() for i in range(1,net.depth+1)]
    return dict(acc=acc,loss=ce,var1=vas[0],var_mid=vas[(len(vas)-1)//2],var_last=vas[-1],align_first=als[0],align_last=als[-1],variances=vas)

def logit_delta(logits,y):
    p=F.softmax(logits,dim=1).clone()
    p[torch.arange(len(y)),y]-=1
    return .5*p

class DelayedRelay:
    """State: one hop per minibatch step; pending per-stage sample activation contexts.

    incoming[j] contains a message created at step t-1 by stage j+1; the packet
    indexes an old mini-batch s. Local context history[j][s] includes that batch's
    input and activation. Current input x_t is ONLY for its local alignment task.
    """
    def __init__(self,depth,snapshot=False):
        self.H=depth
        self.incoming=[None]*depth
        self.history=[{} for _ in range(depth)]
        self.snapshot=snapshot
        self.sent=0
        self.delivered=[0]*depth
        self.delay_sum=[0]*depth
        self.max_history=0

    @torch.no_grad()
    def step(self,net,x,y,t,lr,alpha=1.,clip=None):
        H=self.H; B=len(y)
        aa,bb=net.fwd(x)
        outA=logit_delta(aa[-1],y);outB=logit_delta(bb[-1],y)
        # Stash each stage's forward context for this minibatch, until its task
        # delta returns. This uses per-stage O((depth-stage)*batch*width) memory.
        for j in range(H):
            ctx=(aa[j].clone(),aa[j+1].clone(),bb[j].clone(),bb[j+1].clone())
            if self.snapshot:ctx+=(net.a.W[j+1].clone(),net.b.W[j+1].clone())
            self.history[j][t]=ctx
        self.max_history=max(self.max_history,sum(len(h) for h in self.history))
        # Construct per-sample current alignment contributions exactly as earlier study.
        ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
        ownB=[-q for q in ownA]
        gradW_A=[];gradb_A=[];gradW_B=[];gradb_B=[]
        outbox=[None]*H
        for j in range(H):
            # Local align: own L_j plus next local L_{j+1} (if non-output).
            dactA=ownA[j].clone();dactB=ownB[j].clone()
            if j<H-1:
                dactA+=(ownA[j+1]*(1-aa[j+2].square()))@net.a.W[j+1]
                dactB+=(ownB[j+1]*(1-bb[j+2].square()))@net.b.W[j+1]
            dlocA=dactA*(1-aa[j+1].square())
            dlocB=dactB*(1-bb[j+1].square())
            gwA=dlocA.T@aa[j]/B;gbA=dlocA.mean(0)
            gwB=dlocB.T@bb[j]/B;gbB=dlocB.mean(0)
            # Historical task gradient: use matching historical activations, not
            # today's activations, so no cross-sample gradient mixing.
            msg=self.incoming[j]
            if msg is not None:
                s,da_next,db_next=msg
                old_inA,old_hA,old_inB,old_hB,*Ws=self.history[j].pop(s)
                wnextA,w_nextB=(Ws[0],Ws[1]) if self.snapshot else (net.a.W[j+1],net.b.W[j+1])
                da=(da_next@wnextA)*(1-old_hA.square())
                db=(db_next@w_nextB)*(1-old_hB.square())
                oldB=len(old_hA)
                gwA+=da.T@old_inA/oldB;gbA+=da.mean(0)
                gwB+=db.T@old_inB/oldB;gbB+=db.mean(0)
                self.delivered[j]+=1;self.delay_sum[j]+=(t-s)
                if j>0:
                    outbox[j-1]=(s,da,db)
            gradW_A.append(gwA);gradb_A.append(gbA)
            gradW_B.append(gwB);gradb_B.append(gbB)
        gradW_A.append(outA.T@aa[H]/B);gradb_A.append(outA.mean(0))
        gradW_B.append(outB.T@bb[H]/B);gradb_B.append(outB.mean(0))
        # Apply all updates after message calculation, no intra-step version mixing.
        for br,gws,gbs in [(net.a,gradW_A,gradb_A),(net.b,gradW_B,gradb_B)]:
            for j in range(H+1):
                br.W[j]-=lr*gws[j];br.b[j]-=lr*gbs[j]
        # Current batch output task delta takes one hop on next minibatch step.
        outbox[H-1]=(t,outA,outB)
        self.incoming=outbox
        self.sent+=1
        return

@torch.no_grad()
def local_step(net,x,y,lr,alpha=1.,bp=None):
    aa,bb=net.fwd(x)
    B=len(y);H=net.depth
    outA=logit_delta(aa[-1],y);outB=logit_delta(bb[-1],y)
    ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
    ownB=[-q for q in ownA]
    dsA=[None]*(H+1);dsB=[None]*(H+1)
    dsA[H]=outA;dsB[H]=outB
    if bp is not None:
        for j in reversed(range(H)):
            dactA=dsA[j+1]@net.a.W[j+1]
            dactB=dsB[j+1]@net.b.W[j+1]
            if bp=='bp_joint':
                dactA+=ownA[j];dactB+=ownB[j]
            dsA[j]=dactA*(1-aa[j+1].square())
            dsB[j]=dactB*(1-bb[j+1].square())
    else:
        for j in range(H):
            dactA=ownA[j].clone();dactB=ownB[j].clone()
            if j==H-1:
                dactA+=outA@net.a.W[H]
                dactB+=outB@net.b.W[H]
            else:
                dactA+=(ownA[j+1]*(1-aa[j+2].square()))@net.a.W[j+1]
                dactB+=(ownB[j+1]*(1-bb[j+2].square()))@net.b.W[j+1]
            dsA[j]=dactA*(1-aa[j+1].square())
            dsB[j]=dactB*(1-bb[j+1].square())
    # IMPORTANT: For local, hidden gradients don't carry full downstream signal.
    for br,acts,ds in [(net.a,aa,dsA),(net.b,bb,dsB)]:
        for j in range(H+1):
            br.W[j]-=lr*(ds[j].T@acts[j]/B)
            br.b[j]-=lr*ds[j].mean(0)

@torch.no_grad()
def run(seed,depth,method,epochs=120,batch_size=32,lr=.05,alpha=1.,record_every=5):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    Xtr,ytr,Xte,yte=data(seed)
    n=len(Xtr);net=Net(Xtr.shape[1],depth)
    relay=DelayedRelay(depth,snapshot=(method=='delay_snapshot')) if method.startswith('delay') else None
    curves=[];tic=time.perf_counter();t=0
    for ep in range(epochs+1):
        if ep%record_every==0 or ep in (0,1,2,5,10,20,40,60,epochs):
            train=eval_net(net,Xtr,ytr);test=eval_net(net,Xte,yte)
            row=dict(seed=seed,depth=depth,method=method,epoch=ep,train_acc=train['acc'],test_acc=test['acc'],
                     train_loss=train['loss'],test_loss=test['loss'],var1=train['var1'],var_mid=train['var_mid'],
                     var_last=train['var_last'],align_first=train['align_first'],align_last=train['align_last'],seconds=time.perf_counter()-tic)
            row.update({f'var_{i+1}':v for i,v in enumerate(train['variances'])})
            curves.append(row)
        if ep==epochs:break
        inds=np.random.default_rng(seed*100000+ep).permutation(n)
        for idsnp in np.array_split(inds,int(np.ceil(n/batch_size))):
            ix=torch.as_tensor(idsnp,dtype=torch.long)
            if relay is not None:
                relay.step(net,Xtr[ix],ytr[ix],t,lr,alpha=(0 if method=='delay_task' else alpha))
            else:
                local_step(net,Xtr[ix],ytr[ix],lr,alpha=alpha,bp=method if method.startswith('bp') else None)
            t+=1
    stats=dict(sent=t,delivered=relay.delivered if relay else None,mean_delay=[a/b if b else None for a,b in zip(relay.delay_sum,relay.delivered)] if relay else None,
               max_contexts=relay.max_history if relay else None,
               pending_contexts=[len(h) for h in relay.history] if relay else None)
    return curves,stats

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=120)
    parser.add_argument('--depths',type=int,nargs='+',default=[3,5,7,9])
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    parser.add_argument('--methods',nargs='+',default=['bp_task','bp_joint','local','delay_task','delay_joint'])
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.05)
    parser.add_argument('--alpha',type=float,default=1.)
    parser.add_argument('--record-every',type=int,default=5)
    parser.add_argument('--outdir',default='/mnt/data/local_learning_experiment3')
    args=parser.parse_args()
    torch.set_num_threads(1)
    dest=Path(args.outdir);dest.mkdir(parents=True,exist_ok=True)
    (dest/'config.json').write_text(json.dumps(vars(args),indent=2,ensure_ascii=False))
    curves=[];final=[];stats_rows=[];start=time.time()
    for depth in args.depths:
        for seed in args.seeds:
            for method in args.methods:
                rr,stats=run(seed,depth,method,args.epochs,args.batch_size,args.lr,args.alpha,args.record_every)
                curves.extend(rr);final.append(rr[-1]);stats_rows.append(dict(seed=seed,depth=depth,method=method,**stats))
                last=rr[-1]
                print(f'H={depth} seed={seed} {method:14s} test={last["test_acc"]*100:6.2f}% loss={last["test_loss"]:.3f} var={last["var_last"]:.4f} sec={last["seconds"]:.1f} elapsed={time.time()-start:.1f}',flush=True)
                pd.DataFrame(curves).to_csv(dest/'curves.csv',index=False)
                pd.DataFrame(final).to_csv(dest/'final.csv',index=False)
                pd.DataFrame(stats_rows).to_json(dest/'relay_stats.json',orient='records',indent=2)
    (pd.DataFrame(final).groupby(['depth','method'],as_index=False).agg(test_acc=('test_acc','mean'),acc_sd=('test_acc','std'),test_loss=('test_loss','mean'),
      lastvar=('var_last','mean'),runtime=('seconds','mean'))).to_csv(dest/'summary.csv',index=False)

if __name__=='__main__':main()
