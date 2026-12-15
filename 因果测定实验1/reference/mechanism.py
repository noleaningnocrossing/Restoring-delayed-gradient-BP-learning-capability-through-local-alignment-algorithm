#!/usr/bin/env python3
"""Round 8: Mechanism probes and controlled gradient-component interventions.

Reuses the exact two-branch Digits task and reference4 Relay geometry.
Ablation decomposition is performed separately for each branch/layer on the
stale (arriving) supervision weight+bias gradient. All computations are local
and before the parameter update. Offline oracle is NEVER used in training.
"""
import os, sys, math, time, random, argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
OUT=Path('/mnt/data/local_learning_mechanism')
REF=Path(__file__).resolve().parent.parent/'reference4'
sys.path.insert(0,str(REF if (REF/'run.py').exists() else Path('/mnt/data/local_learning_experiment4')))
import run as ref

@torch.no_grad()
def full_task_grads(net,x,y):
    aa,bb=net.fwd(x);H=net.depth;B=len(y)
    out=[]
    for br,acts in ((net.a,aa),(net.b,bb)):
        ds=ref.output_delta(acts[-1],y)
        grads=[None]*H
        for j in range(H-1,-1,-1):
            ds=(ds@br.W[j+1])*(1-acts[j+1].square())
            grads[j]=(ds.T@acts[j]/B,ds.mean(0))
        out.append(grads)
    return out

def dot_pair(a,b):
    return sum(torch.sum(x*y) for x,y in zip(a,b)).item()
def sq_pair(a):return dot_pair(a,a)
def combine(a,b,c=1.):return tuple(x+c*y for x,y in zip(a,b))

def metrics_for_groups(historical,local,oracle,depth):
    groups=[('shallow_0_7',range(0,8)),('middle_8_23',range(8,24)),('middle_24_39',range(24,40)),('deep_40_48',range(40,depth)),('all',range(depth))]
    ret={}
    for name,layer_ids in groups:
        if not list(layer_ids):continue
        h2=l2=o2=hl=ho=lo=0.
        for br in range(2):
            for j in layer_ids:
                h=historical[br][j];l=local[br][j];o=oracle[br][j]
                h2+=sq_pair(h);l2+=sq_pair(l);o2+=sq_pair(o)
                hl+=dot_pair(h,l);ho+=dot_pair(h,o);lo+=dot_pair(l,o)
        eps=1e-30
        c=lambda ab,na,nb: ab/max(math.sqrt(na*nb),eps)
        total2=h2+l2+2*hl
        ret.update({f'{name}_cos_hist_oracle':c(ho,h2,o2),
             f'{name}_cos_align_oracle':c(lo,l2,o2) if l2>eps else float('nan'),
             f'{name}_cos_hist_align':c(hl,h2,l2) if l2>eps else float('nan'),
             f'{name}_cos_total_oracle':c(ho+lo,total2,o2),
             f'{name}_norm_hist':math.sqrt(h2),
             f'{name}_norm_align':math.sqrt(l2),
             f'{name}_align_to_hist':math.sqrt(l2/max(h2,eps)),
             f'{name}_frac_neg_align_on_oracle':lo/max(o2,eps),
             f'{name}_proj_align_on_hist':hl/max(h2,eps),
             f'{name}_frac_orth_align':math.sqrt(max(l2-hl*hl/max(h2,eps),0.)/max(l2,eps)) if l2>eps else float('nan'),
             f'{name}_norm_oracle':math.sqrt(o2)})
    return ret

class InstrumentedEvent:
    def __init__(self,depth,lr,alpha,mode='current',intervention='full'):
        self.H=depth;self.lr=lr;self.alpha=alpha;self.mode=mode;self.intervention=intervention
        assert mode in ('current','snapshot')
        assert intervention in ('full','parallel','orthogonal','none','reverse_align','random_orth','shallow_only','deep_only')
        self.previous=None
        self.old_sample=None
        self.probes=[]

    @torch.no_grad()
    def step(self,net,x,y,t,probe=False):
        H=self.H;B=len(y);lr=self.lr
        aa,bb=net.fwd(x)
        outA=ref.output_delta(aa[-1],y);outB=ref.output_delta(bb[-1],y)
        ownA=[self.alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
        ownB=[-z for z in ownA]
        local=[[],[]]
        for b,acts,own,branch in ((0,aa,ownA,net.a),(1,bb,ownB,net.b)):
            for j in range(H):
                d=own[j].clone()
                if j<H-1:d+=(own[j+1]*(1-acts[j+2].square()))@branch.W[j+1]
                d=d*(1-acts[j+1].square())
                local[b].append((d.T@acts[j]/B,d.mean(0)))
        historical=[[],[]]
        if self.previous is not None:
            oldacts,oldw,oldout=self.previous
            for b,branch in enumerate((net.a,net.b)):
                d=oldout[b]
                grads=[None]*H
                for j in range(H-1,-1,-1):
                    w=oldw[b][j+1] if self.mode=='snapshot' else branch.W[j+1]
                    d=(d@w)*(1-oldacts[b][j+1].square())
                    grads[j]=(d.T@oldacts[b][j]/len(d),d.mean(0))
                historical[b]=grads
        if probe and self.previous is not None:
            oracle=full_task_grads(net,*self.old_sample)
            row=dict(seed=self.seed,t=t,lr=lr,alpha=self.alpha,mode=self.mode,intervention=self.intervention,**metrics_for_groups(historical,local,oracle,H))
            # For the same historical minibatch, evaluate current loss and local discrepancy
            tr=ref.evaluate(net,*self.old_sample)
            row.update(old_batch_ce=tr['loss'],old_batch_acc=tr['acc'])
            self.probes.append(row)
        # Update task output current, hidden task history and align current
        for b,(branch,acts,od) in enumerate(((net.a,aa,outA),(net.b,bb,outB))):
            for j in range(H):
                a=local[b][j]
                h=historical[b][j] if self.previous is not None else None
                if self.intervention=='none':a=tuple(torch.zeros_like(t) for t in a)
                elif self.intervention=='shallow_only' and j>=H//2:a=tuple(torch.zeros_like(t) for t in a)
                elif self.intervention=='deep_only' and j<H//2:a=tuple(torch.zeros_like(t) for t in a)
                elif self.intervention=='random_orth':
                    r=(torch.randn_like(a[0]),torch.randn_like(a[1]))
                    if h is not None:
                        z=dot_pair(r,h)/max(sq_pair(h),1e-30)
                        r=tuple(v-z*u for v,u in zip(r,h))
                    scale=math.sqrt(sq_pair(a)/max(sq_pair(r),1e-30))
                    a=tuple(scale*v for v in r)
                elif self.intervention=='reverse_align':a=tuple(-t for t in a)
                elif self.intervention in ('parallel','orthogonal'):
                    if h is None:
                        if self.intervention=='parallel':a=tuple(torch.zeros_like(t) for t in a)
                    else:
                        denom=sq_pair(h)
                        factor=dot_pair(h,a)/max(denom,1e-30)
                        para=tuple(factor*z for z in h)
                        a=para if self.intervention=='parallel' else tuple(u-v for u,v in zip(a,para))
                g=a if h is None else combine(a,h)
                branch.W[j]-=lr*g[0]
                branch.b[j]-=lr*g[1]
            branch.W[H]-=lr*(od.T@acts[H]/B)
            branch.b[H]-=lr*od.mean(0)
        # Captures matching pre-update states. Historical weight list for exact mode,
        # always grabbed before update below (note: need to capture BEFORE mutations).
        # This function builds snapshot at caller level before step, see precaptured.
        self.previous=self.precaptured
        self.old_sample=(x,y)

    @torch.no_grad()
    def capture(self,net,x,y):
        acts=net.fwd(x)
        d=(ref.output_delta(acts[0][-1],y),ref.output_delta(acts[1][-1],y))
        oldw=((tuple(w.clone() for w in net.a.W)),(tuple(w.clone() for w in net.b.W))) if self.mode=='snapshot' else (None,None)
        self.precaptured=(acts,oldw,d)

@torch.no_grad()
def train(seed,alpha=1.,lr=.05,epochs=25,mode='current',intervention='full',probe=True,depth=49):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=ref.data(seed)
    net=ref.Net(Xtr.shape[1],depth)
    ins=InstrumentedEvent(depth,lr,alpha,mode,intervention);ins.seed=seed
    ep_records=[];t=0;timer=time.perf_counter()
    probe_epochs={0,1,2,3,5,10,15,20}
    for ep in range(epochs+1):
        if ep in (0,1,2,3,5,10,15,20,25) or ep==epochs:
            r=ref.evaluate(net,Xtr,ytr);q=ref.evaluate(net,Xte,yte)
            ep_records.append(dict(seed=seed,alpha=alpha,lr=lr,mode=mode,intervention=intervention,epoch=ep,
                train_acc=r['acc'],test_acc=q['acc'],train_ce=r['loss'],test_ce=q['loss'],var_last=r['var_last'],align_last=r['align_last'],elapsed_sec=time.perf_counter()-timer))
        if ep==epochs:break
        idsall=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for batchids in np.array_split(idsall,math.ceil(len(ytr)/32)):
            ids=torch.tensor(batchids.copy(),dtype=torch.long)
            x=Xtr[ids];y=ytr[ids]
            ins.capture(net,x,y)
            ins.step(net,x,y,t,probe=probe and ep in probe_epochs and (t%43) in (1,8,20))
            t+=1
            if not torch.isfinite(net.a.W[-1]).all():raise RuntimeError(f'nonfinite at t {t}')
    return ep_records,ins.probes

@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    for mode in ('current','snapshot'):
      for alpha in (0.,1.):
        torch.manual_seed(99);n=ref.Net(64,7)
        torch.manual_seed(99);m=ref.Net(64,7)
        relay=ref.Relay(7,mode=mode,hop=7,lr=.025,alpha=alpha)
        inst=InstrumentedEvent(7,.025,alpha,mode,'full')
        rng=np.random.default_rng(4)
        for t in range(12):
            x=torch.from_numpy(rng.normal(size=(17,64)).astype(np.float32)); y=torch.from_numpy(rng.integers(0,10,size=17).astype(np.int64))
            inst.capture(m,x,y);inst.step(m,x,y,t)
            relay.step(n,x,y,t)
            z=max((wa-wb).abs().max().item() for ba,bb in ((n.a,m.a),(n.b,m.b)) for wa,wb in zip(ba.W+ba.b,bb.W+bb.b))
            assert z<1.e-6,(mode,alpha,t,z)
        print('AUDIT PASS',mode,alpha,'maximum last-step delta',z,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--alphas',type=float,nargs='+',default=[1.])
    p.add_argument('--interventions',nargs='+',default=['full','parallel','orthogonal','none'])
    p.add_argument('--mode',default='current',choices=['current','snapshot']);p.add_argument('--lr',type=float,default=.05)
    p.add_argument('--epochs',type=int,default=25);p.add_argument('--probe',action='store_true')
    args=p.parse_args();torch.set_num_threads(1)
    if args.audit:audit();sys.exit()
    os.makedirs(OUT,exist_ok=True)
    for seed in args.seeds:
        for alpha in args.alphas:
            for intervention in args.interventions:
                print('BEGIN',seed,alpha,intervention,args.mode,flush=True)
                rows,probes=train(seed,alpha,args.lr,args.epochs,args.mode,intervention,args.probe)
                for name,data in [('curves.csv',rows),('probes.csv',probes)]:
                    if data:
                        f=OUT/name
                        pd.DataFrame(data).to_csv(f,mode='a',header=not f.exists(),index=False)
                end=rows[-1]
                print('END',seed,alpha,intervention,'test',round(end['test_acc']*100,3),'train',round(end['train_acc']*100,3),'ce',round(end['test_ce'],3),'time',round(end['elapsed_sec'],2),'probes',len(probes),flush=True)
