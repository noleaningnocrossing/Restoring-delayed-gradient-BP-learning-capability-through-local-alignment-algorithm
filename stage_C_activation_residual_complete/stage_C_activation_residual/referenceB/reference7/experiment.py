#!/usr/bin/env python3
"""Round 7: localized alignment with difficult LR and heterogeneous credit-assignment delays.

Reference architecture: round-4 run.py (sklearn Digits; two 49-layer Tanh MLP branches,
32 samples/batch, SGD, seed-matched shuffle and data split). Uses exact round-4
baseline and Relay for immediate event; a separately audited relay adds deferral
boundaries only on deep (output-side) part of the network.

Heterogeneous delay: one tick from output to first hidden stage; in a chosen deep
half, every four completed hidden stages require one additional training tick
before passing the same historical batch to the next stage. In the shallow half,
remaining stages are processed in that same tick. This is a scheduling change,
NOT an architectural skip connection; all JVP/VJPs are computed in original order.
"""
from __future__ import annotations
import sys, math, random, time, argparse, gc, json
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
REFDIR=(ROOT/'reference4') if (ROOT/'reference4'/'run.py').exists() else (ROOT.parent/'local_learning_experiment4')
sys.path.insert(0,str(REFDIR))
import run as ref

RECORDS=(0,1,2,3,5,8,10,15,20,25,30,40,50,60,80)

class MixedRelay:
    def __init__(self,H,lr,alpha=0.,mode='current',schedule='split_deep4'):
        assert mode in ('current','snapshot')
        assert schedule in ('event','split_deep4','split_deep8','split_deep1','split_once','uniform_block4')
        self.H=H;self.lr=lr;self.alpha=alpha;self.mode=mode;self.schedule=schedule
        self.hist=[{} for _ in range(H)]
        self.packets=[]
        self.peak_contexts=0;self.peak_packets=0;self.stage_delay_sum=0;self.stage_count=0
        self.shallow_lags=[];self.deep_lags=[]
    def defers(self,j):
        """Whether packet must wait a tick after it has processed hidden layer j."""
        if j==0 or self.schedule=='event':return False
        if self.schedule=='split_deep1':return j>=self.H//2
        if self.schedule=='split_once':return j==self.H//2
        if self.schedule=='split_deep4':return j>=self.H//2 and (self.H-j)%4==0
        if self.schedule=='split_deep8':return j>=self.H//2 and (self.H-j)%8==0
        if self.schedule=='uniform_block4':return (self.H-j)%4==0
        raise ValueError
    def stats(self):
        return dict(avg_stage_delay=self.stage_delay_sum/max(self.stage_count,1),
            peak_contexts=self.peak_contexts,peak_packets=self.peak_packets,
            pending_contexts=sum(len(z) for z in self.hist),
            shallow_last_delay=(float(np.mean(self.shallow_lags)) if self.shallow_lags else None),
            deep_first_delay=(float(np.mean(self.deep_lags)) if self.deep_lags else None))
    @torch.no_grad()
    def step(self,net,x,y,t):
        H=self.H;B=len(y);lr=self.lr
        aa,bb=net.fwd(x); da_out=ref.output_delta(aa[-1],y);db_out=ref.output_delta(bb[-1],y)
        for j in range(H):
            ctx=(aa[j].clone(),aa[j+1].clone(),bb[j].clone(),bb[j+1].clone())
            if self.mode=='snapshot':ctx+=(net.a.W[j+1].clone(),net.b.W[j+1].clone())
            self.hist[j][t]=ctx
        self.peak_contexts=max(self.peak_contexts,sum(len(x) for x in self.hist))
        ownA=[self.alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
        ownB=[-o for o in ownA]
        locA=[None]*H;locB=[None]*H
        for j in range(H):
            pa=ownA[j].clone();pb=ownB[j].clone()
            if j<H-1:
                pa+=(ownA[j+1]*(1-aa[j+2].square()))@net.a.W[j+1]
                pb+=(ownB[j+1]*(1-bb[j+2].square()))@net.b.W[j+1]
            locA[j]=pa*(1-aa[j+1].square())
            locB[j]=pb*(1-bb[j+1].square())
        taskA=[None]*H;taskB=[None]*H
        oldA=[None]*H;oldB=[None]*H
        outgoing=[]
        for due,s,start,dnextA,dnextB in self.packets:
            if due>t:
                outgoing.append((due,s,start,dnextA,dnextB));continue
            j=start
            while j>=0:
                inA,hA,inB,hB,*snap=self.hist[j].pop(s)
                if self.mode=='snapshot':
                    preA=dnextA@snap[0];preB=dnextB@snap[1]
                else:
                    preA=dnextA@net.a.W[j+1];preB=dnextB@net.b.W[j+1]
                dA=preA*(1-hA.square());dB=preB*(1-hB.square())
                assert taskA[j] is None, f'overlap at layer {j}, tick={t}'
                taskA[j]=dA;taskB[j]=dB;oldA[j]=inA;oldB[j]=inB
                self.stage_delay_sum+=t-s;self.stage_count+=1
                if j==0:self.shallow_lags.append(t-s)
                if j==H-1:self.deep_lags.append(t-s)
                dnextA,dnextB=dA,dB
                if self.defers(j):
                    outgoing.append((t+1,s,j-1,dnextA,dnextB));break
                j-=1
        # Every new batch starts its task-gradient propagation at next tick.
        outgoing.append((t+1,t,H-1,da_out,db_out))
        self.packets=outgoing
        self.peak_packets=max(self.peak_packets,len(self.packets))
        # Output layer gets *current* supervised update. Hidden layers get
        # *current* local alignment + matched historical task gradient if ready.
        for j in range(H+1):
            if j==H:
                for br,delta,act in ((net.a,da_out,aa[H]),(net.b,db_out,bb[H])):
                    br.W[j]-=lr*(delta.T@act/B)
                    br.b[j]-=lr*delta.mean(0)
            else:
                for br,dlocal,act,dtask,old in ((net.a,locA[j],aa[j],taskA[j],oldA[j]),
                                                  (net.b,locB[j],bb[j],taskB[j],oldB[j])):
                    g=dlocal.T@act/B
                    b=dlocal.mean(0)
                    if dtask is not None:
                        g+=dtask.T@old/len(dtask)
                        b+=dtask.mean(0)
                    br.W[j]-=lr*g
                    br.b[j]-=lr*b

@torch.no_grad()
def audit():
    torch.set_num_threads(1)
    for mode in ('current','snapshot'):
        for alpha in (0.,1.):
            torch.manual_seed(199);n0=ref.Net(64,7)
            torch.manual_seed(199);n1=ref.Net(64,7)
            orig=ref.Relay(7,mode=mode,hop=7,lr=.023,alpha=alpha)
            new=MixedRelay(7,lr=.023,alpha=alpha,mode=mode,schedule='event')
            rng=np.random.default_rng(77)
            for t in range(18):
                X=torch.from_numpy(rng.normal(size=(16,64)).astype(np.float32))
                y=torch.from_numpy(rng.integers(0,10,size=(16,))).long()
                orig.step(n0,X,y,t);new.step(n1,X,y,t)
                maxerr=max((w0-w1).abs().max().item() for b0,b1 in [(n0.a,n1.a),(n0.b,n1.b)] for w0,w1 in zip(b0.W,b1.W))
                assert maxerr<1e-7, (mode,alpha,t,maxerr)
            print('PASS relay exact identity',mode,alpha,'maxerr',maxerr,flush=True)
    for sched in ('split_deep4','split_deep8','split_deep1','split_once','uniform_block4'):
        torch.manual_seed(22);net=ref.Net(64,13);r=MixedRelay(13,.01,.3,'snapshot',sched)
        rng=np.random.default_rng(31)
        for t in range(65):
            x=torch.from_numpy(rng.normal(size=(10,64)).astype(np.float32))
            y=torch.from_numpy(rng.integers(0,10,size=(10,))).long()
            r.step(net,x,y,t)
        # Packet ages should exactly match the schedule for all fully arrived batches.
        actual=r.stats()['shallow_last_delay']
        target=1+sum(r.defers(j) for j in range(13))
        assert actual is not None and abs(actual-target)<1e-7,(sched,actual,target)
        print('PASS heterogeneous delay',sched,'expected',target,'observed',actual,flush=True)

@torch.no_grad()
def train(seed,lr,method,alpha,epochs=25,depth=49,batch_size=32,verbose=False):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=ref.data(seed); net=ref.Net(Xtr.shape[1],depth)
    if method.startswith('event_'):
        mode=method.split('_',1)[1]
        relay=ref.Relay(depth,mode=mode,hop=depth,lr=lr,alpha=alpha)
    elif method.startswith('mix:'):
        _,sch,version=method.split(':') if ':' in method else (None,None,None)
        # format 'mix:split_deep4:current'
        relay=MixedRelay(depth,lr=lr,alpha=alpha,mode=version,schedule=sch)
    else:relay=None
    tic=time.perf_counter();curves=[];steps=0;failure=False
    for ep in range(epochs+1):
        if ep in RECORDS or ep==epochs:
            tr=ref.evaluate(net,Xtr,ytr);te=ref.evaluate(net,Xte,yte)
            row=dict(seed=seed,lr=lr,method=method,alpha=alpha,depth=depth,epoch=ep,steps=steps,
                     test_acc=te['acc'],train_acc=tr['acc'],test_ce=te['loss'],train_ce=tr['loss'],
                     var_last=tr['var_last'],align_last=tr['align_last'],runtime_s=time.perf_counter()-tic)
            curves.append(row)
        if ep==epochs or failure:break
        idsall=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for ixnp in np.array_split(idsall,math.ceil(len(ytr)/batch_size)):
            ix=torch.from_numpy(ixnp.copy()).long()
            if relay is None:
                ref.baseline_step(net,Xtr[ix],ytr[ix],lr,alpha,method)
            else:relay.step(net,Xtr[ix],ytr[ix],steps)
            steps+=1
            if not torch.isfinite(net.a.W[-1]).all():failure=True;break
    final=curves[-1].copy();final.update(dict(failed=failure,epochs_requested=epochs))
    if relay is not None:
        stats=relay.stats()
        final.update({('relay_'+k):v for k,v in stats.items() if isinstance(v,(int,float,type(None)))})
    if verbose:print('FIN',method,'lr',lr,'alpha',alpha,'seed',seed,'ep',final['epoch'],
        'acc',round(final['test_acc']*100,2),'ce',round(final['test_ce'],3),'time',round(final['runtime_s'],1),flush=True)
    return curves,final

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--audit',action='store_true');ap.add_argument('--lr',type=float,nargs='+',default=[.035,.05]);
    ap.add_argument('--alpha',type=float,nargs='+',default=[0.,.3,1.]);ap.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    ap.add_argument('--methods',nargs='+',default=['bp_task','event_current','event_snapshot','mix:split_deep4:current','mix:split_deep4:snapshot'])
    ap.add_argument('--epochs',type=int,default=25);ap.add_argument('--depth',type=int,default=49)
    ap.add_argument('--out',default=str(ROOT));ap.add_argument('--force',action='store_true')
    args=ap.parse_args();torch.set_num_threads(1)
    if args.audit:audit();return
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    print('RUN',args,'start',flush=True)
    for seed in args.seeds:
      for lr in args.lr:
        for method in args.methods:
          alphas=[0.] if method=='bp_task' else args.alpha
          for alpha in alphas:
            name=f'seed{seed}_lr{lr:.5f}_method{method.replace(":","-")}_a{alpha:.5f}_ep{args.epochs}.json'
            file=out/'runs'/name
            if file.exists() and not args.force:
                print('SKIP',name,flush=True);continue
            curve,last=train(seed,lr,method,alpha,args.epochs,args.depth,verbose=True)
            (out/'runs').mkdir(parents=True,exist_ok=True)
            file.write_text(json.dumps({'config':{'seed':seed,'lr':lr,'method':method,'alpha':alpha,'epochs':args.epochs},
                                        'curves':curve,'final':last},allow_nan=True))
            gc.collect()
if __name__=='__main__':main()
