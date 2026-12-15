"""Fourth study: block-delayed credit assignment and historical-weight recovery.

Baseline: full BP (task/joint), previous one-hop relay (task + local align).
New: event-driven next-tick full relay; block K=4 with current/snapshot weights;
block K=4 with *exact* low-rank SGD UPDATE LOGS, no full weight snapshots.

Terminology: 1 training tick = 1 full forward minibatch plus local updates.
'event' means forwarding a historical packet through all hidden layers on the
next tick; it has a serial full-chain reverse compute on that tick, so it is
not proof of parallel throughput benefit. Blocks amortize relay across ticks.

Batch data: sklearn Digits, same architecture/settings as prior third study.
"""
from __future__ import annotations
import argparse, csv, gc, json, math, random, time, re
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def data(seed):
    d=load_digits(); X=np.asarray(d.data,dtype=np.float32); y=np.asarray(d.target,dtype=np.int64)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
    sc=StandardScaler()
    return (torch.from_numpy(sc.fit_transform(X[tr]).astype(np.float32)),torch.from_numpy(y[tr]),
            torch.from_numpy(sc.transform(X[te]).astype(np.float32)),torch.from_numpy(y[te]))

class Branch:
    def __init__(self, sizes):
        self.W=[];self.b=[]
        for di,do in zip(sizes[:-1],sizes[1:]):
            lim=(6/(di+do))**.5
            self.W.append((torch.rand(do,di)*2-1)*lim)
            self.b.append(torch.zeros(do))
    def forward(self,x):
        acts=[x]
        for j,(w,b) in enumerate(zip(self.W,self.b)):
            pre=acts[-1]@w.T+b
            acts.append(torch.tanh(pre) if j<len(self.W)-1 else pre)
        return acts
class Net:
    def __init__(self,d,depth,width=64,classes=10):
        self.a=Branch([d]+[width]*depth+[classes]);self.b=Branch([d]+[width]*depth+[classes]);self.depth=depth
    def fwd(self,x):return self.a.forward(x),self.b.forward(x)

@torch.no_grad()
def evaluate(net, X, y):
    a,b=net.fwd(X);H=net.depth
    acc=.5*((a[-1].argmax(-1)==y).float().mean().item()+(b[-1].argmax(-1)==y).float().mean().item())
    loss=.5*(F.cross_entropy(a[-1],y)+F.cross_entropy(b[-1],y)).item()
    var=.5*(a[H].var(0,unbiased=False).mean().item()+b[H].var(0,unbiased=False).mean().item())
    align=.5*(a[H]-b[H]).square().mean().item()
    return dict(acc=acc,loss=loss,var_last=var,align_last=align)

def output_delta(logits,y):
    d=F.softmax(logits,dim=1).clone();d[torch.arange(len(y)),y]-=1
    return .5*d

@torch.no_grad()
def baseline_step(net,x,y,lr,alpha,method):
    aa,bb=net.fwd(x);B=len(y);H=net.depth
    da=output_delta(aa[-1],y);db=output_delta(bb[-1],y)
    ownA=[alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
    ownB=[-q for q in ownA]
    dsA=[None]*(H+1);dsB=[None]*(H+1);dsA[H]=da;dsB[H]=db
    if method in ('bp_task','bp_joint'):
        for j in reversed(range(H)):
            xa=dsA[j+1]@net.a.W[j+1];xb=dsB[j+1]@net.b.W[j+1]
            if method=='bp_joint':xa=xa+ownA[j];xb=xb+ownB[j]
            dsA[j]=xa*(1-aa[j+1].square());dsB[j]=xb*(1-bb[j+1].square())
    elif method=='local':
        for j in range(H):
            xa=ownA[j].clone();xb=ownB[j].clone()
            if j==H-1:
                xa+=da@net.a.W[H];xb+=db@net.b.W[H]
            else:
                xa+=(ownA[j+1]*(1-aa[j+2].square()))@net.a.W[j+1]
                xb+=(ownB[j+1]*(1-bb[j+2].square()))@net.b.W[j+1]
            dsA[j]=xa*(1-aa[j+1].square());dsB[j]=xb*(1-bb[j+1].square())
    else:raise ValueError(method)
    for br,acts,ds in ((net.a,aa,dsA),(net.b,bb,dsB)):
        for j in range(H+1):
            br.W[j]-=lr*(ds[j].T@acts[j]/B)
            br.b[j]-=lr*ds[j].mean(0)

class Relay:
    def __init__(self,H,mode='current',hop=1,lr=.05,alpha=1.):
        assert mode in ('current','snapshot','log_exact')
        self.H=H;self.mode=mode;self.hop=hop;self.lr=lr;self.alpha=alpha
        self.hist=[{} for _ in range(H)]
        self.packets=[]   # (due_tick, batch_tick, next_hidden_stage, da, db)
        # For per-layer weight updates, a log of low-rank factors U,V: dW=U@V.T.
        self.logs=[deque() for _ in range(H+1)] if mode=='log_exact' else None
        self.relay_count=0;self.total_delay=0;self.max_contexts=0;self.peak_extra_bytes=0
        self.max_packets=0;self.version_rel_err_sum=0.;self.version_err_count=0
        self.max_snapshot_delta_err=0.

    @staticmethod
    def _bytes(obj):
        if isinstance(obj,torch.Tensor):return obj.numel()*obj.element_size()
        if isinstance(obj,(tuple,list,deque)):return sum(Relay._bytes(q) for q in obj)
        if isinstance(obj,dict):return sum(Relay._bytes(q) for q in obj.values())
        return 0

    def _extra_memory(self):
        return self._bytes(self.hist)+self._bytes(self.packets)+(self._bytes(self.logs) if self.logs is not None else 0)

    def historical_weight_matmul(self,net,branch,layer,s,delta):
        W=branch.W[layer]
        if self.mode=='current':return delta@W
        if self.mode=='snapshot':raise RuntimeError('snapshot handled by direct ctx weights')
        # Current W_t = W_s + sum_{k=s}^{t-1} dW_k. Exact for SGD low-rank logs.
        out=delta@W
        index=0 if branch is net.a else 1
        for k,Ua,Va,Ub,Vb in self.logs[layer]:
            if k<s:continue
            U,V=(Ua,Va) if index==0 else (Ub,Vb)
            if U is not None:
                out=out-(delta@U)@V.T
        return out

    @torch.no_grad()
    def step(self,net,x,y,t):
        H=self.H;B=len(y);lr=self.lr
        aa,bb=net.fwd(x);da_out=output_delta(aa[-1],y);db_out=output_delta(bb[-1],y)
        for j in range(H):
            ctx=(aa[j].clone(),aa[j+1].clone(),bb[j].clone(),bb[j+1].clone())
            if self.mode=='snapshot':ctx+=(net.a.W[j+1].clone(),net.b.W[j+1].clone())
            self.hist[j][t]=ctx
        self.max_contexts=max(self.max_contexts,sum(len(h) for h in self.hist))
        # All updates computed before changing any weights, for consistent packet decoding.
        locA=[None]*H;locB=[None]*H
        ownA=[self.alpha*(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
        ownB=[-v for v in ownA]
        for j in range(H):
            a=ownA[j].clone();b=ownB[j].clone()
            if j<H-1:
                a+=(ownA[j+1]*(1-aa[j+2].square()))@net.a.W[j+1]
                b+=(ownB[j+1]*(1-bb[j+2].square()))@net.b.W[j+1]
            locA[j]=a*(1-aa[j+1].square());locB[j]=b*(1-bb[j+1].square())
        # One historical batch's task contribution can reach each hidden stage per step.
        taskA=[None]*H;taskB=[None]*H
        oldA=[None]*H;oldB=[None]*H
        outgoing=[]
        for due,s,start,dnextA,dnextB in self.packets:
            if due>t:
                outgoing.append((due,s,start,dnextA,dnextB));continue
            for j in range(start,max(-1,start-self.hop),-1):
                inA,hA,inB,hB,*snap=self.hist[j].pop(s)
                if self.mode=='snapshot':
                    preA=dnextA@snap[0];preB=dnextB@snap[1]
                elif self.mode=='log_exact':
                    preA=self.historical_weight_matmul(net,net.a,j+1,s,dnextA)
                    preB=self.historical_weight_matmul(net,net.b,j+1,s,dnextB)
                else:
                    preA=dnextA@net.a.W[j+1];preB=dnextB@net.b.W[j+1]
                dA=preA*(1-hA.square());dB=preB*(1-hB.square())
                assert taskA[j] is None, 'overlapping packet at stage'
                taskA[j]=dA;taskB[j]=dB;oldA[j]=inA;oldB[j]=inB
                self.relay_count+=1;self.total_delay+=t-s
                dnextA,dnextB=dA,dB
            nxt=start-self.hop
            if nxt>=0:outgoing.append((t+1,s,nxt,dnextA,dnextB))
        # Current output δ enters queue for next training tick, not current.
        outgoing.append((t+1,t,H-1,da_out,db_out))
        self.packets=outgoing
        self.max_packets=max(self.max_packets,len(self.packets))

        # Record UPDATE matrices in rank-B / rank-2B factors, not full historical W.
        # Each layer receives at most one current align and one historical task batch.
        for j in range(H+1):
            factors=[]
            if j==H:
                dA,dB=da_out,db_out
                xA,xB=aa[H],bb[H]
                gaA=dA.T@xA/B;gaB=dB.T@xB/B
                biasA=dA.mean(0);biasB=dB.mean(0)
                if self.logs is not None:
                    self.logs[j].append((t,-lr*dA.T/B,xA.T.clone(),-lr*dB.T/B,xB.T.clone()))
            else:
                dA,dB=locA[j],locB[j]
                xA,xB=aa[j],bb[j]
                gaA=dA.T@xA/B;gaB=dB.T@xB/B
                biasA=dA.mean(0);biasB=dB.mean(0)
                uA=[-lr*dA.T/B];vA=[xA.T.clone()]
                uB=[-lr*dB.T/B];vB=[xB.T.clone()]
                if taskA[j] is not None:
                    dtA,dtB=taskA[j],taskB[j]
                    gaA+=dtA.T@oldA[j]/len(dtA)
                    gaB+=dtB.T@oldB[j]/len(dtB)
                    biasA+=dtA.mean(0);biasB+=dtB.mean(0)
                    uA.append(-lr*dtA.T/len(dtA));vA.append(oldA[j].T.clone())
                    uB.append(-lr*dtB.T/len(dtB));vB.append(oldB[j].T.clone())
                if self.logs is not None:
                    self.logs[j].append((t,torch.cat(uA,dim=1),torch.cat(vA,dim=1),torch.cat(uB,dim=1),torch.cat(vB,dim=1)))
            for br,grad,bgrad in ((net.a,gaA,biasA),(net.b,gaB,biasB)):
                br.W[j]-=lr*grad
                br.b[j]-=lr*bgrad
        if self.logs is not None:
            # All packets have age <= ceil(H/hop). Keep enough logs to recover old W
            # at the next step; oldest possible needed time is current t - ceil(H/hop).
            max_age=math.ceil(H/self.hop)+2
            for log in self.logs:
                while log and log[0][0] < t-max_age:log.popleft()
        self.peak_extra_bytes=max(self.peak_extra_bytes,self._extra_memory())

    def stats(self):
        return dict(hop=self.hop,version=self.mode,relay_count=self.relay_count,
                    avg_stage_delay=self.total_delay/self.relay_count if self.relay_count else 0,
                    max_contexts=self.max_contexts,max_packets=self.max_packets,
                    peak_extra_mib=self.peak_extra_bytes/1048576,
                    pending_contexts=sum(len(h) for h in self.hist))

@torch.no_grad()
def run(seed,depth,method,epochs=40,batch_size=32,lr=.05,alpha=1.,record_every=10):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=data(seed);N=len(ytr)
    net=Net(Xtr.shape[1],depth)
    if method=='delay1':relay=Relay(depth,'current',hop=1,lr=lr,alpha=alpha)
    elif method=='event':relay=Relay(depth,'current',hop=depth,lr=lr,alpha=alpha)
    elif re.fullmatch(r'block[0-9]+(?:_snapshot|_log)?',method):
        hop=int(re.search(r'[0-9]+',method).group())
        mode='snapshot' if method.endswith('_snapshot') else ('log_exact' if method.endswith('_log') else 'current')
        relay=Relay(depth,mode,hop=hop,lr=lr,alpha=alpha)
    else:relay=None
    curves=[];tick=0;tic=time.perf_counter()
    for ep in range(epochs+1):
        if ep%record_every==0 or ep in (0,1,2,5,epochs):
            a=evaluate(net,Xtr,ytr);b=evaluate(net,Xte,yte)
            curves.append(dict(seed=seed,depth=depth,method=method,epoch=ep,
                         train_acc=a['acc'],test_acc=b['acc'],train_loss=a['loss'],test_loss=b['loss'],
                         var_last=a['var_last'],align_last=a['align_last'],elapsed_sec=time.perf_counter()-tic))
        if ep==epochs:break
        inds=np.random.default_rng(seed*100000+ep).permutation(N)
        for idsnp in np.array_split(inds,math.ceil(N/batch_size)):
            ix=torch.from_numpy(idsnp.copy()).long()
            if relay is None:baseline_step(net,Xtr[ix],ytr[ix],lr,alpha,method)
            else:relay.step(net,Xtr[ix],ytr[ix],tick)
            tick+=1
    stats=relay.stats() if relay else dict(hop=0,version='none',relay_count=0,avg_stage_delay=0.,max_contexts=0,max_packets=0,peak_extra_mib=0,pending_contexts=0)
    stats.update(dict(seed=seed,depth=depth,method=method,epochs=epochs,steps=tick))
    return curves,stats,net


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--depths',type=int,nargs='+',default=[9,13,25,49]);ap.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    ap.add_argument('--methods',nargs='+',default=['bp_task','delay1','event','block4','block4_snapshot','block4_log'])
    ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--record-every',type=int,default=10)
    ap.add_argument('--lr',type=float,default=.05);ap.add_argument('--alpha',type=float,default=1.)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--outdir',default='/mnt/data/local_learning_experiment4')
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.outdir);out.mkdir(exist_ok=True,parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),indent=2,ensure_ascii=False))
    allcurves=[];allstats=[];start=time.perf_counter()
    for H in args.depths:
        for seed in args.seeds:
            for m in args.methods:
                cr,st,_=run(seed,H,m,args.epochs,args.batch_size,args.lr,args.alpha,args.record_every)
                allcurves.extend(cr);allstats.append(dict(**st,**{k:cr[-1][k] for k in ['test_acc','test_loss','var_last','elapsed_sec']}))
                print(f'H={H:2d} seed={seed:2d} {m:17s} acc={cr[-1]["test_acc"]*100:6.2f}% loss={cr[-1]["test_loss"]:.3f} var={cr[-1]["var_last"]:.3f} sec={cr[-1]["elapsed_sec"]:6.2f} buffer={st["peak_extra_mib"]:.1f}MiB elapsed={time.perf_counter()-start:.1f}s',flush=True)
                pd.DataFrame(allcurves).to_csv(out/'curves.csv',index=False)
                pd.DataFrame(allstats).to_csv(out/'final.csv',index=False)
                gc.collect()
    df=pd.DataFrame(allstats)
    df.groupby(['depth','method'],as_index=False).agg(acc=('test_acc','mean'),acc_sd=('test_acc','std'),
                var=('var_last','mean'),sec=('elapsed_sec','mean'),buffer_mib=('peak_extra_mib','mean'),
                avg_stage_delay=('avg_stage_delay','mean')).to_csv(out/'summary.csv',index=False)

if __name__=='__main__':main()
