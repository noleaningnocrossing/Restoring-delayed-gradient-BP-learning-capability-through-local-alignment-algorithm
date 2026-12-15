"""Second study: two-branch local training and delayed local innovation readout.

This is a controlled, idealized *per-sample-indexed* temporal local channel:
  (1) each layer's current update uses its own alignment plus the next alignment/task;
  (2) deeper *non-own* gradient contribution is inferred from the current parameter-update
      innovation using a local Gram operator (mini-batch weights+batch-indexed activations);
  (3) the inferred signal is saved per training example, used by the adjacent preceding
      layer only when that example is next visited (one epoch on average), no remote access.
No true asynchronous hardware pipeline, and no global-gradient use in local methods.
"""
import os, time, argparse, random, json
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
    sc=StandardScaler(); Xt=sc.fit_transform(X[tr]).astype(np.float32); Xv=sc.transform(X[te]).astype(np.float32)
    return torch.from_numpy(Xt),torch.tensor(y[tr]),torch.from_numpy(Xv),torch.tensor(y[te])

class Branch:
    def __init__(self, sizes):
        self.W=[]; self.b=[]
        for di,do in zip(sizes[:-1],sizes[1:]):
            limit=(6/(di+do))**.5
            self.W.append((torch.rand(do,di)*2-1)*limit)
            self.b.append(torch.zeros(do))
    def forward(self,x):
        acts=[x]; pres=[]
        for i,(w,b) in enumerate(zip(self.W,self.b)):
            pre=acts[-1]@w.T+b
            pres.append(pre)
            acts.append(torch.tanh(pre) if i<len(self.W)-1 else pre)
        return acts,pres

class Net:
    def __init__(self,ni,nh,hwidth=64,nout=10):
        self.a=Branch([ni]+[hwidth]*nh+[nout]); self.b=Branch([ni]+[hwidth]*nh+[nout]); self.nhidden=nh
    def fwd(self,x):
        a,pa=self.a.forward(x); b,pb=self.b.forward(x)
        return a,b,pa,pb

@torch.no_grad()
def eval_net(net,X,y):
    a,b,_,_=net.fwd(X)
    ce=.5*(F.cross_entropy(a[-1],y)+F.cross_entropy(b[-1],y)).item()
    acc=.5*((a[-1].argmax(-1)==y).float().mean().item()+(b[-1].argmax(-1)==y).float().mean().item())
    va=[]; al=[]
    for i in range(1,net.nhidden+1):
        va.append(.5*(a[i].var(dim=0,unbiased=False).mean().item()+b[i].var(dim=0,unbiased=False).mean().item()))
        al.append(.5*((a[i]-b[i])**2).mean().item())
    return {'acc':acc,'loss':ce,'var1':va[0],'var_mid':va[(len(va)-1)//2],'var_last':va[-1], 'align_last':al[-1], 'align_first':al[0], 'variances':va}

@torch.no_grad()
def batch_step(net,x,y,ids,cache,method,lr,alpha=1.0,ridge=1.e-3,gain=1.,clip=10.):
    aa,ab,_,_=net.fwd(x)
    B=x.shape[0]; H=net.nhidden; D=H+1
    # d loss/d logits, with per-sample normalization deferred to weight grad /B
    def taskdelta(logits):
        v=F.softmax(logits,dim=1).clone();v[torch.arange(B),y]-=1
        return .5*v
    out_delta_a=taskdelta(aa[-1]);out_delta_b=taskdelta(ab[-1])
    # positive branch: align own dL/d activation; negative branch vice versa
    ownA=[alpha*(aa[j+1]-ab[j+1])/aa[j+1].shape[1] for j in range(H)]
    ownB=[-t for t in ownA]
    downA=[None]*H;downB=[None]*H
    for j in range(H):
        # next objective only: next align or task
        if j==H-1:
            nextA=out_delta_a@net.a.W[H]
            nextB=out_delta_b@net.b.W[H]
        else:
            depA=ownA[j+1]*(1-aa[j+2].square())
            depB=ownB[j+1]*(1-ab[j+2].square())
            nextA=depA@net.a.W[j+1]
            nextB=depB@net.b.W[j+1]
            if cache is not None:
                # One-sample-index delayed signal from deeper layer's past update.
                # Cache records per-sample dL_down/dpre_{j+1} from previous exposure.
                read_ids = (ids+cache['a'][j+1].shape[0]//2)%cache['a'][j+1].shape[0] if method=='innovation_comp_shuffled' else ids
                nextA=nextA+cache['a'][j+1][read_ids]@net.a.W[j+1]*gain
                nextB=nextB+cache['b'][j+1][read_ids]@net.b.W[j+1]*gain
        downA[j]=nextA*(1-aa[j+1].square())
        downB[j]=nextB*(1-ab[j+1].square())
    dA=[(ownA[j]*(1-aa[j+1].square())+downA[j]) for j in range(H)]+[out_delta_a]
    dB=[(ownB[j]*(1-ab[j+1].square())+downB[j]) for j in range(H)]+[out_delta_b]
    # Compute update innovations from (actual update - own-align update).
    # In this idealized SGD setup these are exact batch residual matrices.
    new_cache=None
    if cache is not None:
        new_cache={'a':[],'b':[]}
        for br,acts,down,tar in [('a',aa,downA,new_cache['a']),('b',ab,downB,new_cache['b'])]:
            for j in range(H):
                inp=acts[j]
                Hmat=torch.cat([inp,torch.ones(B,1)],dim=1)
                # Update residual in augmented (weight,bias) coordinates, divided by -eta
                inov_grad=(down[j].T@Hmat)/B
                # The observable response of an update residue on local batch input.
                signal=Hmat@inov_grad.T   # = Gram @ down
                if method=='innovation_raw':
                    rec=signal
                elif method in ('innovation_comp','innovation_comp_shuffled'):
                    gram=(Hmat@Hmat.T)/B
                    # Damped inverse, controls singularity near representation collapse
                    rec=torch.linalg.solve(gram+ridge*torch.eye(B),signal)
                    # Per-sample vector clipping to prevent unbounded gain
                    nr=rec.norm(dim=1,keepdim=True)
                    rec=rec*(clip/nr.clamp(min=clip))
                elif method=='innovation_exact':
                    # Diagnostic oracle of a perfect local innovation extractor; does not use BP
                    rec=down[j]
                else:
                    raise ValueError(method)
                tar.append(rec.detach().clone())
    for branch,acts,deltas in ((net.a,aa,dA),(net.b,ab,dB)):
        for j in range(D):
            gradW=deltas[j].T@acts[j]/B
            gradb=deltas[j].mean(dim=0)
            branch.W[j]-=lr*gradW
            branch.b[j]-=lr*gradb
    if cache is not None:
        for br in ['a','b']:
            for j in range(H):
                cache[br][j][ids]=new_cache[br][j]
    return


def run(seed,depth,method,epochs,batch_size,lr,alpha,ridge,gain,clip,record_every):
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    Xtr,ytr,Xte,yte=data(seed)
    n=len(Xtr)
    net=Net(Xtr.shape[1],depth)
    cache=None
    if method.startswith('innovation'):
        cache={br:[torch.zeros(n,64) for _ in range(depth)] for br in ('a','b')}
    rows=[];tic=time.perf_counter()
    for ep in range(epochs+1):
        if ep%record_every==0 or ep in [0,1,2,5,10,20,40,60,epochs]:
            tr=eval_net(net,Xtr,ytr); te=eval_net(net,Xte,yte)
            rows.append(dict(seed=seed,depth=depth,method=method,epoch=ep,train_acc=tr['acc'],test_acc=te['acc'], train_loss=tr['loss'],test_loss=te['loss'],var1=tr['var1'],var_mid=tr['var_mid'],var_last=tr['var_last'],align_first=tr['align_first'],align_last=tr['align_last'],seconds=time.perf_counter()-tic,**{f'var_{i+1}':v for i,v in enumerate(tr['variances'])}))
        if ep==epochs:break
        # keep data order fixed per seed+epoch across methods
        inds=np.random.default_rng(seed*100000+ep).permutation(n)
        for idsnp in np.array_split(inds,int(np.ceil(n/batch_size))):
            ix=torch.as_tensor(idsnp,dtype=torch.long)
            if method in ('bp_task','bp_joint'):
                # Hand-derived backprop, uses full downstream gradient
                aa,ab,_,_=net.fwd(Xtr[ix]); B=len(ix); H=depth
                def logits_d(v):
                    p=F.softmax(v[-1],dim=1).clone();p[torch.arange(B),ytr[ix]]-=1
                    return .5*p
                for branch,activations,dout,sign in [(net.a,aa,logits_d(aa),1),(net.b,ab,logits_d(ab),-1)]:
                    ds=[None]*(H+1);ds[H]=dout
                    for j in reversed(range(H)):
                        dact=ds[j+1]@branch.W[j+1]
                        if method=='bp_joint':
                            dact=dact+sign*alpha*(aa[j+1]-ab[j+1])/aa[j+1].shape[1]
                        ds[j]=dact*(1-activations[j+1].square())
                    grads=[(ds[j].T@activations[j]/B,ds[j].mean(0)) for j in range(H+1)]
                    for j,(gw,gb) in enumerate(grads):
                        branch.W[j]-=lr*gw;branch.b[j]-=lr*gb
            else:
                batch_step(net,Xtr[ix],ytr[ix],ix,cache,method,lr,alpha,ridge,gain,clip)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--epochs',type=int,default=80)
    ap.add_argument('--batch-size',type=int,default=32)
    ap.add_argument('--lr',type=float,default=.05)
    ap.add_argument('--alpha',type=float,default=1.)
    ap.add_argument('--ridge',type=float,default=.001)
    ap.add_argument('--gain',type=float,default=1.)
    ap.add_argument('--clip',type=float,default=10.)
    ap.add_argument('--depths',type=int,nargs='+',default=[3,5,7])
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    ap.add_argument('--methods',nargs='+',default=['bp_task','bp_joint','local','innovation_raw','innovation_comp'])
    ap.add_argument('--record-every',type=int,default=5)
    ap.add_argument('--outdir',default='/mnt/data/local_learning_experiment2')
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.outdir);out.mkdir(exist_ok=True,parents=True)
    (out/'config.json').write_text(json.dumps(vars(args),ensure_ascii=False,indent=2))
    final=[];curve=[];t0=time.time()
    for depth in args.depths:
        for seed in args.seeds:
            for method in args.methods:
                rr=run(seed,depth,method,args.epochs,args.batch_size,args.lr,args.alpha,args.ridge,args.gain,args.clip,args.record_every)
                curve.extend(rr);final.append(rr[-1]);last=rr[-1]
                print(f'depth={depth} seed={seed} method={method:19} acc={last["test_acc"]:.3f} loss={last["test_loss"]:.3f} var_last={last["var_last"]:.6f} sec={last["seconds"]:.1f} elapsed={time.time()-t0:.1f}',flush=True)
                pd.DataFrame(curve).to_csv(out/'curves.csv',index=False);pd.DataFrame(final).to_csv(out/'final.csv',index=False)
    pd.DataFrame(final).groupby(['depth','method'],as_index=False).agg(test_acc=('test_acc','mean'),acc_sd=('test_acc','std'),test_loss=('test_loss','mean'),var_last=('var_last','mean')).to_csv(out/'summary.csv',index=False)

if __name__=='__main__':main()
