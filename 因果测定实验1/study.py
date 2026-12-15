#!/usr/bin/env python3
"""Round 11: output-side mechanism vs shallow-gradient transport in 49-layer delayed Event.
Reuses reference implementation of InstrumentedEvent. Fixed batch shuffles and seeds.
Additional intervention freezes lower 24 hidden-layer parameters, keeping Event's delayed
supervision packet path unchanged for output-side learning. No offline probe used to train.
"""
from __future__ import annotations
import os, sys, time, math, random, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str((ROOT/'reference').resolve()))
import mechanism as mech
ref=mech.ref

@torch.no_grad()
def layer_stats(net,X,y):
    H=net.depth
    aa,bb=net.fwd(X)
    result={}
    for name, inds in [('input',[0,7,23]),('middle',[24,32,39]),('output',[40,44,48])]:
        asub=[aa[j+1] for j in inds];bsub=[bb[j+1] for j in inds]
        deriv=torch.stack([(1-q.square()).mean() for q in asub+bsub]).mean().item()
        variance=torch.stack([q.var(0,unbiased=False).mean() for q in asub+bsub]).mean().item()
        dis=torch.stack([.5*(aa[j+1]-bb[j+1]).square().mean() for j in inds]).mean().item()
        result.update({name+'_tanh_derivative':deriv,name+'_variance':variance,name+'_branch_disagreement':dis})
    result['output_branch_agreement']=(aa[-1].argmax(-1)==bb[-1].argmax(-1)).float().mean().item()
    # Current supervised δ, computed exactly by the chain rule, no parameter update.
    for name, indices in [('shallow',range(0,8)),('interface',range(21,27)),('deep',range(40,49))]:
        magnitudes=[]
        for br,acts in ((net.a,aa),(net.b,bb)):
            delta=ref.output_delta(acts[-1],y)
            grads=[]
            for j in range(H-1,-1,-1):
                delta=(delta@br.W[j+1])*(1-acts[j+1].square())
                if j in indices:magnitudes.append(delta.square().mean().sqrt())
        result[name+'_task_delta_rms']=torch.stack(magnitudes).mean().item()
    return result

@torch.no_grad()
def ridge_probe(net,Xtr,ytr,Xte,yte,layer,reg=1.0):
    aa,bb=net.fwd(Xtr);cc,dd=net.fwd(Xte)
    outs=[]
    for a,b in ((aa[layer],cc[layer]),(bb[layer],dd[layer])):
        m=a.mean(0,keepdim=True);st=a.std(0,keepdim=True,unbiased=False).clamp_min(.01)
        A=(a-m)/st; B=(b-m)/st
        A=torch.cat((A,torch.ones(len(A),1)),dim=1);B=torch.cat((B,torch.ones(len(B),1)),dim=1)
        target=F.one_hot(ytr,num_classes=10).float()
        penalty=torch.eye(A.shape[1]);penalty[-1,-1]=0
        weight=torch.linalg.solve(A.T@A+reg*penalty,A.T@target)
        predtr=(A@weight).argmax(-1);predte=(B@weight).argmax(-1)
        outs.append(((predtr==ytr).float().mean().item(),(predte==yte).float().mean().item()))
    return dict(probe_train=sum(z[0] for z in outs)/2,probe_test=sum(z[1] for z in outs)/2)

class FreezeInstrument(mech.InstrumentedEvent):
    @torch.no_grad()
    def step(self,net,x,y,t,probe=False):
        if getattr(self,'freeze',False):
            saved=[(b,[z.clone() for z in b.W[:self.freeze_n]],[z.clone() for z in b.b[:self.freeze_n]]) for b in (net.a,net.b)]
        super().step(net,x,y,t,probe=probe)
        if getattr(self,'freeze',False):
            for br,ws,bs in saved:
                for j in range(self.freeze_n):br.W[j].copy_(ws[j]);br.b[j].copy_(bs[j])

@torch.no_grad()
def run(seed=11,condition='none',freeze_start=-1,epochs=25,lr=.05,save_every=5):
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=ref.data(seed)
    net=ref.Net(Xtr.shape[1],49)
    conditions={'none':(0.,'none'),'input_only':(1.,'shallow_only'),'output_only':(1.,'deep_only'),'full':(1.,'full')}
    alpha,intervention=conditions[condition]
    ins=FreezeInstrument(49,lr,alpha,'current',intervention);ins.seed=seed;ins.freeze_n=24;ins.freeze=False
    checkpoints=set([0,1,3,5,10,15,20,25,epochs]);checkpoints.update(range(0,epochs+1,save_every))
    rows=[];step=0;start=time.perf_counter()
    anchor=torch.arange(0,min(256,len(ytr)))
    for ep in range(epochs+1):
        ins.freeze=(freeze_start>=0 and ep>=freeze_start)
        if ep in checkpoints:
            train=ref.evaluate(net,Xtr,ytr);test=ref.evaluate(net,Xte,yte)
            row=dict(seed=seed,condition=condition,freeze_start=freeze_start,epoch=ep,
               train_accuracy=train['acc'],test_accuracy=test['acc'],train_ce=train['loss'],test_ce=test['loss'],
               final_feature_variance=test['var_last'],final_disagreement=test['align_last'],
               time_sec=time.perf_counter()-start)
            row.update(layer_stats(net,Xtr[anchor],ytr[anchor]))
            for j in (24,37,49):
                probe=ridge_probe(net,Xtr,ytr,Xte,yte,j)
                row.update({f'probe_layer{j}_train':probe['probe_train'],f'probe_layer{j}_test':probe['probe_test']})
            rows.append(row)
        if ep==epochs:break
        indices=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        for a in np.array_split(indices,math.ceil(len(ytr)/32)):
            x,y=Xtr[a],ytr[a]
            ins.capture(net,x,y)
            ins.step(net,x,y,step,probe=False)
            step+=1
        if not all(torch.isfinite(w).all() for br in (net.a,net.b) for w in br.W):
            print('NONFINITE',seed,condition,freeze_start,ep,flush=True)
            break
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]);parser.add_argument('--conditions',nargs='+',default=['none','input_only','output_only','full']);parser.add_argument('--epochs',type=int,default=25);parser.add_argument('--freeze',type=int,default=-1)
    args=parser.parse_args()
    out=ROOT/(f'freeze_from_{args.freeze}.csv' if args.freeze>=0 else 'all_metrics.csv')
    for seed in args.seeds:
        for condition in args.conditions:
            t=time.perf_counter();df=run(seed,condition,args.freeze,args.epochs)
            df.to_csv(out,mode='a',index=False,header=not out.exists())
            print('DONE',seed,condition,'freeze',args.freeze,'accuracy',round(df.iloc[-1].test_accuracy*100,2),'probe49',round(df.iloc[-1].probe_layer49_test*100,2),'probe24',round(df.iloc[-1].probe_layer24_test*100,2),'sec',round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':main()
