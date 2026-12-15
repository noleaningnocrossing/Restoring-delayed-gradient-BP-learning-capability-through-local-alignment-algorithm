#!/usr/bin/env python3
"""Matched-lower-network trajectory intervention.
Two Event learners see identical batches and share EXACT first 24 hidden parameter states
at every forward pass, while upper hidden layers+classifier heads update independently.
The shallow states follow one of the two learners. This tests whether output-side
alignment can improve accuracy independent of improved shallow-layer task gradient.
"""
import copy,math,random,time,argparse
from pathlib import Path
import torch,numpy as np,pandas as pd
import study
ref=study.ref;mech=study.mech
ROOT=Path(__file__).resolve().parent

@torch.no_grad()
def matched(seed,source='none',epochs=25,lr=.05):
    torch.set_num_threads(1)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,Xte,yte=ref.data(seed)
    nets={'none':ref.Net(Xtr.shape[1],49)}
    nets['output_only']=copy.deepcopy(nets['none'])
    engines={tag:mech.InstrumentedEvent(49,lr, 0. if tag=='none' else 1., 'current', 'none' if tag=='none' else 'deep_only') for tag in nets}
    def copy_lower():
        s=nets[source];target=nets['output_only' if source=='none' else 'none']
        for ba,bb in ((s.a,target.a),(s.b,target.b)):
            for j in range(24):bb.W[j].copy_(ba.W[j]);bb.b[j].copy_(ba.b[j])
    rows=[];tick=0;start=time.perf_counter()
    for ep in range(epochs+1):
        if ep in [0,1,3,5,10,15,20,25,epochs]:
            for tag,net in nets.items():
                train=ref.evaluate(net,Xtr,ytr);test=ref.evaluate(net,Xte,yte)
                vals=dict(seed=seed,source=source,model=tag,epoch=ep,train_acc=train['acc'],test_acc=test['acc'],test_ce=test['loss'],train_ce=train['loss'],elapsed=time.perf_counter()-start)
                if ep in (0,5,10,15,20,epochs):
                    for j in (24,49):
                        p=study.ridge_probe(net,Xtr,ytr,Xte,yte,j)
                        vals[f'probe{j}']=p['probe_test']
                rows.append(vals)
        if ep==epochs:break
        for ids in np.array_split(np.random.default_rng(seed*100000+ep).permutation(len(ytr)),math.ceil(len(ytr)/32)):
            x,y=Xtr[ids],ytr[ids]
            for tag in ('none','output_only'):
                ins=engines[tag];net=nets[tag]
                ins.capture(net,x,y);ins.step(net,x,y,tick)
            copy_lower()
            tick+=1
    # Verify identical lower weights at final state
    non_source='output_only' if source=='none' else 'none'
    err=max((u-v).abs().max().item() for p,q in ((nets[source].a,nets[non_source].a),(nets[source].b,nets[non_source].b)) for u,v in zip(p.W[:24]+p.b[:24],q.W[:24]+q.b[:24]))
    assert err==0,err
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--sources',nargs='+',default=['none','output_only']);p.add_argument('--epochs',type=int,default=25)
    a=p.parse_args();out=ROOT/('shared_shallow_seed33.csv' if a.seeds==[33] else 'shared_shallow_results.csv')
    for seed in a.seeds:
        for source in a.sources:
            t=time.perf_counter();df=matched(seed,source,a.epochs)
            df.to_csv(out,index=False,mode='a',header=not out.exists())
            print('DONE MATCHED',seed,source,df[df.epoch==a.epochs][['model','test_acc','probe24','probe49']].to_dict('records'),'sec',round(time.perf_counter()-t,1),flush=True)
