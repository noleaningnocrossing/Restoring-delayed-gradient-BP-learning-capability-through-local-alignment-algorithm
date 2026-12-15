"""Ablation of fixed per-hop delta delay, with historical activations kept matched."""
import argparse, time, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run import Net, DelayedRelay, data, eval_net

def trial(seed,depth=9,epochs=120,hop=1,batch_size=32,lr=.05,alpha=1.,snapshot=False):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    X,y,Xt,yt=data(seed);net=Net(X.shape[1],depth)
    relay=DelayedRelay(depth,snapshot=snapshot)
    future={}
    records=[];t=0
    for ep in range(epochs+1):
        if ep in [0,1,2,5,10,20,40,60,80,100,120]:
            tr=eval_net(net,X,y);te=eval_net(net,Xt,yt)
            records.append(dict(seed=seed,depth=depth,hop=hop,snapshot=snapshot,epoch=ep,test_acc=te['acc'],train_acc=tr['acc'],test_loss=te['loss'],var_last=tr['var_last']))
        if ep==epochs:break
        inds=np.random.default_rng(seed*100000+ep).permutation(len(X))
        for idsnp in np.array_split(inds,int(np.ceil(len(X)/batch_size))):
            ix=torch.as_tensor(idsnp,dtype=torch.long)
            relay.incoming=future.pop(t,[None]*depth)
            relay.step(net,X[ix],y[ix],t,lr,alpha)
            assert (t+hop) not in future
            future[t+hop]=relay.incoming
            relay.incoming=[None]*depth
            t+=1
    last=records[-1]
    last['max_contexts']=relay.max_history
    last['mean_delay_first']=relay.delay_sum[0]/max(1,relay.delivered[0]);last['mean_delay_last']=relay.delay_sum[-1]/max(1,relay.delivered[-1])
    return records,last

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--depth',type=int,default=9)
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22])
    ap.add_argument('--hops',type=int,nargs='+',default=[1,2,4,8])
    ap.add_argument('--epochs',type=int,default=120)
    ap.add_argument('--snapshot',action='store_true')
    ap.add_argument('--outdir',default='/mnt/data/local_learning_experiment3/hops')
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    curves=[];final=[];start=time.perf_counter()
    for seed in args.seeds:
        for hop in args.hops:
            c,f=trial(seed,args.depth,args.epochs,hop,snapshot=args.snapshot)
            curves+=c;final.append(f)
            print(f'seed={seed} hop={hop} acc={f["test_acc"]:.4f} first_delta_delay={f["mean_delay_first"]:.1f} contexts={f["max_contexts"]} elapsed={time.perf_counter()-start:.1f}',flush=True)
            pd.DataFrame(curves).to_csv(out/'curves.csv',index=False)
            pd.DataFrame(final).to_csv(out/'final.csv',index=False)

if __name__=='__main__':main()
