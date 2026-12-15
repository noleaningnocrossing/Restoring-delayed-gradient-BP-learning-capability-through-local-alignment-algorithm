"""Validate FIFO timing and exact task delta recovery with stationary weights."""
import json
import numpy as np
import torch
from run import Net, DelayedRelay, data, logit_delta

def main():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    X,y,_,_=data(11)
    H=7;net=Net(X.shape[1],H)
    B=19
    xa=X[:B]; ya=y[:B]
    aa,bb=net.fwd(xa)
    expect={}
    for branch,acts,tag in [(net.a,aa,'a'),(net.b,bb,'b')]:
        d=logit_delta(acts[-1],ya)
        expect[(tag,H)]=d.clone()
        for j in reversed(range(H)):
            d=(d@branch.W[j+1])*(1-acts[j+1].square())
            expect[(tag,j)]=d.clone()
    relay=DelayedRelay(H,snapshot=False)
    observations=[]
    for t in range(H+1):
        if t>0:
            j=H-t
            packet=relay.incoming[j]
            assert packet is not None and packet[0]==0,(j,packet)
            _,da,db=packet
            observations.append(dict(time=t,stage=j,old_batch=packet[0],
                max_abs_error_A=float((da-expect[('a',j+1)]).abs().max()),
                max_abs_error_B=float((db-expect[('b',j+1)]).abs().max())))
        s=t*B; xb=X[s:s+B]; yb=y[s:s+B]
        relay.step(net,xb,yb,t,lr=0,alpha=1.)
    assert relay.delivered==list(range(1,H+1)),relay.delivered
    assert max(max(o['max_abs_error_A'],o['max_abs_error_B']) for o in observations)<2e-6
    summary=dict(depth=H,observations=observations,max_error=max(max(o['max_abs_error_A'],o['max_abs_error_B']) for o in observations),
                 delivered=relay.delivered,mean_delay=[a/b if b else None for a,b in zip(relay.delay_sum,relay.delivered)])
    from pathlib import Path
    with open(Path(__file__).parent/'audit.json','w') as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
