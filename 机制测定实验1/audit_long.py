import sys,math,random,torch,numpy as np,pandas as pd
sys.path.insert(0,'/mnt/data/local_learning_mechanism')
import mechanism as mm
import run as ref

def run(seed,alpha,steps=240,lr=.05,H=49):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr,ytr,_,_=ref.data(seed);n=ref.Net(Xtr.shape[1],H)
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    Xtr2,ytr2,_,_=ref.data(seed);m=ref.Net(Xtr2.shape[1],H)
    rr=ref.Relay(H,'current',H,lr,alpha)
    ii=mm.InstrumentedEvent(H,lr,alpha,'current','full' if alpha else 'none')
    log=[]
    for t in range(steps):
        ep=t//math.ceil(len(ytr)/32)
        idsall=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
        indices=np.array_split(idsall,math.ceil(len(ytr)/32))[t%math.ceil(len(ytr)/32)]
        x=Xtr[torch.tensor(indices.copy())];y=ytr[torch.tensor(indices.copy())]
        ii.capture(m,x,y)
        ii.step(m,x,y,t)
        rr.step(n,x,y,t)
        vals=[(a-b).abs().max().item() for br1,br2 in ((n.a,m.a),(n.b,m.b)) for a,b in zip(br1.W+br1.b,br2.W+br2.b)]
        err=max(vals)
        if t in [0,1,2,5,10,20,40,80,120,160,200,239] or err>1e-4 and not log:
            print('seed',seed,'alpha',alpha,'t',t,'max parameter err',err,'norm',float(sum(w.norm().item() for w in n.a.W)),flush=True)
        if t%10==0: log.append({'seed':seed,'alpha':alpha,'t':t,'max_param_err':err})
    return log
if __name__=='__main__':
 torch.set_num_threads(1)
 res=[]
 for a in [0.,1.]:res+=run(33,a)
 pd.DataFrame(res).to_csv('/mnt/data/local_learning_mechanism/audit_long.csv',index=False)
