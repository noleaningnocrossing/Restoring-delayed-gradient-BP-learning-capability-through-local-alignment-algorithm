"""One-tick relative parameter change in event-current alpha=0."""
import math,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'reference4'))
from run import Net, Relay, data

def measure(lr,seed=11,epochs=5,depth=49):
 torch.manual_seed(seed);torch.set_num_threads(1)
 Xtr,ytr,_,_=data(seed);net=Net(Xtr.shape[1],depth)
 relay=Relay(depth,mode='current',hop=depth,lr=lr,alpha=0.)
 rows=[];t=0
 for ep in range(epochs):
  inds=np.random.default_rng(seed*100000+ep).permutation(len(ytr))
  for idsnp in np.array_split(inds,math.ceil(len(ytr)/32)):
   ix=torch.from_numpy(idsnp.copy()).long()
   b=[w.clone() for br in [net.a,net.b] for w in br.W]
   relay.step(net,Xtr[ix],ytr[ix],t)
   if t%10==0:
    a=[w for br in [net.a,net.b] for w in br.W]
    rels=[(w-v).norm().item()/(v.norm().item()+1e-20) for v,w in zip(b,a)]
    rows.append({'lr':lr,'epoch':ep,'tick':t,'median_layer_weight_rel_change':np.median(rels),
                 'max_layer_weight_rel_change':max(rels),'global_weight_rel_change':
                     (sum((w-v).square().sum().item() for v,w in zip(b,a)) / (sum(v.square().sum().item() for v in b)+1e-20))**.5})
   t+=1
 return rows
if __name__=='__main__':
 p=Path(__file__).parent
 rows=measure(.02)+measure(.05)
 d=pd.DataFrame(rows);d.to_csv(p/'weight_drift.csv',index=False)
 print(d.groupby('lr')[['median_layer_weight_rel_change','max_layer_weight_rel_change','global_weight_rel_change']].median().to_string())
