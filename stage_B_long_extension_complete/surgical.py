import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,math,csv
import numpy as np,torch
from pathlib import Path
sys.path.insert(0,str((Path(__file__).resolve().parent/'references/stage_B') if (Path(__file__).resolve().parent/'references/stage_B/experiment.py').exists() else '/mnt/data/stage_B_depth_delay'))
import experiment as exp
from pathlib import Path
out=Path('/mnt/data/stage_B_long_extension')
torch.set_num_threads(1)
ck=torch.load(out/'seed11_ep0200.pt',map_location='cpu',weights_only=False)
net=ck['net'];relay=ck['relay'];steps=ck['steps'];Xtr,ytr,Xte,yte=exp.base.data(exp.DATA_SEED)
records=[]
for ep in range(200,301):
  if ep in [200,240,244,245,250,260,280,300]:
   a=exp.base.evaluate(net,Xtr,ytr);b=exp.base.evaluate(net,Xte,yte)
   records.append((ep,b['acc'],a['loss'],max(float(w.abs().max()) for br in (net.a,net.b) for w in br.W)))
  if ep==300:break
  ids=np.random.default_rng((11+54321)*100000+ep).permutation(len(ytr))
  for bn,ixnp in enumerate(np.array_split(ids,math.ceil(len(ytr)/32))):
   ix=torch.from_numpy(ixnp.copy()).long();x=Xtr[ix];y=ytr[ix]
   if ep==244 and bn==30:
    with torch.no_grad():
     aa,bb=net.fwd(x)
     own0=-(aa[1]-bb[1])/aa[1].shape[1];own1=-(aa[2]-bb[2])/aa[2].shape[1]
     loc=(own0+(own1*(1-bb[2].square()))@net.b.W[1])*(1-bb[1].square())
     gloc=loc.T@x/len(y);bloc=loc.mean(0)
     w0=net.b.W[0].clone();b0=net.b.b[0].clone()
    relay.step(net,x,y,steps)
    with torch.no_grad():
     net.b.W[0].copy_(w0-.1*gloc);net.b.b[0].copy_(b0-.1*bloc)
    print('SURGICAL removed single historical task update to branchB layer1 at ep244 batch30',flush=True)
   else:relay.step(net,x,y,steps)
   steps+=1
print('RECORDS (epoch,testacc,trainCE,Wmax)')
for r in records:print(r,flush=True)
with (out/'surgical.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['epoch','test_acc','train_ce','max_weight_abs']);w.writerows(records)
