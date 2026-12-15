import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,math,json
import torch,numpy as np
from pathlib import Path
sys.path.insert(0,str((Path(__file__).resolve().parent/'references/stage_B') if (Path(__file__).resolve().parent/'references/stage_B/experiment.py').exists() else '/mnt/data/stage_B_depth_delay'))
import experiment as exp
from pathlib import Path
out=Path('/mnt/data/stage_B_long_extension')
torch.set_num_threads(1)
ck=torch.load(out/'seed11_ep0200.pt',map_location='cpu',weights_only=False)
net=ck['net']; relay=ck['relay'];steps=ck['steps'];Xtr,ytr,Xte,yte=exp.base.data(exp.DATA_SEED)

@torch.no_grad()
def details(x,y,t):
 H=net.depth; aa,bb=net.fwd(x)
 ownA=[(aa[j+1]-bb[j+1])/aa[j+1].shape[1] for j in range(H)]
 ownB=[-o for o in ownA]
 locB0=(ownB[0]+(ownB[1]*(1-bb[2].square()))@net.b.W[1])*(1-bb[1].square())
 g_loc=locB0.T@bb[0]/len(x)
 output=[]
 for due,s,start,dnextA,dnextB in relay.packets:
  if due>t:continue
  j=start
  while j>=0:
   inA,hA,inB,hB,*snap=relay.hist[j][s]
   dA=(dnextA@net.a.W[j+1])*(1-hA.square());dB=(dnextB@net.b.W[j+1])*(1-hB.square())
   if j==0:
    gtask=dB.T@inB/len(dB)
    orig_ep=s//43;orig_batch=s%43
    indexes=np.random.default_rng((11+54321)*100000+orig_ep).permutation(len(ytr))
    ix=np.array_split(indexes,math.ceil(len(ytr)/32))[orig_batch]
    bx=Xtr[torch.from_numpy(ix.copy()).long()];by=ytr[torch.from_numpy(ix.copy()).long()]
    _,histB=net.fwd(bx)
    cur=exp.base.output_delta(histB[-1],by)
    for k in range(H-1,-1,-1):cur=(cur@net.b.W[k+1])*(1-histB[k+1].square())
    true_g=cur.T@bx/len(by)
    def norm(z):return float(z.norm())
    def cos(a,b):return float((a*b).sum()/(a.norm()*b.norm()+1e-16))
    output.append(dict(epoch=244,batch=t-244*43,packet_sample_tick=s,packet_lag=t-s,packet_original_epoch=orig_ep,packet_original_batch=orig_batch,
      alpha_local_gmax=float(g_loc.abs().max()),alpha_local_gnorm=norm(g_loc),
      historic_task_gmax=float(gtask.abs().max()),historic_task_gnorm=norm(gtask),
      current_exact_same_batch_gmax=float(true_g.abs().max()),current_exact_same_batch_gnorm=norm(true_g),
      hist_vs_current_cos=cos(gtask,true_g),hist_vs_current_relative_err=norm(gtask-true_g)/(norm(true_g)+1e-16),
      task_vs_align_cos=cos(gtask,g_loc),max_lr_task=float(.1*gtask.abs().max()),max_lr_align=float(.1*g_loc.abs().max()),
      task_delta_hidden_max=float(dB.abs().max()),task_delta_hidden_norm=norm(dB)))
   dnextA,dnextB=dA,dB
   if relay.defers(j):break
   j-=1
 return output

for ep in range(200,245):
 ids=np.random.default_rng((11+54321)*100000+ep).permutation(len(ytr))
 for bn,ixnp in enumerate(np.array_split(ids,math.ceil(len(ytr)/32))):
  ix=torch.from_numpy(ixnp.copy()).long();x=Xtr[ix];y=ytr[ix]
  if ep==244 and bn in (28,29,30,31):
   print('PROBE',ep,bn,json.dumps(details(x,y,steps),indent=1),flush=True)
  relay.step(net,x,y,steps);steps+=1
print('DONE',flush=True)
