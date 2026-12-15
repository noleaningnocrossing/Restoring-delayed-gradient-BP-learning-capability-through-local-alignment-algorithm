import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,csv,math
import torch,numpy as np
from pathlib import Path
sys.path.insert(0,str((Path(__file__).resolve().parent/'references/stage_B') if (Path(__file__).resolve().parent/'references/stage_B/experiment.py').exists() else '/mnt/data/stage_B_depth_delay'))
import experiment as exp
from pathlib import Path
out=Path('/mnt/data/stage_B_long_extension')
torch.set_num_threads(1)
ck=torch.load(out/'seed11_ep0200.pt',map_location='cpu',weights_only=False)
net=ck['net'];relay=ck['relay'];steps=ck['steps']
Xtr,ytr,Xte,yte=exp.base.data(exp.DATA_SEED)
rows=[]
for ep in range(200,246):
  tr=exp.base.evaluate(net,Xtr,ytr)
  if ep in (240,243,244,245):print('EP',ep,'train loss',tr['loss'],'acc',tr['acc'],'Wmax',max(w.abs().max().item() for br in (net.a,net.b) for w in br.W),flush=True)
  if ep==245:break
  ids=np.random.default_rng((11+54321)*100000+ep).permutation(len(ytr))
  for batchno,ixnp in enumerate(np.array_split(ids,math.ceil(len(ytr)/32))):
    ix=torch.from_numpy(ixnp.copy()).long()
    if ep>=243:
      prev=[[p.clone() for p in (br.W+br.b)] for br in (net.a,net.b)]
      prevmax=max(float(w.abs().max()) for br in (net.a,net.b) for w in br.W)
      ce_before=exp.base.evaluate(net,Xtr[ix],ytr[ix])['loss']
    relay.step(net,Xtr[ix],ytr[ix],steps);steps+=1
    if ep>=243:
      ds=[]
      for branchid,br in enumerate((net.a,net.b)):
        for j,p in enumerate(br.W+br.b):
          before=prev[branchid][j]
          ds.append((float((p-before).abs().max()),branchid,j,'W' if j<len(br.W) else 'b'))
      ds.sort(reverse=True)
      row={'epoch':ep,'batch':batchno,'tick':steps,'max_step':ds[0][0], 'branch':ds[0][1],'layer':ds[0][2], 'type':ds[0][3], 'Wmax_before':prevmax, 'Wmax_after':max(float(w.abs().max()) for br in (net.a,net.b) for w in br.W),'batchCE_before':ce_before,'batchCE_after':exp.base.evaluate(net,Xtr[ix],ytr[ix])['loss']}
      rows.append(row)
      if ds[0][0]>0.5 or row['Wmax_after']>10:
        print('OUTLIER',row,'TOP3',ds[:3],flush=True)
with (out/'spike_steps.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('FINISHED DIAG rows',len(rows),flush=True)
