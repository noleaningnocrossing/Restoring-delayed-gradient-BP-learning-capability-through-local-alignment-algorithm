#!/usr/bin/env python3
"""Stage-B deterministic replay to extended epochs. No original weights available."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys, math, time, random, argparse, csv
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str((Path(__file__).resolve().parent/'references/stage_B') if (Path(__file__).resolve().parent/'references/stage_B/experiment.py').exists() else '/mnt/data/stage_B_depth_delay'))
import experiment as old
base=old.base
OUT=Path(__file__).resolve().parent
@torch.no_grad()
def diag(net,Xte,yte):
 a,b=net.fwd(Xte)
 d={}
 for nm,act in [('a',a),('b',b)]:
  d[nm+'_test_acc']=float((act[-1].argmax(-1)==yte).float().mean())
  d[nm+'_test_ce']=float(torch.nn.functional.cross_entropy(act[-1],yte))
 d['test_disagreement']=float((a[-1].argmax(-1)!=b[-1].argmax(-1)).float().mean())
 for j in [5,12,20,24]:
  d[f'layer{j+1}_tanh_derivative']=sum(float((1-x[j+1].square()).mean()) for x in (a,b))/2
  d[f'layer{j+1}_var']=sum(float(x[j+1].var(0,unbiased=False).mean()) for x in (a,b))/2
 ww=[w for br in (net.a,net.b) for w in br.W]
 d['weights_l2']=float(torch.sqrt(sum(w.square().sum() for w in ww)))
 d['max_weight_abs']=float(max(w.abs().max() for w in ww))
 d['output_weights_l2']=float(torch.sqrt(sum(br.W[-1].square().sum() for br in (net.a,net.b))))
 return d

def run(seed,end_epoch=600):
 torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 Xtr,ytr,Xte,yte=base.data(old.DATA_SEED);net=base.Net(Xtr.shape[1],25);relay=old.UniformRelay(25,.10,1.,4)
 orig={int(r['epoch']):r for r in csv.DictReader(open('/mnt/data/stage_B_depth_delay/long60_curves.csv')) if int(r['seed'])==seed and float(r['alpha'])==1. and int(r['max_delay'])==4}
 rows=[];steps=0;tic=time.time()
 for ep in range(end_epoch+1):
  tr=base.evaluate(net,Xtr,ytr);te=base.evaluate(net,Xte,yte)
  row=dict(seed=seed,epoch=ep,steps=steps,train_acc=tr['acc'],test_acc=te['acc'],train_ce=tr['loss'],test_ce=te['loss'],align_last=tr['align_last'],var_last=tr['var_last'])
  if ep%5==0 or ep in (25,60):row.update(diag(net,Xte,yte))
  rows.append(row)
  if ep in orig:
   err=max(abs(float(row[k])-float(orig[ep][k])) for k in ('test_acc','test_ce','train_acc','train_ce','align_last','var_last'))
   if err>2e-5:print('REPLAY MISMATCH',seed,ep,err,flush=True)
   elif ep in (25,60):print('REPLAY OK',seed,ep,'acc',row['test_acc'],'CE',row['train_ce'],flush=True)
  if ep%10==0:
   recent=rows[max(ep-19,0):]
   print(f'seed={seed} ep={ep}/{end_epoch} acc={row["test_acc"]:.3f} trainCE={row["train_ce"]:.3f} acc20={np.mean([r["test_acc"] for r in recent]):.3f} best={max(r["test_acc"] for r in rows):.3f} sec={time.time()-tic:.0f}',flush=True)
   fn=OUT/f'seed{seed}_curve.csv';tmp=fn.with_suffix('.tmp')
   with tmp.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
   tmp.replace(fn)
  if ep>0 and (ep%50==0 or ep==end_epoch):
   p=OUT/f'seed{seed}_ep{ep:04d}.pt';tmp=p.with_suffix('.tmp')
   torch.save({'epoch':ep,'steps':steps,'net':net,'relay':relay,'seed':seed,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),'python_rng':random.getstate()},tmp);tmp.replace(p)
  if ep==end_epoch:break
  indices=np.random.default_rng((seed+54321)*100000+ep).permutation(len(ytr))
  for indexset in np.array_split(indices,math.ceil(len(ytr)/32)):
   ix=torch.from_numpy(indexset.copy()).long();relay.step(net,Xtr[ix],ytr[ix],steps);steps+=1
 print('FINISHED',seed,rows[-1]['test_acc'],'best',max(r['test_acc'] for r in rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=600);a=p.parse_args();run(a.seed,a.epochs)
