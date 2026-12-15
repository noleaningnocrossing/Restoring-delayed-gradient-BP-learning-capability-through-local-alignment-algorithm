import re, pandas as pd, numpy as np
from pathlib import Path
O=Path('/mnt/data/stage_A_generalization')
pat=re.compile(r'\d+/\d+ seed=(\d+) lr=([\d.]+) (\w+) a=([\d.]+) acc=([\d.]+) ep=(\d+) reason=(\w+)')
recs=[]
for fp in [O/'run_core.log',O/'run_lr.log',O/'run_long.log']:
 if fp.exists():
  for line in fp.read_text().splitlines():
   m=pat.search(line)
   if m:
    s,lr,meth,a,acc,ep,status=m.groups()
    recs.append(dict(seed=int(s),lr=float(lr),method=meth,alpha=float(a),test_acc=float(acc),epoch=int(ep),reason=status,source='log_rounded'))
log=pd.DataFrame(recs)
raw=pd.read_csv(O/'results.csv') if (O/'results.csv').exists() else pd.DataFrame()
if not log.empty:
 log=log.drop_duplicates(['seed','lr','method','alpha','epoch'],keep='last')
 if not raw.empty:
  raw['source']='full_csv'
  keys=['seed','lr','method','alpha','epoch']
  raw=raw.drop_duplicates(keys,keep='last')
  log=log[~pd.MultiIndex.from_frame(log[keys]).isin(pd.MultiIndex.from_frame(raw[keys]))]
  df=pd.concat([raw,log],ignore_index=True)
 else:df=log
else:df=raw
if len(df):
 df.to_csv(O/'verified_results.csv',index=False)
 for lr,d in df.groupby('lr'):
  pivot=d.pivot_table(index='seed',columns=['method','alpha'],values='test_acc')
  print('\nLR=',lr,'nseed=',len(pivot),'columns=',list(pivot.columns))
  print((pivot.mean()*100).round(1))
  keybp=('bp',0.); key0=('event',0.);key1=('event',1.);key03=('event',.3)
  if set([keybp,key0,key1,key03]).issubset(pivot.columns):
   x=pivot[[keybp,key0,key03,key1]].dropna()
   print('full pair n=',len(x))
   if len(x):
    bp,ev0,ev03,ev1=[x[k] for k in [keybp,key0,key03,key1]]
    eligible=(bp>=.85)&((bp-ev0)>=.15)
    for name,ev in [('alpha03',ev03),('alpha1',ev1)]:
     print(name,'gain pp',round((ev-ev0).mean()*100,2),'any harm',int((ev<ev0).sum()),'harm>5pp',int(((ev-ev0)<-.05).sum()),'rescue n',int((eligible & ((bp-ev)<=.05)).sum()),'eligible',int(eligible.sum()), 'median gain pp',round((ev-ev0).median()*100,1))
    print('bp>=85',int((bp>=.85).sum()),'event0>=85',int((ev0>=.85).sum()))
