import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
O=Path('/mnt/data/stage_A_generalization')
exec((O/'analyze.py').read_text().split('if len(df):')[0])
if len(log):
 log=log.drop_duplicates(['seed','lr','method','alpha','epoch'],keep='last')
 if len(raw):
  raw['source']='full_csv';raw=raw.drop_duplicates(['seed','lr','method','alpha','epoch'],keep='last')
  keys=['seed','lr','method','alpha','epoch']
  log=log[~pd.MultiIndex.from_frame(log[keys]).isin(pd.MultiIndex.from_frame(raw[keys]))]
  d=pd.concat([raw,log],ignore_index=True)
 else:d=log
else:d=raw
d.to_csv(O/'verified_results.csv',index=False)
s25=d[d.epoch==25].copy();p=s25.pivot(index=['seed','lr'],columns=['method','alpha'],values='test_acc')
seeds=[11,22,33,101,102]
methods=[('bp',0.),('event',0.),('event',.3),('event',1.)]
ls=sorted(s25.lr.unique())
means=[]
for lr in ls:
 for meth,al in methods:
  z=s25[(s25.lr==lr)&(s25.method==meth)&(s25.alpha==al)]
  means.append(dict(lr=lr,method=meth,alpha=al,n=len(z),acc_mean=z.test_acc.mean(),acc_std=z.test_acc.std()))
summary=pd.DataFrame(means);summary.to_csv(O/'summary.csv',index=False)
# paired deltas all seeds at .05
q=p.xs(.05,level='lr')
fig,ax=plt.subplots(figsize=(9.5,5.6))
for label,key in [('Event α=0.3',('event',.3)),('Event α=1',('event',1.))]:
 delta=100*(q[key]-q[('event',0.)]);ax.scatter(range(len(delta)),delta,label=label,alpha=.85,s=32)
ax.axhline(0,linestyle='--',linewidth=1);ax.set_xticks(range(len(q.index)),[str(s) for s in q.index],rotation=45)
ax.set_ylabel('Paired test accuracy gain (percentage points)');ax.set_xlabel('Seed');ax.set_title('Local alignment gains at LR 0.05 (20 matched seeds)');ax.legend();fig.tight_layout();fig.savefig(O/'paired_gains_20seeds.png',dpi=180);plt.close(fig)
# low n matched subset for full LR scan
fig,ax=plt.subplots(figsize=(8.5,5.3))
for key,label in [(('bp',0.),'Standard BP'),(('event',0.),'Event α=0'),(('event',.3),'Event α=0.3'),(('event',1.),'Event α=1')]:
 v=[100*p.loc[(seeds,lr),key].mean() for lr in ls]
 ax.plot([str(x) for x in ls],v,marker='o',label=label)
ax.set_ylim(0,100);ax.set_ylabel('Mean test accuracy (%)');ax.set_xlabel('Learning rate');ax.set_title('Learning-rate sweep (same five paired seeds per LR)');ax.legend();fig.tight_layout();fig.savefig(O/'learning_rate_five_matched.png',dpi=180);plt.close(fig)
# phase map: bp convergent and event failure
fig,ax=plt.subplots(figsize=(10,4.7))
mat=[];rows=[]
for lr in ls:
 z=p.xs(lr,level='lr')
 if lr==.05:z=z.loc[seeds]
 z=z[[('bp',0.),('event',0.),('event',.3),('event',1.)]].dropna()
 eligible=(z[('bp',0.)]>=.85)&((z[('bp',0.)]-z[('event',0.)])>=.15)
 rows.append((lr,len(z),int(eligible.sum())))
 mat.append([float((z[k]>=.85).mean()) for k in [('bp',0.),('event',0.),('event',.3),('event',1.)]])
img=ax.imshow(np.array(mat),vmin=0,vmax=1,aspect='auto',cmap='viridis')
ax.set_yticks(range(len(ls)),[str(x) for x in ls]);ax.set_xticks(range(4),['BP','Event α=0','Event α=0.3','Event α=1'])
for i,row in enumerate(mat):
 for j,v in enumerate(row):ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v<.52 else 'black',fontweight='bold')
ax.set_title('Success fraction (accuracy ≥85%; common five seeds)');ax.set_ylabel('Learning rate');fig.colorbar(img,ax=ax,label='Fraction');fig.tight_layout();fig.savefig(O/'success_rate_heatmap.png',dpi=180);plt.close(fig)
# full seed summary + 95% bootstrap
z=p.xs(.05,level='lr');rng=np.random.default_rng(20261201)
bootstrap=[]
for a in [.3,1.]:
 v=z[('event',a)]-z[('event',0.)]
 draws=np.array([rng.choice(v.values,len(v),replace=True).mean() for _ in range(10000)])
 boot=tuple(np.quantile(draws,[.025,.975]))
 bootstrap.append(dict(alpha=a,mean_gain_pp=100*v.mean(),lower95_pp=100*boot[0],upper95_pp=100*boot[1],n=20,
                      gain_gt5=int((v>.05).sum()),harm_gt5=int((v<-.05).sum())))
pd.DataFrame(bootstrap).to_csv(O/'paired_bootstrap.csv',index=False)
long=d[d.epoch==60].copy()
if len(long):long.to_csv(O/'long60_summary.csv',index=False)
print('rows',len(d),'25epochs',len(s25),'60epochs',len(long));print(summary.to_string(index=False));print(pd.DataFrame(bootstrap).to_string(index=False))
