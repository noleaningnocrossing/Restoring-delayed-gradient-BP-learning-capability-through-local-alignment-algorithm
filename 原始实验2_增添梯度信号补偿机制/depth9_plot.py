from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).parent
x=pd.read_csv(p/'depth9'/'curves.csv'); main=pd.read_csv(p/'main'/'curves.csv'); exact=pd.read_csv(p/'depth9_exact'/'curves.csv');long=pd.read_csv(p/'depth9_long'/'curves.csv')
fig,ax=plt.subplots(figsize=(9.5,5.3))
for df,m,label in [(x,'bp_task','BP task (120 epochs)'),(x,'local','Local (120 epochs)'),(x,'innovation_comp','Compensated (120 epochs)'),(exact,'innovation_exact','Exact signal, diagnostic (120)'),(long,'innovation_comp','Compensated, longer training (300)')]:
 y=df[(df.method==m)&(df.seed==11)].sort_values('epoch')
 if len(y):
  if df is long: ax.plot(y.epoch,y.test_acc*100,label=label,linewidth=2.5,linestyle='--')
  else: ax.plot(y.epoch,y.test_acc*100,label=label,linewidth=1.8,alpha=.9)
ax.set(xlabel='Epoch',ylabel='Test accuracy (%)',title='9 hidden layers: depth stress test (seed 11)')
ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9)
fig.tight_layout();fig.savefig(p/'depth9_stress.png',dpi=180);plt.close(fig)
# accuracy vs depth four depths, three methods: 9 only two seeds
all_data=pd.concat([pd.read_csv(p/'main'/'final.csv'),pd.read_csv(p/'depth9'/'final.csv')],ignore_index=True)
fig,ax=plt.subplots(figsize=(9.5,5.2))
for m,l in [('bp_task','BP task'),('local','Original local'),('innovation_comp','Compensated innovation')]:
 y=all_data[all_data.method==m].groupby('depth',as_index=False).agg(acc=('test_acc','mean'),sd=('test_acc','std'))
 ax.errorbar(y.depth,y.acc*100,yerr=y.sd.fillna(0)*100,marker='o',capsize=3,linewidth=2,label=l)
ax.set_xticks([3,5,7,9]);ax.set(xlabel='Hidden layers',ylabel='Test accuracy (%)',title='Effect of depth on local learning (120 epochs)');ax.set_ylim(40,100);ax.grid(alpha=.2);ax.legend()
fig.tight_layout();fig.savefig(p/'depth_scaling.png',dpi=180);plt.close(fig)
