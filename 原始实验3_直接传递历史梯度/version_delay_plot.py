from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
current=pd.concat([pd.read_csv(root/'hops/final.csv'),pd.read_csv(root/'hops_long/final.csv')],ignore_index=True)
snapshot=pd.read_csv(root/'hops_snapshot/final.csv')
version=pd.read_csv(root/'version/final.csv')
s0=version[version.method=='delay_snapshot'][['seed','test_acc','var_last']].copy();s0['hop']=1
snap=pd.concat([s0,snapshot[['seed','hop','test_acc','var_last']]],ignore_index=True)
current['variant']='Use current weights';snap['variant']='Historical weight snapshots'
full=pd.concat([current[['seed','hop','test_acc','var_last','variant']],snap[['seed','hop','test_acc','var_last','variant']]],ignore_index=True)
full.to_csv(root/'version_delay_all.csv',index=False)
summary=full.groupby(['hop','variant']).agg(mean=('test_acc','mean'),sd=('test_acc','std'),n=('test_acc','count'),var=('var_last','mean')).reset_index()
summary.to_csv(root/'version_delay_summary.csv',index=False)
fig,ax=plt.subplots(figsize=(9.3,5.4))
for var,name in [('Use current weights','Current adjacent weights'),('Historical weight snapshots','Original forward-time weight snapshots')]:
    d=summary[summary.variant==var].sort_values('hop')
    ax.errorbar(d.hop,d['mean']*100,yerr=d.sd*100,label=name,marker='o',linewidth=2,capsize=3)
ax.set(xlabel='Per-layer waiting time (mini-batch steps)',ylabel='Test accuracy (%)',title='9 hidden layers: parameter version explains long-delay degradation')
ax.set_xticks([1,2,4,8,16,32]);ax.set_ylim(10,103);ax.grid(alpha=.2);ax.legend(loc='lower left',fontsize=9);fig.tight_layout()
fig.savefig(root/'delay_weight_version.png',dpi=180);plt.close(fig)
print(summary.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
