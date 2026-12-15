from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
e=pd.read_csv(root/'epochs.csv');p=pd.read_csv(root/'probes.csv')
en=pd.read_csv(root/'epochs_norm_match.csv');pn=pd.read_csv(root/'probes_norm_match.csv')
assert len(e[e.epoch==25])==12,(len(e[e.epoch==25]),e[['seed','source','model']].drop_duplicates().to_string(index=False))
assert len(en[en.epoch==25])==6
final=e[e.epoch==25].copy()
w=final.pivot_table(index='seed',columns=['source','model'],values='test_acc')
assert set(w.index)=={11,22,33}
contrasts=[]
for s,row in w.iterrows():
    nn=row['N','N'];na=row['N','A'];an=row['A','N'];aa=row['A','A']
    contrasts.append(dict(seed=s,NN=nn,NA=na,AN=an,AA=aa,
             source_effect_N_head=an-nn,source_effect_A_head=aa-na,
             source_effect_mean=((an+aa)-(nn+na))/2,
             head_effect_N_source=na-nn,head_effect_A_source=aa-an,
             head_effect_mean=((na+aa)-(nn+an))/2))
contrast=pd.DataFrame(contrasts);contrast.to_csv(root/'paired_effects.csv',index=False)
probes=p.groupby(['seed','source'],as_index=False).agg(n_probes=('tick','size'),
          boundary_cos=('d24_cos','median'),shallow_grad_cos=('shallow_gradient_cos','median'),
          boundary_A_norm=('d24_A_norm','median'),boundary_N_norm=('d24_N_norm','median'),
          shallow_A_norm=('shallow_A_norm','median'),shallow_N_norm=('shallow_N_norm','median'),
          A_vs_A_current=('cos_A_to_oracle_A','median'),N_vs_N_current=('cos_N_to_oracle_N','median'))
probes.to_csv(root/'probe_summary.csv',index=False)
with_norm=en[en.epoch==25].pivot_table(index='seed',columns='model',values='test_acc')
norm_effect=[]
for s in (11,22,33):
    for model in ('N','A'):
        raw=w.loc[s,('A',model)];nm=with_norm.loc[s,model]
        norm_effect.append(dict(seed=s,model=model,A_signal_raw=raw,A_signal_normmatched=nm,delta_pp=(nm-raw)*100))
pd.DataFrame(norm_effect).to_csv(root/'norm_matching_effects.csv',index=False)

# plot four-group paired outcomes per seed
plt.rcParams.update({'font.size':10})
fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,(s,row) in zip(axes,w.iterrows()):
    x=np.array([0.,1.]); width=.36
    ax.bar(x-width/2,[row['N','N']*100,row['A','N']*100],width,label='N head',color='#64748b')
    ax.bar(x+width/2,[row['N','A']*100,row['A','A']*100],width,label='A head',color='#218c7d')
    ax.set_xticks(x,['N delta','A delta']);ax.set_title(f'Seed {s}')
    ax.set_ylim(0,100);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    for xx,vals in zip(x,([row['N','N'],row['N','A']],[row['A','N'],row['A','A']])):
        for xpos,v in zip([xx-width/2,xx+width/2],vals):ax.text(xpos,v*100+1.4,f'{v*100:.1f}',ha='center',fontsize=8)
axes[0].set_ylabel('Test accuracy (%)');axes[-1].legend(loc='upper right',fontsize=8)
fig.suptitle('Boundary signal source determines the shared shallow trajectory',fontweight='bold')
fig.tight_layout();fig.savefig(root/'four_cell_accuracies.png',dpi=180);plt.close(fig)

# boundary vs induced shallow param gradient alignment (A source trajectory)
q=probes[probes.source=='A'].sort_values('seed')
fig,ax=plt.subplots(figsize=(7,4.1)); x=np.arange(len(q));width=.33
ax.bar(x-width/2,q.boundary_cos,width,label='Postactivation boundary delta cosine',color='#bd8057')
ax.bar(x+width/2,q.shallow_grad_cos,width,label='Shallow parameter-gradient cosine',color='#218c7d')
ax.set_xticks(x,[f'Seed {s}' for s in q.seed]);ax.set_ylim(0,1)
ax.set_ylabel('Median cosine similarity');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.legend(loc='upper left',fontsize=9);ax.set_title('A vs N: same historical batch, same shallow activations')
fig.tight_layout();fig.savefig(root/'gradient_cosines.png',dpi=180);plt.close(fig)

# norm matching figure
fig,axes=plt.subplots(1,3,figsize=(11.6,3.8),sharey=True)
for ax,s in zip(axes,[11,22,33]):
    x=np.arange(2);r=[w.loc[s,('A',m)]*100 for m in ('N','A')];n=[with_norm.loc[s,m]*100 for m in ('N','A')]
    ax.bar(x-.18,r,.36,label='Raw A delta',color='#218c7d')
    ax.bar(x+.18,n,.36,label='A delta, N-matched norm',color='#c08c4f')
    ax.set_xticks(x,['N head','A head']);ax.set_ylim(0,102);ax.set_title(f'Seed {s}')
    ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
    for xx,yy1,yy2 in zip(x,r,n):
        ax.text(xx-.18,yy1+1.8,f'{yy1:.1f}',ha='center',fontsize=8)
        ax.text(xx+.18,yy2+1.8,f'{yy2:.1f}',ha='center',fontsize=8)
axes[0].set_ylabel('Test accuracy (%)');axes[-1].legend(loc='upper left',fontsize=7.5)
fig.suptitle('Changing packet magnitude without changing A-direction',fontweight='bold')
fig.tight_layout();fig.savefig(root/'norm_matching.png',dpi=180);plt.close(fig)

# learning curve selected N head in each row
fig,axes=plt.subplots(1,3,figsize=(12.2,3.8),sharey=True)
for ax,s in zip(axes,[11,22,33]):
    for source,color,label in [('N','#64748b','N-sourced delta'),('A','#218c7d','A-sourced delta')]:
        z=e[(e.seed==s)&(e.source==source)&(e.model=='N')].sort_values('epoch')
        ax.plot(z.epoch,z.test_acc*100,marker='o',markersize=3,linewidth=1.8,color=color,label=label)
    z=en[(en.seed==s)&(en.model=='N')].sort_values('epoch')
    ax.plot(z.epoch,z.test_acc*100,marker='s',markersize=2.8,linewidth=1.7,color='#c08c4f',label='A delta; N-matched norm')
    ax.set_ylim(0,102);ax.set_xlim(0,25);ax.set_title(f'Seed {s}');ax.set_xlabel('Epoch')
    ax.grid(alpha=.2)
axes[0].set_ylabel('N-head test accuracy (%)');axes[-1].legend(loc='lower right',fontsize=7.5)
fig.suptitle('Supervision signal intervention changes training trajectories',fontweight='bold')
fig.tight_layout();fig.savefig(root/'learning_curves.png',dpi=180);plt.close(fig)

print('PAIRED')
print(contrast.round(4).to_string(index=False))
print('SUMMARY source effect pp',contrast.source_effect_mean.mean()*100,'head mean pp',contrast.head_effect_mean.mean()*100)
print('PROBE')
print(probes.round(3).to_string(index=False))
print('NORM')
print(pd.DataFrame(norm_effect).round(4).to_string(index=False))
