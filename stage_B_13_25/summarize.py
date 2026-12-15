import os,sys,json,math
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
rows=[];cur=[]
for f in sorted((root/'runs').glob('*.json')):
    try:
        obj=json.loads(f.read_text());rows.append(obj['final']);cur.extend(obj['curves'])
    except Exception as e:print('skipped',f.name,e,file=sys.stderr)
if not rows:raise SystemExit('No runs')
df=pd.DataFrame(rows);cv=pd.DataFrame(cur)
df.to_csv(root/'results.csv',index=False);cv.to_csv(root/'curves.csv',index=False)
summary=df.groupby(['depth','lr','max_delay','alpha'],dropna=False).agg(n=('seed','count'),accuracy=('test_acc','mean'),sd=('test_acc','std'),train_ce=('train_ce','mean'),test_ce=('test_ce','mean'),avg_hidden_delay=('avg_hidden_delay','mean'),runtime=('runtime_sec','mean'),failures=('reason',lambda x:(x!='complete').sum())).reset_index()
summary.to_csv(root/'summary.csv',index=False)
# Join with paired synchronous BP reference
bp=df[df.max_delay==0][['depth','lr','seed','test_acc','test_ce']].rename(columns={'test_acc':'bp_acc','test_ce':'bp_ce'})
pa=df[df.max_delay>0].merge(bp,on=['depth','lr','seed'],validate='many_to_one')
pa['gap_pp']=100*(pa['bp_acc']-pa['test_acc']);pa['within_5pp']=(pa.gap_pp<=5)&(pa.bp_acc>=.85)
pa['bp_success']=pa.bp_acc>=.85
pa['event_success']=pa.test_acc>=.85
pa.to_csv(root/'paired_runs.csv',index=False)
pp=pa.pivot(index=['depth','lr','seed','max_delay'],columns='alpha',values='test_acc').reset_index()
if 0. in pp.columns and 1. in pp.columns:
    pp['align_gain_pp']=(pp[1.]-pp[0.])*100
    pp=pp.merge(bp,on=['depth','lr','seed'])
    pp['failed_noalign']=(pp.bp_acc>=.85)&((pp.bp_acc-pp[0.])>=.15)
    pp['recovered_with_align']=pp.failed_noalign & ((pp.bp_acc-pp[1.])<=.05)
    pp['hurt_gt5pp']=(pp[1.]-pp[0.])<-.05
    pp.to_csv(root/'paired_gains.csv',index=False)
    gain=pp.groupby(['depth','lr','max_delay']).agg(n=('seed','count'),mean_gain_pp=('align_gain_pp','mean'),median_gain_pp=('align_gain_pp','median'),positive_gt5=('align_gain_pp',lambda x:(x>5).sum()),hurt_gt5=('hurt_gt5pp','sum'),eligible_failures=('failed_noalign','sum'),fully_recovered=('recovered_with_align','sum')).reset_index()
    gain.to_csv(root/'gain_summary.csv',index=False)
    print('\nPAIR GAIN\n',gain.to_string(index=False,float_format=lambda x:f'{x:.2f}'))

# Heatmaps of mean accuracies (rows = maximum delay, columns = LR) per architecture and alpha
ds=sorted(df.max_delay.unique());
for H in sorted(df.depth.unique()):
 lrs=sorted(df[df.depth==H].lr.unique())
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained',sharex=True,sharey=True)
 for ax,a in zip(axs,[0.,1.]):
  heat=np.zeros((len(ds),len(lrs)))+np.nan
  for yi,d in enumerate(ds):
   for xi,lr in enumerate(lrs):
    q=summary[(summary.depth==H)&(summary.lr==lr)&(summary.max_delay==d)&(summary.alpha==(a if d>0 else 0.))]
    if not q.empty:heat[yi,xi]=q.iloc[0].accuracy*100
  im=ax.imshow(heat,cmap='viridis',vmin=10,vmax=100,aspect='auto')
  for yi in range(len(ds)):
   for xi in range(len(lrs)):
    if np.isfinite(heat[yi,xi]):ax.text(xi,yi,f'{heat[yi,xi]:.1f}',ha='center',va='center',color='white' if heat[yi,xi]<55 else 'black',fontsize=11)
  ax.set_xticks(range(len(lrs)),[f'{x:g}' for x in lrs]);ax.set_yticks(range(len(ds)),[str(x) for x in ds]);ax.set_xlabel('Learning rate');ax.set_ylabel('Maximum hidden-layer lag (ticks)')
  ax.set_title('No alignment' if a==0 else 'Local alignment $\\alpha=1$')
 fig.colorbar(im,ax=axs,label='Mean test accuracy (%)',shrink=.85)
 fig.suptitle(f'Depth {H}: accuracy vs distributed delay',fontsize=14)
 fig.savefig(root/f'heatmap_depth{H}.png',dpi=170);plt.close(fig)

# Two comparisons: accuracy vs delay per lr & depth
for H in sorted(df.depth.unique()):
 lrs=sorted(df[df.depth==H].lr.unique())
 fig,axs=plt.subplots(1,len(lrs),figsize=(3.65*len(lrs),4),sharey=True,layout='constrained')
 if len(lrs)==1:axs=[axs]
 for ax,lr in zip(axs,lrs):
  zz=summary[(summary.depth==H)&(summary.lr==lr)]
  for a,label in ((0.,'No alignment'),(1.,'Local alignment')):
   vals=[zz[(zz.max_delay==d)&(zz.alpha==(a if d else 0.))] for d in ds]
   y=[v.iloc[0].accuracy*100 if not v.empty else np.nan for v in vals]
   ax.plot(ds,y,marker='o',label=label)
  ax.set_title(f'lr={lr:g}');ax.set_xlabel('Maximum hidden-layer lag (ticks)');ax.set_xticks(ds);ax.set_ylim(0,102);ax.grid(alpha=.25)
 axs[0].set_ylabel('Mean test accuracy (%)');axs[-1].legend(loc='lower left',fontsize=8)
 fig.suptitle(f'Depth {H}: delay robustness',fontsize=14)
 fig.savefig(root/f'delay_curves_depth{H}.png',dpi=170);plt.close(fig)

# Average align gain vs delay per depth and LR
if 0. in pp.columns and 1. in pp.columns:
 for H in sorted(df.depth.unique()):
  fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
  for lr,q in pp[pp.depth==H].groupby('lr'):
   g=q.groupby('max_delay')['align_gain_pp'].agg(['mean','std','count']).reset_index()
   ax.errorbar(g.max_delay,g['mean'],yerr=g['std']/np.sqrt(g['count']),marker='o',capsize=3,label=f'lr={lr:g}')
  ax.axhline(0,color='gray',lw=1);ax.set_xticks([1,2,4]);ax.set_xlabel('Maximum hidden-layer lag (ticks)');ax.set_ylabel('Accuracy gain from alignment (pp)');ax.set_title(f'Depth {H}: paired alpha=1 gain, error bars = SEM');ax.legend();ax.grid(alpha=.2)
  fig.savefig(root/f'align_gains_depth{H}.png',dpi=170);plt.close(fig)
print('\nSUMMARY\n',summary.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
print('Total',len(df),'complete',sum(df.reason=='complete'))
