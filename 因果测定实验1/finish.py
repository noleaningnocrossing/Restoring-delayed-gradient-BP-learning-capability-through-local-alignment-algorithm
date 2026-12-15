from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
P=pd.read_csv(R/'staleness_probes.csv')
rows=[]
for (seed,condition),g in P.groupby(['seed','condition']):
    for layer in ['shallow_0_7','middle_8_23','middle_24_39','deep_40_48']:
        c=g[layer+'_cos_hist_oracle'];normH=g[layer+'_norm_hist'];normO=g[layer+'_norm_oracle']
        err=np.sqrt(np.maximum(normH**2+normO**2-2*normH*normO*c,0))/normO
        rows.append(dict(seed=seed,condition=condition,group=layer,n=len(g),median_cos=c.median(),median_relative_error=np.median(err),mean_cos=c.mean(),mean_relative_error=err.mean(),median_norm_ratio=np.median(normH/normO)))
D=pd.DataFrame(rows);D.to_csv(R/'staleness_summary.csv',index=False)
cond=['none','deep_only'];labels=['No alignment','Output-only alignment'];groups=['shallow_0_7','middle_8_23','middle_24_39','deep_40_48'];short=['Layers 0–7','Layers 8–23','Layers 24–39','Layers 40–48']
fig,axs=plt.subplots(1,2,figsize=(12,4.3));x=np.arange(len(groups));width=.35
for k,c in enumerate(cond):
  vals=[D[(D.condition==c)&(D.group==g)].median_cos.mean() for g in groups]
  errs=[D[(D.condition==c)&(D.group==g)].median_relative_error.mean() for g in groups]
  axs[0].bar(x+(k-.5)*width,vals,width,label=labels[k]);axs[1].bar(x+(k-.5)*width,errs,width,label=labels[k])
axs[0].set_title('Delayed vs current true task gradient');axs[0].set_ylabel('Median cosine (mean of seeds)');axs[1].set_title('Relative error of historical gradients');axs[1].set_ylabel('Median relative error (mean of seeds)')
for a in axs:
 a.set_xticks(x,short);a.grid(axis='y',alpha=.2);a.legend(fontsize=8)
fig.tight_layout();fig.savefig(R/'gradient_staleness.png',dpi=180);plt.close(fig)
print(D.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
