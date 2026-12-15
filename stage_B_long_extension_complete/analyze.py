from pathlib import Path
import re,json,csv,zipfile
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('/mnt/data/stage_B_long_extension')
D={s:pd.read_csv(P/f'seed{s}_curve.csv') for s in (11,102)}
summary=[]
for s,d in D.items():
 for e in [25,60,100,120,150,200,240,245,300,400,500,600]:
  x=d[d.epoch==e].iloc[0];summary.append({'seed':s,'epoch':e,'test_acc':x.test_acc,'train_acc':x.train_acc,'train_ce':x.train_ce,'test_ce':x.test_ce,'align_last':x.align_last,'max_weight_abs':x.max_weight_abs})
 for a,b in [(150,239),(300,399),(501,600)]:
  q=d[d.epoch.between(a,b)]
  summary.append({'seed':s,'epoch':f'{a}-{b}','test_acc':q.test_acc.mean(),'train_acc':q.train_acc.mean(),'train_ce':q.train_ce.mean(),'test_ce':q.test_ce.mean(),'align_last':q.align_last.mean(),'max_weight_abs':np.nan})
pd.DataFrame(summary).to_csv(P/'long_summary.csv',index=False)
# plot accuracy
plt.figure(figsize=(10.5,5.5))
for s,d in D.items():plt.plot(d.epoch,100*d.test_acc,label=f'Seed {s}',linewidth=1.15)
plt.axvline(60,linestyle='--',linewidth=1,label='original 60-epoch endpoint')
plt.axvline(245,linestyle=':',linewidth=1,label='Seed 11 large update (epoch 245)')
plt.xlabel('Training epoch');plt.ylabel('Test accuracy (%)');plt.ylim(0,101);plt.xlim(0,600);plt.title('25-layer Event + local alignment, LR 0.10, max lag 4');plt.legend();plt.grid(alpha=.25);plt.tight_layout();plt.savefig(P/'extended_accuracy.png',dpi=170);plt.close()
plt.figure(figsize=(10.5,5.5))
for s,d in D.items():plt.semilogy(d.epoch,d.train_ce,label=f'Seed {s}',linewidth=1.15)
plt.axvline(60,linestyle='--',linewidth=1);plt.axvline(245,linestyle=':',linewidth=1)
plt.xlabel('Training epoch');plt.ylabel('Train cross-entropy (log scale)');plt.xlim(0,600);plt.title('Supervised training loss over 600 epochs');plt.legend();plt.grid(alpha=.25);plt.tight_layout();plt.savefig(P/'extended_train_ce.png',dpi=170);plt.close()
plt.figure(figsize=(10.5,5.5))
for s,d in D.items():plt.plot(d.epoch,100*d.test_acc,label=f'Seed {s}',linewidth=1.2)
plt.axvline(245,linestyle='--',linewidth=1)
plt.xlabel('Training epoch');plt.ylabel('Test accuracy (%)');plt.xlim(215,270);plt.ylim(0,101);plt.title('The discrete catastrophic step in Seed 11');plt.legend();plt.grid(alpha=.25);plt.tight_layout();plt.savefig(P/'catastrophic_event_zoom.png',dpi=170);plt.close()
log=(P/'decomposed.log').read_text()
rows=[]
for bn,raw in re.findall(r'PROBE 244 (\d+) \[\s*(\{[\s\S]*?\})\s*\]',log):
 row=json.loads(raw);row['batch']=int(bn);rows.append(row)
if rows:pd.DataFrame(rows).to_csv(P/'spike_gradient_decomposition.csv',index=False)
print(pd.DataFrame(summary).tail(14).to_string(index=False))
