from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
d=Path('mechanism')
def read(n):
 return list(csv.DictReader(open(d/(n+'.csv'),encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
e=read('events')
for ax,events,title in zip(axs,[e,[v for v in e if v['p'] not in ('54','75')]],['全部 8 次换组','仅涉及内部通道的 6 次换组（放大）']):
 y=np.arange(len(events))
 v=np.array([float(r['delta']) for r in events])
 ax.barh(y,v,color=['#087965' if x<0 else '#c05424' for x in v],height=.56)
 ax.set_yticks(y,[f"{r['seed']} / P{r['p']}" for r in events]);ax.invert_yaxis()
 ax.axvline(0,color='#32384a',lw=.8);ax.set_title(title,loc='left',weight='bold')
 ax.set_xlabel('独立硬掩码损失差（更新后减更新前）')
 ax.spines[['top','right']].set_visible(False)
 ax.set_xlim(v.min()*1.32,v.max()+np.ptp(v)*.32)
 for i,x in enumerate(v):ax.text(x,i,f' {x:+.5f} ',ha='right' if x<0 else 'left',va='center',fontsize=9)
fig.savefig(d/'loss.png',dpi=150)
fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
rows=read('pairs')
for ax,key,title in zip(axs,['rho','overlap'],['全体剩余组的 Spearman 相关','实际预算下删除集合重合率']):
 for pair,c in zip(['L1-RMS','F-GW','RMS-GW','Trend-GW'],['#3167a2','#087965','#c05424','#8368ab']):
  z=np.array([float(r[key]) for r in rows if r['arm']=='D' and r['pair']==pair]).reshape(5,10,10)
  ax.plot(range(1,11),z.mean((0,2)),'.-',label=pair,color=c)
 ax.legend(ncol=2,fontsize=8);ax.set_xlabel('每 10 期为一段');ax.set_xticks(range(1,11));ax.set_title(title,loc='left')
 ax.grid(alpha=.2)
fig.savefig(d/'redundancy.png',dpi=150)
