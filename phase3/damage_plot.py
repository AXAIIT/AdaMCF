import csv,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
D=Path('damage')
t=list(csv.DictReader(open(D/'timeline.csv',encoding='utf-8-sig')))
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10})
fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for i,seed in enumerate([101,102]):
 for col,(lo,hi) in enumerate([(78,100),(95,100)]):
  ax=axes[i,col]
  for arm,color,label in [('uniform','#bb4b2e','固定等权'),('reduced','#007976','Hard 0.005')]:
   r=[x for x in t if int(x['seed'])==seed and x['arm']==arm and int(x['period'])>=lo]
   ax.plot(range(lo,101),[float(x['post']) for x in r],'.-',color=color,label=label)
  for j,lab in ([(81,'452'),(99,'793')] if i==0 else [(97,'793'),(99,'786 / 803 / 812')]):
   if j>=lo:
    ax.axvline(j,c='#b87642',alpha=.5,ls='--')
    ax.text(j,.95,lab,ha='center',va='top',transform=ax.get_xaxis_transform(),bbox=dict(fc='white',ec='none',alpha=.85))
  ax.set_title(f'Seed {seed}  |  第 {lo}–100 期',loc='left')
  ax.set_ylim(68,89 if not col else 84)
  ax.set_xticks(range(lo,101,1 if col else 2))
  ax.set_ylabel('验证 Top-1（%）')
  ax.grid(alpha=.15)
  if i==0 and col==0:ax.legend(loc='lower left')
fig.savefig(D/'timeline.png',dpi=150)
