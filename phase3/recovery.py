"""Run from a phase3 results directory. Requires NumPy, matplotlib and Microsoft YaHei.
Epoch 0 is the last masked validation before compaction. Positive savings are
paired baseline minus method, only where both hit. Baseline is equal weights
for confirmation and hard 0.02 for development. late-X uses each baseline
seed's final ten validation epochs minus X points. Missing hits use NA.
"""
import numpy as np,json,csv
from pathlib import Path
D=Path('recovery');D.mkdir(exist_ok=True)
x={};times={};ref=None
for r in csv.DictReader(open('seed_metrics.csv',encoding='utf-8-sig')):
 p=Path(r['stage'])/r['seed']/r['label']
 a=[json.loads(l) for l in (p/'epochs.jsonl').read_text().splitlines()]
 assert len(a)==205 and [i['epoch'] for i in a[105:]]==list(range(1,101)) and all(i['stage']=='finetune' for i in a[105:]) and a[104]['selected']==1064
 assert a[-1]['validation']['top1']==float(r['val_final'])
 with np.load(p/'ids.npz') as ids:
  if ref is None:ref=ids['validation'].copy()
  assert np.array_equal(ids['validation'],ref) and len(ref)==2500
 key=(r['label'],int(r['seed']))
 x[key]=[i['validation']['top1'] for i in a[104:]]
 times[key]=[sum(i['seconds'] for i in a[:105])]+[i['seconds'] for i in a[105:]]
assert len(x)==37
C=['uniform','hard','reduced','soft','random']
B=['hard_0.02','hard_0.01','hard_0.005','hard_0.0025']
def arr(k,d=x):return np.array([d[k,i] for i in (range(101,106) if k in C else range(42,45))])
def hit(y,t,n=3):
 a=np.where(np.convolve((y[1:]>=t)*1,np.ones(n),'valid')==n)[0]
 return int(a[0]+n) if len(a) else 101
def save(name,head,data):
 with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(data)
save('raw',['arm','seed','epoch','val','stage_seconds'],((k,i,j,x[k,i][j],times[k,i][j]) for k,i in x for j in range(101)))
def ci(v):
 m=v.mean();err=(2.776445 if len(v)==5 else 4.302653)*v.std(ddof=1)/np.sqrt(len(v))
 return [m,m-err,m+err,int((v>1e-8).sum())]
windows=[(0,0),(1,5),(6,10),(11,20),(21,50),(51,100),(91,100)]
w=[];steps=[];hits=[]
names=['固定等权','硬 0.02','硬 0.005','软 0.7','随机方向','0.02','0.01','0.005','0.0025']
for k,name in zip(C+B,names):
 y=arr(k);base=C[0] if k in C else B[0];z=y-arr(base);v=arr(k,times)
 for i in range(101):
  steps.append([k,i,y[:,i].mean(),y[:,i].std(ddof=1),*ci(z[:,i]),v[:,1:i+1].sum(1).mean()])
 for i,j in windows:
  val=z[:,i:j+1].mean(1)
  w.append([k,i,j,*ci(val),*val])
  if k=='reduced':print(i,j,np.round(ci(val),3),np.round(val,2))
 for n in (1,3,5):
  for t in (81,82,82.5,83,'late-0.5','late-0.2'):
   targets=arr(base)[:,91:].mean(1)-float(t.split('-')[1]) if isinstance(t,str) else np.repeat(t,len(y))
   a=np.array([hit(r,u,n) for r,u in zip(y,targets)])
   b=np.array([hit(r,u,n) for r,u in zip(arr(base),targets)])
   ok=(a<=100)&(b<=100)
   ft=np.array([sum(r[1:j+1]) for r,j in zip(v,a)])
   bf=np.array([sum(r[1:j+1]) for r,j in zip(arr(base,times),b)])
   hits.append([k,t,n,int(sum(a<=100)),int(sum(ok)),*([r[ok].mean() for r in (b-a,bf-ft,bf-ft+arr(base,times)[:,0]-v[:,0])] if ok.any() else ['']*3),*[i if i<=100 else 'NA' for i in a]])
   if k in ['reduced','uniform'] and (n==3 or t==82):print(k,t,n,a,hits[-1][5:8])
save('steps',['arm','epoch','val_mean','sd','paired_delta','lo','hi','wins','ft_sec'],steps)
save('windows',['arm','start','end','paired_delta','lo','hi','wins','seed1','seed2','seed3','seed4','seed5'],w)
save('targets',['arm','target','consecutive','n_hit','both_hit','saved_epochs','saved_ft_sec','saved_total_sec','seed1','seed2','seed3','seed4','seed5'],hits)
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,ax=plt.subplots(2,2,figsize=(14,8),layout='constrained')
def smooth(y):return np.convolve(y,np.ones(5)/5,'valid')
colors=['#202d42','#337ac5','#00856b','#c05424','#977ab3']
for k,n,c in zip(C,names,colors):
 y=arr(k).mean(0)
 ax[0,0].plot(range(11),y[:11],'.-',label=n,color=c)
 ax[0,1].plot(range(5,101),smooth(y[1:]),color=c)
 if k!='uniform':ax[1,0].plot(range(5,101),smooth((y-arr('uniform').mean(0))[1:]),color=c)
ax[1,0].axhline(0,color=colors[0],ls='--')
for k,n,c in zip(B,names[5:],colors):
 ax[1,1].plot(range(5,101),smooth(arr(k).mean(0)[1:]),label=n,color=c)
for a,t in zip(ax.flat,['确认组  |  前 10 轮原始均值','确认组  |  5 轮移动平均','确认组  |  相对固定等权的差值，5 轮移动平均','开发组  |  硬掩码学习率，5 轮移动平均']):
 a.set_title(t,loc='left',fontweight='bold')
 a.grid(alpha=.16);a.spines[['top','right']].set_visible(False)
 a.set_xlabel('微调轮数');a.set_ylabel('验证 Top-1（%）' if a!=ax[1,0] else '差值（百分点）')
ax[0,0].legend(ncol=2,fontsize=9);ax[1,1].legend(ncol=2)
fig.savefig(D/'curves.png',dpi=155)
fig.savefig(D/'preview.png',dpi=65)
