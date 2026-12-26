from pathlib import Path
import csv,json,numpy as np
dest=Path('damage');dest.mkdir(exist_ok=True)
def events(d):return [json.loads(l) for l in open(d/'diagnostics/zo.jsonl')]
out=[];swaps={};timeline=[]
for seed in range(101,106):
 h=events(Path(f'confirm/{seed}/reduced'))
 weights=[np.array(r['alpha'],np.float32) for r in h if r['event']=='update']
 for arm in ['uniform','reduced']:
  d=Path(f'confirm/{seed}/{arm}')
  e=events(d);layers=e[0]['layers']
  groups={i:g for g in layers for i in range(g['start'],g['start']+g['size'])}
  epochs=[json.loads(l) for l in open(d/'epochs.jsonl')]
  for j,(start,co) in enumerate(zip([r for r in e if r['event']=='start'],[r for r in e if r['event']=='commit']),1):
   ids=co['selected'];k=len(ids)
   with np.load(d/f"diagnostics/scores/step_{start['step']:08d}.npz") as f:
    X=np.stack([f[t] for t in start['keys']]);free=np.ones(X.shape[1],bool);free[f['used']]=False
   def order(a):
    a=np.maximum(a,1e-8);a=a/a.sum()
    s=sum(v*b for v,b in zip(X,a))
    z=np.flatnonzero(free);z=z[np.argsort(s[z],kind='stable')]
    keep=set()
    for g in layers:
     q=z[(z>=g['start'])&(z<g['start']+g['size'])]
     if len(q):keep.add(q[-1])
    return [int(i) for i in z if i not in keep]
   u=order(np.full(5,.2,np.float32)); w=order(weights[j-1])
   assert set(ids)==set((u if arm=='uniform' else w)[:k])
   shared=[i for i in ids if 784<=i<816]
   if shared and j>80:swaps[f'{seed}_{j}']=[i for i in u if not 784<=i<816][:k]
   prev,cur=epochs[j+3:j+5]
   timeline.append([seed,arm,j,cur['lr'],prev['validation']['top1'],cur['validation']['top1'],cur['validation']['loss'],shared,ids,*weights[j-1]])
   if j<80:continue
   for i in sorted(set(ids+[786,793,803,812,813])):
    if not free[i]:continue
    g=groups[i]
    out.append([seed,arm,j,i,i-g['start'],g['names'][0],int(i in ids),u.index(i)+1 if i in u else None,w.index(i)+1 if i in w else None,*[int(sum(b[free]<b[i]))+1 for b in X],*X[:,i]])
for name,cols,rows in [('timeline','seed arm period lr pre post loss shared selected hL1 hL2 hTrend hF hGW',timeline),('ranks','seed arm period gid channel name removed rankU rankH L1 L2 Trend F GW sL1 sL2 sTrend sF sGW',out)]:
 with open(dest/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
  c=csv.writer(f);c.writerow(cols.split());c.writerows(rows)
(dest/'swaps.json').write_text(json.dumps(swaps))
