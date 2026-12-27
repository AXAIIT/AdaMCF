"""Read only stored phase4 logs. Run from the phase4 results directory."""
import csv,json,itertools
from pathlib import Path
import numpy as np
out=Path('mechanism');out.mkdir(exist_ok=True)
def save(name,data):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def ranks(x):
 _,i,n=np.unique(x,return_inverse=True,return_counts=True)
 return np.cumsum(n)[i]-(n[i]-1)/2
K=['L1','RMS','Trend','F','GW']
pairs=[];omit=[];events=[];groups=[];alts=[];counts=[];swaps=[]
for seed,arm in itertools.product(range(101,106),'CD'):
 d=Path('rms')/str(seed)/arm
 records=read(d/'diagnostics/zo.jsonl')
 layers=records[0]['layers']
 layout=np.repeat(np.arange(len(layers)),[l['size'] for l in layers])
 shared=np.array([len(layers[g]['names'])>3 for g in layout])
 def label(i):
  g=layers[layout[i]];j=i-g['start']
  return ('S'+str({448:1,784:2,1424:3}[g['start']]) if shared[i] else g['names'][0].split('.bn')[0])+f'/{j}'
 def category(i):return label(i).split('/')[0] if shared[i] else label(i)[:6]
 def of(kind):return {r['period']:r for r in records if r['event']==kind}
 starts,updates,commits=map(of,['start','update','commit'])
 if arm=='D': probes={r['period']:r for r in read(d/'paired.jsonl')}
 when={i:j+1 for j,c in commits.items() for i in c['selected']}
 for j,r in starts.items():
  meta=dict(seed=seed,arm=arm,p=j+1)
  with np.load(d/f"diagnostics/scores/step_{r['step']:08d}.npz") as f:
   X=np.stack([f[k] for k in r['keys']]);free=np.ones(len(layout),bool);free[f['used']]=False
  ids=np.flatnonzero(free); k=r['quota']
  def order(s):
   a=ids[np.argsort(s[ids],kind='stable')]
   last=np.full(len(layers),-1);np.maximum.at(last,layout[a],np.arange(len(a)))
   return np.delete(a,last[last>=0])
  def score(a):
   w=np.asarray(a,np.float32);w=w/w.sum()
   return sum(v*b for v,b in zip(X,w))
  def plan(a):return set(order(score(a))[:k])
  u=np.ones(5,np.float32); pre=r['alpha'];post=updates[j]['alpha'] if arm=='D' else pre
  old=set(r['selected']);new=set(commits[j]['selected'])
  assert old==plan(pre) and new==plan(post)
  equal=plan(u)
  ranks0=np.stack([ranks(v[ids]) for v in X]); corr=np.corrcoef(ranks0)
  solo=[set(order(v)[:k]) for v in X]
  for i,h in itertools.combinations(range(5),2):
   pairs.append(dict(**meta,pair=K[i]+'-'+K[h],rho=corr[i,h],overlap=len(solo[i]&solo[h])/k))
  for name,idx in zip(K+['both_mag','both_sens'],[[0],[1],[2],[3],[4],[0,1],[3,4]]):
   a=u.copy();a[idx]=0;b=plan(a)
   omit.append(dict(**meta,omit=name,changed=int(b!=equal),replaced=len(equal-b),k=k,shared=sum(shared[i] for i in b)))
  counts.append(dict(**meta,k=k,equal_diff=len(equal-new),current_diff=len(old-new),shared=sum(shared[i] for i in new)))
  if arm!='D':continue
  z=probes[j];dec=z['decisions'];b=dec['before'];a=dec['hard']
  assert set(b['selected'])==old and set(a['selected'])==new
  # Retain unique logged alternatives even if multiple coordinates produced them.
  options={}
  for c in z['candidates']:
   ss=frozenset(c['selected'])
   if ss!=old:options[ss]=float(np.mean(c['held']))
  for ss,loss in options.items():
   if len(old-ss)!=1:continue
   i,=old-ss;h,=ss-old
   alts.append(dict(**meta,kept=i,removed=h,from_type=category(i),to_type=category(h),
       shared_delta=int(shared[h])-int(shared[i]),delta=loss-b['mean'],actual=int(ss==new)))
  if old==new:continue
  kept=sorted(old-new);removed=sorted(new-old)
  diff=np.array(a['losses'])-b['losses']
  events.append(dict(**meta,k=k,kept=kept,removed=removed,before=b['mean'],after=a['mean'],delta=a['mean']-b['mean'],
   micro=diff.tolist(),better_batches=int(sum(diff<0)),step=updates[j]['step_l1'],gradient=updates[j]['raw_gradient'],
   alpha_before=pre,alpha_after=post,random_delta=dec['random']['mean']-b['mean'],held_ids=z['held_batches']))
  for i in kept+removed:
   groups.append(dict(**meta,id=i,layer=label(i),action='keep' if i in kept else 'remove',actual_period=when.get(i,'retained'),
    rank_pre=list(order(score(pre))).index(i)+1 if i in order(score(pre)) else 'protected',
    rank_post=list(order(score(post))).index(i)+1 if i in order(score(post)) else 'protected',
    N=len(ids),**dict(zip(K,ranks0[:,np.searchsorted(ids,i)])),scores=X[:,i].tolist()))
  for i,h in itertools.product(kept,removed):
   gap=X[:,i]-X[:,h];contrib=gap*(np.array(post)-pre)
   swaps.append(dict(**meta,kept=i,removed=h,before=np.dot(gap,pre),after=np.dot(gap,post),
       supports_keep=[K[t] for t in range(5) if gap[t]>0],**dict(zip(K,contrib))))
for name,v in [('events',events),('group_ranks',groups),('contributions',swaps),('pairs',pairs),('omit',omit),('alternatives',alts),('counts',counts)]:save(name,v)
