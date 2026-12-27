"""Read only phase4 D logs. Run from the directory containing rms/."""
import csv,json,math,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
out=Path('search');out.mkdir(exist_ok=True)
def save(name,x):
 with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def read(p):return [json.loads(l) for l in p.read_text().splitlines()]
def ids(a):return frozenset(a['selected'])
def serial(x):return ' '.join(map(str,sorted(x)))
def policy(pool,base,shared):
 # No diagnostic loss in this interface.
 best=min(pool,key=lambda k:pool[k].mean())
 safe=[k for k in pool if not ((k-base)&shared)]
 protect=[k for k in safe if (base-k)&shared]
 def choose(keys):return min(keys,key=lambda k:pool[k].mean()) if keys else base
 ans={'direct':best,'veto':choose(safe),'protect_only':choose(protect)}
 ref=pool.get(base)
 def filt(keys,cut=0,vote=0,z=0):
  if ref is None:return base
  ok=[]
  for k in keys:
   diff=ref-pool[k]; n=len(diff)
   if diff.mean()<=1e-7 or diff.mean()<cut*ref.mean():continue
   if vote and (n<3 or (diff>1e-7).sum()<math.ceil(n*vote)):continue
   if z and (n<3 or diff.mean()<=z*diff.std(ddof=1)/np.sqrt(n)):continue
   ok.append(k)
  return choose(ok)
 for cut in [0,.001,.0025,.005,.01,.02,.05,.10]:
  ans[f't{cut*100:g}']=filt(pool,cut)
 for vote in [.75,1]:
  ans[f'vote{vote*100:g}']=filt(pool,vote=vote)
 for z in [1,2]:ans[f'se{z}']=filt(pool,z=z)
 ans['protect_gain']=filt(protect)
 ans['safe_gain']=filt(safe)
 ans['vote75_t1']=filt(pool,.01,.75)
 ans['safe75_t1']=filt(safe,.01,.75)
 # If a shared channel can be spared, require positive search gain.
 # Otherwise use the stricter threshold for internal replacements.
 for cut in [.005,.01,.015,.02,.025,.03,.04,.05]:
  for v in [0,.75,1]:
   ans[f'plain{v*100:g}_t{cut*100:g}']=filt(pool,cut,v)
   p=filt(protect)
   ans[f'hybrid{v*100:g}_t{cut*100:g}']=p if p!=base else filt(safe,cut,v)
 return ans
traces=[];info=[];candidates=[]
for seed in range(101,106):
 d=Path(f'rms/{seed}/D')
 log=read(d/'diagnostics/zo.jsonl')
 shared={i for g in log[0]['layers'] if len(g['names'])>3 for i in range(g['start'],g['start']+g['size'])}
 assert len(shared)==112
 events=read(d/'paired.jsonl')
 assert len(events)==100
 for j,r in enumerate(events):
  assert r['period']==j and len(r['candidates'])==10
  before=r['decisions']['before'];base=ids(before);pool={};held={}
  for c in r['candidates']:
   k=ids(c)
   assert len(k)==len(base) and len(c['held'])==4
   if k in pool:
    assert np.array_equal(pool[k],c['hard']) and np.array_equal(held[k],c['held'])
   pool[k]=np.array(c['hard']);held[k]=np.array(c['held'])
  if base in held:assert np.array_equal(held[base],before['losses'])
  choices=policy(pool,base,shared)
  # Baseline loss is not observed in eight periods. Use a separate direct fallback variant.
  if base not in pool:choices['hybrid_fallback']=choices['direct']
  else:choices['hybrid_fallback']=choices['hybrid75_t2']
  real=r['decisions']['hard'];choices['ZO']=ids(real)
  held[base]=np.array(before['losses'])
  if ids(real) in held:assert np.array_equal(held[ids(real)],real['losses'])
  held[ids(real)]=np.array(real['losses'])
  def delta(k):return (held[k]-held[base]).mean()
  choices['oracle']=min([base,*pool],key=delta)
  meta=dict(seed=seed,period=j+1,unique=len(pool),baseline=int(base in pool),n=len(next(iter(pool.values()))),
            opportunity=int(any((base-k)&shared and not (k-base)&shared for k in pool)))
  info.append(meta)
  for i,k in enumerate(pool):
   candidates.append(dict(**meta,id=i,plan=serial(k),keep=serial(base-k),remove=serial(k-base),search=pool[k].tolist(),
                          held=held[k].tolist(),delta=delta(k)))
  for name,k in choices.items():
   v=delta(k)
   traces.append(dict(**meta,rule=name,changed=int(base!=k),saved=serial(base-k),removed=serial(k-base),
       protects=int(bool((base-k)&shared)),adds=int(bool((k-base)&shared)),delta=v,
       sign=int(v>1e-7)-int(v< -1e-7),agree=int(sum(held[k]<held[base]-1e-7)),
       gain=(pool[base].mean()-pool[k].mean())/pool[base].mean() if base in pool and k in pool else ''))
save('events',traces);save('pools',info);save('unique_candidates',candidates)
def metrics(group):
 a=np.array([r['delta'] for r in group]);w=-a[a< -1e-7];l=a[a>1e-7]
 return dict(n=len(a),changes=sum(r['changed'] for r in group),wins=len(w),losses=len(l),tie=len(a)-len(w)-len(l),
   rate=round(len(w)/max(1,len(w)+len(l)),4),benefit=w.sum(),harm=l.sum(),net=-a.sum(),mean=-a.mean(),
   worst=max(a.max(),0),bad01=sum(a>.01),good01=sum(a<-.01),protect=sum(r['protects'] for r in group),
   risk=sum(r['adds'] for r in group),all4=sum(r['agree']==4 for r in group))
by=defaultdict(list)
for r in traces:by[r['rule']].append(r)
summary=[];seeds=[]
for rule,group in by.items():
 for seed in range(101,106):seeds.append(dict(rule=rule,seed=seed,**metrics([r for r in group if r['seed']==seed])))
 for scope,subset in [('all',group),('common',[r for r in group if r['baseline'] and r['n']==4]),
 ('internal',[r for r in group if not r['opportunity']]),('opportunity',[r for r in group if r['opportunity']]),
 ('missing',[r for r in group if not r['baseline']])]:
  summary.append(dict(rule=rule,scope=scope,**metrics(subset)))
save('summary',summary);save('seeds',seeds)
print(sum(r['unique'] for r in info),Counter(r['opportunity'] for r in info))
for r in summary:
 if r['scope']=='all':print(*[round(float(r[k]),5) if k not in ['rule','changes','wins','losses','protect','risk','bad01'] else r[k] for k in ['rule','changes','wins','losses','net','harm','worst','protect','risk','bad01']])
# Nested selector: choose hyperparameters on four trajectory logs, evaluate on left-out fifth.
folds=[];replay=[]
for prefix in ['plain','hybrid']:
 rules=[q for q in by if q.startswith(prefix) and '_t' in q]
 for seed in range(101,106):
  def quality(q):
   dev=metrics([r for r in by[q] if r['seed']!=seed])
   return (dev['net'],-dev['harm'],-dev['changes'])
  winner=max(rules,key=quality)
  held=[r for r in by[winner] if r['seed']==seed]
  folds.append(dict(family=prefix,seed=seed,choice=winner,**metrics(held)))
  replay.extend([dict(**r,family=prefix) for r in held])
 folds.append(dict(family=prefix,seed='total',choice='LOSO',**metrics([r for r in replay if r['family']==prefix])))
save('folds',folds)
save('heldout_events',replay)
# Differences in net benefit per period, averaged within each seed first.
comparisons=[]
for left,right in [('hybrid0_t1.5','direct'),('hybrid0_t1.5','ZO'),('hybrid0_t3','direct'),('hybrid75_t2','direct'),('hybrid75_t2','ZO'),('hybrid75_t2','t2'),('hybrid75_t2','hybrid0_t2'),('hybrid75_t2','protect_gain'),('hybrid75_t2','plain75_t2')]:
 for scope in ['all','common','internal']:
  dif=[]
  for seed in range(101,106):
   def benefit(q):
    return metrics([r for r in by[q] if r['seed']==seed and
       (scope=='all' or scope=='common' and r['baseline'] and r['n']==4 or scope=='internal' and not r['opportunity'])])['mean']
   dif.append(benefit(left)-benefit(right))
  m=st.mean(dif);h=2.776445*st.stdev(dif)/math.sqrt(5)
  comparisons.append(dict(left=left,right=right,scope=scope,mean=m,lo=m-h,hi=m+h,**{str(i+101):v for i,v in enumerate(dif)}))
save('comparisons',comparisons)
assert len(info)==500 and len(candidates)==1271 and len(traces)==500*len(by)

# Check all thresholds around 3% without tuning the main grid.
bins=[]
for lo,hi in [(0,.005),(.005,.01),(.01,.015),(.015,.02),(.02,.025),(.025,.03),(.03,1)]:
 subset=[r for r in by['safe_gain'] if not r['opportunity'] and r['changed'] and lo<=r['gain']<hi]
 if subset:bins.append(dict(lo=lo,hi=hi,**metrics(subset)))
save('internal_gain_bins',bins)
