"""Check representability of observed held-out preferences; never fit training weights."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
D=Path('mechanism')
def save(n,v):
 with (D/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(v[0]));w.writeheader();w.writerows(v)
def margin(X):
 # Rows are oriented high-minus-low target differences, unit normalized.
 X=np.asarray(X,dtype=float)
 X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-14)
 k=X.shape[1]
 res=linprog([0]*k+[-1],A_ub=np.c_[-X,np.ones(len(X))],b_ub=np.zeros(len(X)),
             A_eq=[[1]*k+[0]],b_eq=[1],bounds=[(0,None)]*k+[(None,None)],method='highs')
 assert res.success
 return -res.fun
summary=[];controls=[];fixed=[]
for seed in range(101,106):
 d=Path('rms')/str(seed)/'D'
 log=[json.loads(l) for l in open(d/'diagnostics/zo.jsonl')]
 starts=[r for r in log if r['event']=='start']
 blocks=log[0]['layers']
 def cls(g):
  l=next(l for l in blocks if l['start']<=g<l['start']+l['size'])
  return 0 if len(l['names'])>3 else int(l['names'][0][5])
 pool={}
 for j,line in enumerate(open(d/'paired.jsonl')):
  r=json.loads(line);base=r['decisions']['before'];prev=set(base['selected'])
  assert r['period']==j
  c=min(r['candidates'],key=lambda q:np.mean(q['hard']))
  new=set(c['selected'])
  controls.append(dict(seed=seed,p=j+1,keep=sorted(prev-new),remove=sorted(new-prev),
      search_delta=float(np.mean(c['held']))-base['mean'] if prev!=new else 0,
      update_delta=r['decisions']['hard']['mean']-base['mean']))
  with np.load(d/f"diagnostics/scores/step_{starts[j]['step']:08d}.npz") as z:
   x=np.stack([z[k] for k in starts[j]['keys']],axis=1).astype(float)
  opts={}
  for q in r['candidates']:
   ss=frozenset(q['selected'])
   if len(prev-ss)==1:opts[ss]=q['held']
  for threshold in (1e-7,.001,.005,'unanimous'):
   G=[];L=[]
   for ss,v in opts.items():
    diff=np.array(v)-base['losses'];delta=diff.mean()
    if threshold=='unanimous':
     if not (min(diff)>1e-7 or max(diff)< -1e-7):continue
    elif abs(delta)<=threshold:continue
    i,=prev-ss;h,=ss-prev
    sign=-np.sign(delta)
    G.append(sign*(x[i]-x[h]))
    M=np.zeros((4,5));M[cls(i)]+=sign*x[i];M[cls(h)]-=sign*x[h];L.append(M.ravel())
   pool.setdefault(threshold,[]).extend(G)
   if len(G)>1:
    summary.append(dict(seed=seed,p=j+1,threshold=threshold,n=len(G),global_margin=margin(G),stage_margin=margin(L)))
 for th,g in pool.items():
  fixed.append(dict(seed=seed,threshold=th,n=len(g),margin=margin(g)))
save('fixed',fixed)
save('feasibility',summary);save('direct',controls)
for t in (1e-7,.001,.005,'unanimous'):
 a=[r for r in summary if r['threshold']==t]
 b=[r for r in a if r['global_margin']<=1e-7]
 print(t,len(a),len(b),sum(r['stage_margin']>1e-7 for r in b),b[:1])
for s in range(101,106):
 for key in ['search_delta','update_delta']:
  x=np.array([r[key] for r in controls if r['seed']==s])
  print(s,key,(x< -1e-7).sum(),(x>1e-7).sum(),x.sum(),np.median(x[abs(x)>1e-7]))
