from pathlib import Path
import csv,numpy as np
def rows(f):return list(csv.DictReader(open(f,encoding='utf-8-sig')))
def read(arm,what):
 return [dict(seed=i,**r) for i in range(101,106) for r in rows(f'{i}_{arm}_{what}.csv')]
def save(f,data):
 with open(f+'.csv','w',encoding='utf-8-sig',newline='') as out:
  w=csv.DictWriter(out,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def avg(v):return round(float(np.mean(list(v))),4)
events={(101,81):[452],(101,99):[793],(102,97):[793],(102,99):[786,803,812]}
def key(r):return r['seed'],int(r['period'])
def main():
 summary=[];cases=[];paired=[]
 print('fixed',np.loadtxt('fixed.txt'))
 g=rows('groups.csv')
 print('sizes',[(v,len([r for r in g if int(r['n'])==v])) for v in sorted(set(int(r['n']) for r in g))])
 for a in ['uniform','reduced']:
  E=read(a,'errors'); print('max err',max(float(r['l2_max_error']) for r in E),max(float(r['rms_max_error']) for r in E))
  P=read(a,'plans')
  R=read(a,'ranks')
  S=read(a,'size')
  for c in ['L1','L2','RMS','F','GW']:
   print(a,c,[avg(float(r['spearman']) for r in S if r['criterion']==c and l<=int(r['period'])<=h) for l,h in [(1,1),(1,100),(81,100)]])
  rules=list(dict.fromkeys(r['method'] for r in P))
  for m in rules:
   records=[r for r in P if r['method']==m]
   for scope in ['aligned','late','all']:
    z=[r for r in records if scope=='all' or (scope=='aligned' and int(r['period'])%10==1) or (scope=='late' and int(r['period'])>80)]
    q=dict(arm=a,rule=m,scope=scope,n=len(z),shared=sum(int(r['n_shared']) for r in z),s2=sum(int(r['layer2']) for r in z),replaced=sum(int(r['swap']) for r in z),drop='',median='',loss='',bad='')
    if scope!='all':
     drop=[float(r['drop']) for r in z]
     q.update(drop=avg(drop),median=round(float(np.median(drop)),3),loss=avg(float(r['delta_loss']) for r in z),bad=sum(d>5 for d in drop))
    summary.append(q)
   if a=='uniform':
    case=dict(rule=m)
    for (seed,j),ids in events.items():
     r=next(r for r in records if key(r)==(seed,j))
     case[f'{seed}_{j}']=r['top']
     for i in ids:
      u=next(u for u in R if key(u)==(seed,j) and u['method']==m and int(u['id'])==i)
      case[f'rank_{seed}_{i}']=u['rank']
      if m=='equal':print('ranks',seed,j,i,u['L2_rank'],u['RMS_rank'])
    cases.append(case)
  by={(r['method'],key(r)):r for r in P}
  for m,b in [('rms','equal'),('adaptive_rms','rms'),('adaptive_rms','fixed_rms'),('adaptive','equal'),('noL1_rms','rms')]:
   for scope in ['aligned','late']:
    for seed in range(101,106):
     z=[r for r in P if r['seed']==seed and r['method']==m and (int(r['period'])%10==1 if scope=='aligned' else int(r['period'])>80)]
     delta=np.array([float(r['top'])-float(by[b,key(r)]['top']) for r in z])
     paired.append(dict(arm=a,rule=m,ref=b,scope=scope,seed=seed,delta=avg(delta),wins=sum(delta>0),ties=sum(delta==0),losses=sum(delta<0)))
 save('summary',summary);save('cases',cases);save('paired',paired)
if __name__=='__main__':main()
