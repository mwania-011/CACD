import csv,json,numpy as np
from pathlib import Path
from collections import Counter
p=Path('summary')
read=lambda f:list(csv.DictReader((p/f).open()))
rows=read('cases.csv'); tables=read('Table_I_E1_Comparative.csv'); diffs=read('E1_Paired_Statistics.csv'); source_rows=read('source_results.csv')
M=['Policy-aware ATE','Absolute LOO','Directional LOO','Policy-aware Shapley','CACD-PX']
l=np.array([r['reference'] for r in rows]); sc=np.array([[float(r[m]) for m in M] for r in rows]); clusters=np.array([r['cluster'] for r in rows]); src=np.array([r['source'] for r in rows]); cfg=json.loads((p/'protocol.json').read_text())
groups=[[np.flatnonzero((clusters==c)&(src==s)) for c in sorted(set(clusters[src==s]))] for s in sorted(set(src))]
rng=np.random.default_rng(cfg['seed'])
def metric(ix,th):
 ls=l[ix]; perm=sc[ix]<=th; c=ls=='compatible'; h=ls=='high_risk'; ret=perm[c].mean(0) if c.any() else np.full(5,np.nan); fp=perm[h].mean(0) if h.any() else np.full(5,np.nan)
 return np.stack([ret,fp,(ret+1-fp)/2],axis=1)*100
keys=['retention','false_permission','balanced_accuracy']
maxerr=0.; count=0
def check(x,y):
 global maxerr,count
 maxerr=max(maxerr,abs(float(x)-float(y))); count+=1
 assert abs(float(x)-float(y))<1e-10,(x,y)
for setting,threshold in [('common',np.full(5,.2)),('original',np.array([.1]*4+[.2]))]:
 val=metric(np.arange(len(rows)),threshold)
 boot=np.array([metric(np.concatenate([g[j] for g in groups for j in rng.integers(0,len(g),len(g))]),threshold) for _ in range(10000)])
 for i,m in enumerate(M):
  t=next(r for r in tables if r['setting']==setting and r['method']==m)
  for j,k in enumerate(keys):
   check(t[k],val[i,j]); lo,hi=np.nanpercentile(boot[:,i,j],[2.5,97.5]); check(t[k+'_lo'],lo);check(t[k+'_hi'],hi)
   dd=next(r for r in diffs if r['setting']==setting and r['baseline']==m and r['metric']==k); check(dd['difference'],val[4,j]-val[i,j]); lo,hi=np.nanpercentile(boot[:,4,j]-boot[:,i,j],[2.5,97.5]);check(dd['lo'],lo);check(dd['hi'],hi)
for s,g in zip(sorted(set(src)),groups):
 th=np.full(5,.2); val=metric(np.flatnonzero(src==s),th); boot=np.array([metric(np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]),th) for _ in range(10000)])
 for i,m in enumerate(M):
  t=next(r for r in source_rows if r['source']==s and r['method']==m)
  for j,k in enumerate(keys):
   check(t[k],val[i,j]); lo,hi=np.nanpercentile(boot[:,i,j],[2.5,97.5]); check(t[k+'_lo'],lo);check(t[k+'_hi'],hi)
print('PASS: independently reproduced all',count,'point estimates, intervals and differences; maximum absolute discrepancy',maxerr)
