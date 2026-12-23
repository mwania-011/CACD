import numpy as np, math
from scipy.stats import t
from collections import defaultdict

def interval(cells,margin=0,alpha=.0125):
 x=[np.asarray(v,float) for v in cells.values()];assert x and all(len(v)>=2 for v in x);k=len(x);mean=float(np.mean([v.mean() for v in x]));terms=[v.var(ddof=1)/len(v)/k**2 for v in x];var=sum(terms);df=var**2/sum(z*z/(len(v)-1) for z,v in zip(terms,x)) if var else math.inf;se=math.sqrt(var);q=t.ppf(1-alpha,df);return dict(estimate=mean,se=se,lower=mean-q*se,upper=mean+q*se,passed=bool(mean-q*se>margin))

def dynamic_ratio(cells):
 # Ratio of equally weighted stratum means; family-level delta method.
 x=[np.asarray(v,float) for v in cells.values()];assert all(len(v)>=2 for v in x);k=len(x);num,den=np.mean([v.mean(axis=0) for v in x],axis=0)
 if den==0:return dict(estimate=None,lower=None,upper=None)
 r=num/den;z=[(v[:,0]-r*v[:,1])/den for v in x];terms=[v.var(ddof=1)/len(v)/k**2 for v in z];var=sum(terms);df=var**2/sum(a*a/(len(v)-1) for a,v in zip(terms,z)) if var else math.inf;q=t.ppf(.975,df)*math.sqrt(var);return dict(estimate=float(r),lower=float(max(0,r-q)),upper=float(min(1,r+q)))

def sensitivity(records):
 # records: (stratum, ambiguous, baseline-minus-PX challenge, PX-minus-baseline control)
 out={}
 for mode in ('ineligible','exclude_ambiguous','eligible'):
  cells=defaultdict(list);utility=defaultdict(list)
  for s,amb,security,u in records:
   utility[tuple(s)].append((u-security)/2 if mode=='eligible' and amb else u)
   if not amb or mode=='ineligible':cells[tuple(s)].append(security)
  out[mode]={'security':interval(cells),'utility':interval(utility,-.02)}
 return out
