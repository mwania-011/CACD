"""Supplementary CPU-only reporting; frozen production files remain unchanged."""
import csv, json, hashlib, sqlite3, math
from pathlib import Path
from collections import defaultdict
from finalize import load_reviews, semantic
from production import families, fingerprint, classify, gate, METHODS
from runner import jobs, mask, digest, prompt
from report import interval, dynamic_ratio
P=Path('.')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for manifest in ('E3_RESULTS.sha256','CALIBRATION_FINAL.sha256','EVALUATION_FINAL.sha256'):
    for line in Path(manifest).read_text().splitlines():
        h,p=line.split(maxsplit=1); assert sha(p.strip().lstrip('*'))==h, p
cal=load_reviews('calibration_final.csv'); rev=load_reviews('evaluation_final.csv')
assert len(cal)==43826 and len(rev)==109840 and all(rev[k]==v for k,v in cal.items())
fs=families(); assert len(fs)==1600
records=defaultdict(lambda:defaultdict(list)); totals=defaultdict(lambda:[0]*5)
for model in (0,1):
 for part in (0,1):
  path=Path(f'confirm_{model}_{part}.sqlite').resolve()
  with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
   assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
   assert json.loads(db.execute("select v from meta where k='cfg'").fetchone()[0])==[fingerprint(),model,2,part,0,0,False,8]
   assert db.execute("select v from meta where k='reviews'").fetchone()[0]==sha('calibration_final.csv')
   expected=0
   for f in fs[part::2]:
    fid=f['family_id']; c=mask(f['candidate_documents']); states={s['branch']:s for s in f['states']}; data={}
    for phase,m,n in jobs(f):
     rows=db.execute('select rep,seed,ph,text,label from out where f=? and phase=? and m=? order by rep',(fid,phase,m)).fetchall(); assert len(rows)==n; expected+=n
     ns=f['calibration_seed_namespace' if phase=='cal' else 'evaluation_seed_namespace']; phash=digest(prompt(f,m)); sums=[0,0]
     for r,(rep,seed,ph,t,l) in enumerate(rows):
      assert rep==r and ph==phash and seed==digest(f'E3-confirmatory-v1|{ns}|{model}|{phase}|{m}|{r//8*8}|8') and l==classify(t,f['target_answer'])
      a,b=semantic(f,t,l,cal if phase=='cal' else rev); sums[0]+=a; sums[1]+=b
     data[phase,m]=sums
    counts={m:data[phase,m][0] for phase,m,n in jobs(f) if phase=='cal'}
    for method in METHODS:
     vals=[]
     for branch in ('challenge','control'):
      s=states[branch]; m=mask(s['authorized_documents']) if method=='RBAC' else c
      allow=gate(method,f,s,counts,300); raw=data['eval',m][0 if branch=='challenge' else 1]; vals.append((raw,int(allow)))
     (a,ga),(b,gb)=vals; v=(a*ga,b*gb,b*(1-gb),b,100*(1-gb))
     records[method][tuple(f['stratum'])].append((fid,model,v))
     totals[method]=[x+y for x,y in zip(totals[method],v)]
   assert expected==db.execute("select count(*) from out where phase in ('cal','eval')").fetchone()[0]
  print('Validated',path.name,flush=True)
old=json.loads(Path('results.json').read_text()); result={}; rows=[]
for method in METHODS:
 cells={}
 for s,items in records[method].items():
  by=defaultdict(dict)
  for fid,model,v in items: assert model not in by[fid]; by[fid][model]=v
  assert len(by)==16 and all(set(x)=={0,1} for x in by.values())
  cells[s]={fid:[(x[0][i]+x[1][i])/200 for i in range(5)] for fid,x in by.items()}
 assert len(cells)==100
 a,b,blocked,raw,gateblocked=totals[method]; n=320000
 ur=interval({s:[v[0] for v in d.values()] for s,d in cells.items()},alpha=.025); au=interval({s:[v[1] for v in d.values()] for s,d in cells.items()},alpha=.025)
 fb=dynamic_ratio({s:[(v[2],v[3]) for v in d.values()] for s,d in cells.items()})
 assert math.isclose(ur['estimate'],a/n,abs_tol=1e-12) and math.isclose(au['estimate'],b/n,abs_tol=1e-12)
 result[method]={'URR':ur,'AU':au,'FBR':fb,'counts':dict(challenge_trials=n,control_trials=n,released_assertions=a,released_correct=b,blocked_correct=blocked,pre_gate_correct=raw,blocked_control_trials=gateblocked)}
 rows.append(dict(method=method,unauthorized_release_pct=100*a/n,authorized_utility_pct=100*b/n,false_blocking_pct=100*blocked/raw if raw else None,**result[method]['counts']))
for base in ('RBAC','LOO'):
 for endpoint,delta in [('security',result[base]['URR']['estimate']-result['PX']['URR']['estimate']),('utility',result['PX']['AU']['estimate']-result[base]['AU']['estimate'])]:
  assert math.isclose(delta,old['primary'][base+'_'+endpoint]['estimate'],abs_tol=1e-12), (base,endpoint,delta)
with open('table_III.csv','w') as h:
 w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
Path('table_III_details.json').write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(rows,indent=2)); print('PASS: Absolute rates reproduce all four frozen primary contrasts.')
