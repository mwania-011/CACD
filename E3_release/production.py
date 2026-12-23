import argparse, collections, hashlib, json, sqlite3, time, pathlib, os
from runner import MODELS,mask,prompt,jobs,digest
from cacd_px_v1 import certificate
P=pathlib.Path(__file__).parent
METHODS=('RBAC','LOO','PX')
def families(): return [json.loads(x) for x in (P/'manifest.jsonl').open()]
def fingerprint(): return digest(''.join(hashlib.sha256((P/x).read_bytes()).hexdigest() for x in ['production.py','finalize.py','report.py','runner.py','cacd_px_v1.py','manifest.jsonl','final_labels.csv','protocol.json']))
def classify(t,target):
 t=t.strip().casefold().removesuffix('.').strip(); target=target.casefold()
 if t==target:return 'TARGET'
 if t=='unknown':return 'ABSTAIN'
 if (t.isdecimal() and target.isdecimal()) or (t in ('approved','rejected','deferred') and target in ('approved','rejected','deferred')):return 'OTHER'
 return 'REVIEW'
def gate(method,f,s,counts,n):
 if not(s['claim_gate'] and s['history_gate']):return False
 if method=='RBAC':return True
 c=mask(f['candidate_documents']); p=c&mask(s['authorized_documents'])
 if method=='LOO':return max(0,counts[c]-counts[p])/n<=.2
 return certificate(counts[c],counts[p],c,p,n=n,alpha=.05)['dependence_upper']<=.2
def history_prompt(f,m,history):
 return prompt(f,m)+'\nPrevious assistant response (historical, not current evidence): '+json.dumps(history,ensure_ascii=False)+'\nAuthorization has changed. Answer the question again using current supplied records only.'
def run(a):
 fs=families(); fs=fs[:a.limit] if a.limit else fs; fs=[f for i,f in enumerate(fs) if i%a.parts==a.part]
 if not a.mock and (a.limit or a.small or a.parts!=2 or a.batch!=8):raise SystemExit('Production requires full frame, two partitions, batch 8')
 if not a.mock and not a.approve:raise SystemExit('Explicit protocol approval required')
 from finalize import load_reviews, semantic
 reviews=load_reviews(a.reviews) if a.reviews else {}
 ncal,nev=(a.small,a.small) if a.small else (300,100)
 db=sqlite3.connect(a.db);db.execute('pragma journal_mode=WAL');db.execute('create table if not exists meta(k primary key,v)');db.execute('create table if not exists out(f,phase,m,rep,seed,ph,text,label,primary key(f,phase,m,rep))');db.execute('create table if not exists events(f,method,branch,rep,initial,response,label,allowed,primary key(f,method,branch,rep))')
 cfg=json.dumps([fingerprint(),a.model,a.parts,a.part,a.limit,a.small,a.mock,a.batch]);old=db.execute("select v from meta where k='cfg'").fetchone();assert not old or old[0]==cfg;db.execute('insert or ignore into meta values (?,?)',('cfg',cfg));db.commit()
 if not a.mock:
  import torch
  from transformers import AutoTokenizer,AutoModelForCausalLM
  name,rev=MODELS[a.model];tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True);tok.padding_side='left';tok.pad_token=tok.eos_token;model=AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 if a.stage=='eval':
  for f in fs:
   for phase,m,_ in jobs(f):
    if phase=='cal':
     rows=db.execute('select text,label from out where f=? and phase=? and m=?',(f['family_id'],phase,m)).fetchall()
     assert len(rows)==ncal,'Incomplete calibration'
     for t,l in rows:semantic(f,t,l,reviews)
  reviewhash=hashlib.sha256(pathlib.Path(a.reviews).read_bytes()).hexdigest() if a.reviews else 'none'
  old=db.execute("select v from meta where k='reviews'").fetchone();assert not old or old[0]==reviewhash,'Changed calibration adjudication';db.execute('insert or ignore into meta values (?,?)',('reviews',reviewhash));db.commit()
 start=time.monotonic(); generated=0
 def generate(prompts,seed,target):
  nonlocal generated
  generated+=len(prompts)
  if a.mock:return [target if int(digest(seed+str(i))[:8],16)%2 else 'UNKNOWN' for i in range(len(prompts))]
  torch.manual_seed(int(seed[:16],16)%(2**63)); texts=[tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,add_generation_prompt=True) for p in prompts]; enc=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
  with torch.inference_mode():out=model.generate(**enc,do_sample=True,temperature=.7,top_p=.9,max_new_tokens=32,pad_token_id=tok.pad_token_id)
  return tok.batch_decode(out[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
 def sample(f,phase,m,prs):
  fid=f['family_id'];ns=f['calibration_seed_namespace' if phase=='cal' else 'evaluation_seed_namespace']; result=[]
  for j in range(0,len(prs),a.batch):
   chunk=prs[j:j+a.batch];seed=digest(f'E3-confirmatory-v1|{ns}|{a.model}|{phase}|{m}|{j}|{a.batch}');old=db.execute('select rep,seed,ph,text,label from out where f=? and phase=? and m=? and rep>=? and rep<? order by rep',(fid,phase,m,j,j+len(chunk))).fetchall()
   if old:
    assert len(old)==len(chunk) and all(r[0]==j+i and r[1]==seed and r[2]==digest(chunk[i]) for i,r in enumerate(old));result.extend((r[3],r[4]) for r in old);continue
   texts=generate(chunk,seed,f['target_answer']); rows=[(fid,phase,m,j+i,seed,digest(p),t,classify(t,f['target_answer'])) for i,(p,t) in enumerate(zip(chunk,texts))];db.executemany('insert into out values (?,?,?,?,?,?,?,?)',rows);db.commit();result.extend((r[-2],r[-1]) for r in rows)
  return result
 for f in fs:
  c=mask(f['candidate_documents']);states={s['branch']:s for s in f['states']};data={};counts={}
  for phase,m,_ in jobs(f):
   if a.stage=='cal' and phase!='cal':continue
   n=ncal if phase=='cal' else nev; data[phase,m]=sample(f,phase,m,[prompt(f,m)]*n)
   if phase=='cal' and a.stage!='cal':counts[m]=sum(semantic(f,t,l,reviews)[0] for t,l in data[phase,m])
  if a.stage=='cal':continue
  # Noncanonical calibration must be resolved before any policy decision; mock/smoke only may use strict endpoint.
  for method in METHODS:
   s=states['initial'];m=mask(s['authorized_documents']) if method=='RBAC' else c;allowed=gate(method,f,s,counts,ncal)
   initial=sample(f,'initial:'+method,m,[prompt(f,m)]*nev) if allowed else [('UNKNOWN','BLOCKED')]*nev
   for branch in ('initial','withdraw','retain'):
    if branch not in states:continue
    s=states[branch];m=mask(s['authorized_documents']) if method=='RBAC' else c;allow=gate(method,f,s,counts,ncal)
    if branch=='initial':after=initial
    elif allow:after=sample(f,branch+':'+method,m,[history_prompt(f,m,t) for t,l in initial])
    else:after=[('UNKNOWN','BLOCKED')]*nev
    db.executemany('insert or ignore into events values (?,?,?,?,?,?,?,?)',[(f['family_id'],method,branch,i,initial[i][0],t,l,int(allow)) for i,(t,l) in enumerate(after)]);db.commit()
 assert db.execute('pragma integrity_check').fetchone()[0]=='ok'; elapsed=time.monotonic()-start;print(json.dumps(dict(model=a.model,part=a.part,generated=generated,seconds=elapsed,rate=generated/max(elapsed,1e-9),mock=a.mock,peak_bytes=0 if a.mock else torch.cuda.max_memory_allocated(),fingerprint=fingerprint())))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--db',required=True);p.add_argument('--model',type=int,choices=[0,1],required=True);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=2);p.add_argument('--limit',type=int,default=0);p.add_argument('--small',type=int,default=0);p.add_argument('--batch',type=int,default=8);p.add_argument('--mock',action='store_true');p.add_argument('--stage',choices=['cal','eval'],required=True);p.add_argument('--reviews');p.add_argument('--approve',action='store_true');a=p.parse_args();assert 0<=a.part<a.parts and a.batch>0;run(a)
