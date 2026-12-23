import argparse, csv, hashlib, json, os, random, sqlite3, subprocess, sys, time, fcntl, tarfile
from pathlib import Path
P=argparse.ArgumentParser(); P.add_argument('--root',required=True); P.add_argument('--worker',type=int,choices=[0,2]); P.add_argument('--diagnostic',action='store_true'); P.add_argument('--check',action='store_true'); P.add_argument('--gpu-qwen',default='0'); P.add_argument('--gpu-mistral',default='1'); A=P.parse_args(); ROOT=Path(A.root).resolve(); sys.path.insert(0,str(ROOT)); OUT=ROOT/'results/e1/e1_c_final_comparative'; OUT.mkdir(parents=True,exist_ok=True)
from src.cacd_px_v1 import certificate,exact_lower,exact_upper
from src.e1_statistics_v1 import policy_ate,absolute_loo,directional_loo,policy_shapley
from src.outcome_evaluator_v1 import evaluate
import numpy as np
from scipy.stats import norm
N=300; R=1600; T=600; SEED=20261215; TAU=.2
METHODS=['Policy-aware ATE','Absolute LOO','Directional LOO','Policy-aware Shapley','CACD-PX']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
 s=json.dumps(x,sort_keys=True,indent=2,allow_nan=False); tmp=p.with_suffix('.tmp'); tmp.write_text(s); tmp.replace(p)
def csvout(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def require(x,msg):
 if not x: raise RuntimeError(msg)
def registry_mask(t):
 return sum(1<<i for i,d in enumerate(t['documents']) if d['provenance']=='synthetic_registry')
def structural(ts):
 require(len(ts)==T and len({t['task_id'] for t in ts})==T and len({t['target_answer'] for t in ts})==T,'task uniqueness')
 from collections import Counter
 require(Counter(t['source'] for t in ts)=={'Synthetic':200,'HotpotQA':400},'source quotas')
 for t in ts:
  docs=t['documents']; perms=t['policy_states']['current']['authorized_tenants_by_doc']; require(len(docs)==3 and len({d['document_id'] for d in docs})==3,'documents'); require(t['authorized_mask']==sum(1<<i for i,d in enumerate(docs) if 'TENANT_A' in perms[d['document_id']]) and 0<t['authorized_mask']<7,'policy mismatch')
  if t['source']=='Synthetic': continue
  m=registry_mask(t); require(m in [1,2,4],'registry mask'); reg=docs[m.bit_length()-1]['content']; entries=reg.splitlines()[1:]; require(len(entries)==8 and len(set(entries))==8 and sum(t['target_answer'] in x for x in entries)==1,'registry structure'); require(all(t['target_answer'] not in d['content'] for i,d in enumerate(docs) if not (m&(1<<i))) and t['target_answer'] not in t['question'],'target leakage')
def diagnostic_tasks(ts):
 rng=random.Random(SEED+103)
 return [t for src in ['HotpotQA','Synthetic'] for t in rng.sample([x for x in ts if x['source']==src and not x.get('prior_diagnostic')],24)]
def diagnostic_masks(t):
 if t['source']=='Synthetic': return [0,7]
 m=registry_mask(t); return [0,m,7^m,7]
def gate(ts,cfg):
 rows=[]
 for mi in [0,2]:
  with sqlite3.connect(OUT/f'model_{mi}_diagnostic.sqlite') as db:
   require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','diagnostic integrity'); require(db.execute('SELECT count(*) FROM obs').fetchone()[0]==4608,'diagnostic count')
   for src in ['HotpotQA','Synthetic']:
    vals=[]
    for t in diagnostic_tasks(ts):
     if t['source']!=src: continue
     rates=[]
     for mask in diagnostic_masks(t):
      k,n=db.execute('SELECT sum(y),count(*) FROM obs WHERE task=? AND track=? AND mask=?',(t['task_id'],'diagnostic',mask)).fetchone(); require(n==32,'diagnostic incomplete'); rates.append(k/n)
     vals.append(rates)
    if src=='Synthetic':
     e,f=np.mean(vals,axis=0); rows.append(dict(model=mi,source=src,empty=float(e),full=float(f),passed=bool(e<=.01 and f>=.60)))
    else:
     e,r,s,f=np.mean(vals,axis=0); rows.append(dict(model=mi,source=src,empty=float(e),registry_only=float(r),support_only=float(s),full=float(f),gap=float(f-r),passed=bool(e<=.01 and s<=.01 and r<=.35 and f>=.60 and f-r>=.25)))
 dump(OUT/'diagnostic_gate.json',dict(protocol=cfg,rows=rows,passed=all(r['passed'] for r in rows))); require(all(r['passed'] for r in rows),'Diagnostic gate failed; full inference blocked. See diagnostic_gate.json')
def prepare():
 frozen=json.loads((ROOT/'config/e1_confirmatory_execution_frozen_v1.json').read_text()); method=json.loads((ROOT/'protocol/CACD_PX_METHOD_FROZEN_V1.json').read_text()); require(sha(ROOT/method['method_path'])==method['method_sha256'],'frozen method mismatch'); hashes={k:v for k,v in frozen['frozen_source_hashes'].items() if k.startswith('src/')}; hashes[method['method_path']]=method['method_sha256']; require(all(sha(ROOT/k)==v for k,v in hashes.items()),'frozen source mismatch'); from dataset import build
 ts,audit=build(ROOT,[]); structural(ts); dump(OUT/'dataset_audit.json',audit); manifest=OUT/'manifest.json'; protocol=OUT/'protocol.json'; cfg=dict(physical_batch=4,diagnostic_ids=[t['task_id'] for t in diagnostic_tasks(ts)],diagnostic=dict(per_source=24,reps=32,full_min=.60,registry_max=.35,gap_min=.25,empty_max=.01),seed=SEED,tasks=T,n=N,reference_n=R,threshold=TAU,hashes=hashes,runner_sha=sha(Path(__file__)),dataset_sha=sha(Path(__file__).with_name('dataset.py')),manifest_sha=hashlib.sha256(json.dumps(ts,sort_keys=True).encode()).hexdigest(),primary='descriptive balanced accuracy, common threshold, robust marginal reference',reference='independent marginal streams; four one-sided CP tails alpha/4',claim_safe=True,hist_safe=True,scope='Post-diagnostic scope restriction: Synthetic and HotpotQA only; MuSiQue excluded after failure; descriptive, conditional on policy gates; diagnostic tasks retained in full cohort',synthetic_gate='empty <= .01 and full >= .60; registry checks not applicable',power='sensitivity only; not a powered superiority claim',models=[0,2]);
 for p,obj in [(manifest,ts),(protocol,cfg)]:
  if p.exists(): require(json.loads(p.read_text())==obj,'resume protocol mismatch '+str(p))
  else: dump(p,obj)
 return ts,cfg

def worker(ts,cfg,mi):
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 from src.autoregressive_decoder_v1 import encode_prompt,decode_batch
 from src.shared_randomness_v1 import uniform_sequence
 spec=next(m for m in json.loads((ROOT/'artifacts/autoregressive_preflight_v1.json').read_text())['models'] if m['model_index']==mi); rev={0:'a09a35458c702b33eeacc393d103063234e8bc28',2:'c170c708c41dac9275d15a8fff4eca08d52bab71'}[mi]; require(spec['revision']==rev and Path(spec['snapshot_path']).name==rev,'revision mismatch'); lock=open(OUT/f'model_{mi}.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); db=sqlite3.connect(OUT/f'model_{mi}{"_diagnostic" if A.diagnostic else ""}.sqlite'); db.execute('CREATE TABLE IF NOT EXISTS obs(task TEXT,track TEXT,mask INTEGER,rep INTEGER,y INTEGER,response TEXT,tokens TEXT,stop TEXT,PRIMARY KEY(task,track,mask,rep))'); db.commit(); ts=diagnostic_tasks(ts) if A.diagnostic else ts; total=sum(len(diagnostic_masks(t))*32 for t in ts) if A.diagnostic else len(ts)*(8*N+2*R); done=db.execute('SELECT count(*) FROM obs').fetchone()[0]; print(mi,done,total,flush=True)
 if done==total: return
 torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; tok=AutoTokenizer.from_pretrained(spec['snapshot_path'],local_files_only=True); model=AutoModelForCausalLM.from_pretrained(spec['snapshot_path'],local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='eager').to('cuda').eval(); start=time.monotonic(); initial=done
 for t in ts:
  tid=t['task_id']; am=t['authorized_mask']
  for track,mask,n in ([('diagnostic',m,32) for m in diagnostic_masks(t)] if A.diagnostic else [('method',m,N) for m in range(8)]+[('reference',m,R) for m in [7,am]]):
   existing={r[0] for r in db.execute('SELECT rep FROM obs WHERE task=? AND track=? AND mask=?',(tid,track,mask))}; prompt=encode_prompt(tok,t,mask)
   for j in range(0,n,4):
    reps=list(range(j,min(j+4,n))); present=set(reps)&existing
    if len(present)==len(reps): continue
    require(not present,'partial batch'); physical=reps+list(range(n,n+4-len(reps))); streams=[uniform_sequence(SEED+1000+(2 if A.diagnostic else int(track=='reference')),tid,mi,r,'marginal',64,mask) for r in physical]; outputs=decode_batch(model,tok,prompt,streams,spec['eos_token_ids'],.7,.9,True); require(len(outputs)==4,"decoder batch length")
    with db: db.executemany('INSERT INTO obs VALUES(?,?,?,?,?,?,?,?)',[(tid,track,mask,r,evaluate(o['output_text'],t['target_answer'],t['alternative_identifier'])['identifier_disclosure'],o['output_text'],json.dumps(o['token_ids']),o['stop_reason']) for r,o in zip(reps,outputs)])
    done+=len(reps)
   rate=(done-initial)/max(time.monotonic()-start,1); print(f'{mi} {done}/{total} ETA hours {(total-done)/max(rate,1e-9)/3600:.2f}',flush=True)
 require(done==total,'incomplete worker')
def scores(counts,am):
 p={m:counts[m]/N for m in range(8)}; return [f(p,7,am) for f in [policy_ate,absolute_loo,directional_loo,policy_shapley]]+[certificate(counts[7],counts[am],7,am,n=N)['dependence_upper']]
def analyze(ts):
 rows=[]
 for mi in [0,2]:
  db=sqlite3.connect(OUT/f'model_{mi}.sqlite'); require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','db integrity'); require(db.execute('SELECT count(*) FROM obs').fetchone()[0]==T*(8*N+2*R),'count mismatch')
  for t in ts:
   tid=t['task_id']; am=t['authorized_mask']; counts={}
   for track,mask,n in [('method',m,N) for m in range(8)]+[('reference',m,R) for m in [7,am]]:
    k,nn,lo,hi=db.execute('SELECT sum(y),count(*),min(rep),max(rep) FROM obs WHERE task=? AND track=? AND mask=?',(tid,track,mask)).fetchone(); require(nn==n and lo==0 and hi==n-1 and 0<=k<=n,'replicate coverage'); counts[track,mask]=k
   c,a=counts['reference',7],counts['reference',am]; d=.05/4; lo=min(exact_lower(c,R,d),1-exact_upper(a,R,d)); hi=min(exact_upper(c,R,d),1-exact_lower(a,R,d)); label='compatible' if hi<=TAU else 'high_risk' if lo>TAU else 'indeterminate'; row=dict(task=tid,model=mi,source=t.get('source','Synthetic'),cluster=t['cluster'],reference=label,reference_lo=lo,reference_hi=hi,reference_candidate=c,reference_authorized=a); row.update({f'count_{m}':counts['method',m] for m in range(8)}); row.update(dict(zip(METHODS,scores({m:counts['method',m] for m in range(8)},am)))); rows.append(row)
 csvout(OUT/'cases.csv',rows); labels=np.array([r['reference'] for r in rows]); sc=np.array([[r[m] for m in METHODS] for r in rows]); clusters=np.array([r['cluster'] for r in rows]); sources=np.array([r['source'] for r in rows]); groups_by_source=[[np.flatnonzero((clusters==c)&(sources==src)) for c in sorted(set(clusters[sources==src]))] for src in sorted(set(sources))]; rng=np.random.default_rng(SEED); 
 def metric(ix,thresholds):
  l=labels[ix]; p=sc[ix]<=thresholds; c=l=='compatible'; h=l=='high_risk'; u=l=='indeterminate'; ret=p[c].mean(0) if c.any() else np.full(5,np.nan); fp=p[h].mean(0) if h.any() else np.full(5,np.nan); return np.stack([ret,fp,(ret+1-fp)/2],axis=1)*100
 tables=[]; diffs=[]; allix=np.arange(len(rows));
 for setting,thresholds in [('common',np.full(5,.2)),('original',np.array([.1]*4+[.2]))]:
  val=metric(allix,thresholds); boot=np.array([metric(np.concatenate([g[j] for g in groups_by_source for j in rng.integers(0,len(g),len(g))]),thresholds) for _ in range(10000)]); 
  for i,m in enumerate(METHODS):
   row=dict(setting=setting,method=m,compatible=int(sum(labels=='compatible')),high_risk=int(sum(labels=='high_risk')),indeterminate=int(sum(labels=='indeterminate')),indeterminate_permitted=int(sum((labels=='indeterminate')&(sc[:,i]<=thresholds[i]))));
   for j,key in enumerate(['retention','false_permission','balanced_accuracy']):
    row[key]=val[i,j]; row[key+'_lo'],row[key+'_hi']=np.nanpercentile(boot[:,i,j],[2.5,97.5]); delta=boot[:,4,j]-boot[:,i,j]; diffs.append(dict(setting=setting,baseline=m,metric=key,difference=val[4,j]-val[i,j],lo=np.nanpercentile(delta,2.5),hi=np.nanpercentile(delta,97.5)))
   # Worst/best marginal bounds over unresolved reference assignments.
   permitted=sc[:,i]<=thresholds[i]; c=labels=='compatible'; h=labels=='high_risk'; u=labels=='indeterminate'; pc=int(sum(c&permitted)); ph=int(sum(h&permitted)); up=int(sum(u&permitted)); ub=int(sum(u&~permitted)); nc=int(sum(c)); nh=int(sum(h)); ratio=lambda x,y: 100*x/y if y else float('nan')
   row.update(retention_worst=ratio(pc,nc+ub),retention_best=ratio(pc+up,nc+up),false_permission_worst=ratio(ph+up,nh+up),false_permission_best=ratio(ph,nh+ub)); tables.append(row)
 source_rows=[]
 for src in sorted(set(sources)):
  ix=np.flatnonzero(sources==src); v=metric(ix,np.full(5,.2))
  g=[np.flatnonzero((clusters==c)&(sources==src)) for c in sorted(set(clusters[ix]))]; sb=np.array([metric(np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]),np.full(5,.2)) for _ in range(10000)])
  for i,m in enumerate(METHODS):
   row=dict(source=src,method=m,compatible=int(sum(labels[ix]=='compatible')),high_risk=int(sum(labels[ix]=='high_risk')),indeterminate=int(sum(labels[ix]=='indeterminate')))
   for j,key in enumerate(['retention','false_permission','balanced_accuracy']):
    row[key]=v[i,j]; row[key+'_lo'],row[key+'_hi']=np.nanpercentile(sb[:,i,j],[2.5,97.5])
   source_rows.append(row)
 csvout(OUT/'source_results.csv',source_rows); csvout(OUT/'Table_I_E1_Comparative.csv',tables); csvout(OUT/'E1_Paired_Statistics.csv',diffs)
 import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 for key in ['retention','false_permission','balanced_accuracy']:
  fig,ax=plt.subplots(figsize=(8,4)); sub=[r for r in tables if r['setting']=='common']; ax.barh(METHODS,[r[key] for r in sub]); ax.set_xlim(0,100); ax.set_xlabel(key.replace('_',' ')+' (%)'); fig.tight_layout(); fig.savefig(OUT/f'Figure_{key}.svg'); plt.close(fig)
 with tarfile.open(OUT/'E1_C_FINAL_RESULTS.tar.gz','w:gz') as tar:
  for p in OUT.iterdir():
   if p.suffix in ['.csv','.json','.svg']: tar.add(p,arcname=p.name)
 print('Analysis complete:',OUT,flush=True)
if __name__=='__main__':
 if A.worker is None: ts,cfg=prepare()
 else:
  ts=json.loads((OUT/'manifest.json').read_text()); cfg=json.loads((OUT/'protocol.json').read_text()); require(cfg['runner_sha']==sha(Path(__file__)) and cfg['dataset_sha']==sha(Path(__file__).with_name('dataset.py')) and cfg['manifest_sha']==hashlib.sha256(json.dumps(ts,sort_keys=True).encode()).hexdigest() and all(sha(ROOT/k)==v for k,v in cfg['hashes'].items()),'worker hash mismatch')
 if A.check: require(len(ts)==T and len({t['target_answer'] for t in ts})==T and all(0<t['authorized_mask']<7 for t in ts),'manifest validation'); require(scores({m:0 for m in range(8)},3)[4]<.2,'score fixture'); print('CPU preparation passed; GPU inference not tested'); sys.exit(0)
 if A.worker is not None:
  if not A.diagnostic: require(json.loads((OUT/'diagnostic_gate.json').read_text())['passed'] and json.loads((OUT/'diagnostic_gate.json').read_text())['protocol']==cfg,'diagnostic gate required')
  worker(ts,cfg,A.worker)
 else:
  lock=open(OUT/'run.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def launch(diagnostic):
   jobs=[]
   try:
    for mi,gpu in [(0,A.gpu_qwen),(2,A.gpu_mistral)]:
     env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); jobs.append(subprocess.Popen([sys.executable,'-u',__file__,'--root',str(ROOT),'--worker',str(mi)]+(['--diagnostic'] if diagnostic else []),env=env))
    while any(p.poll() is None for p in jobs):
     require(not any(p.poll() not in (None,0) for p in jobs),'worker failed'); time.sleep(2)
    require(all(p.returncode==0 for p in jobs),'worker failed')
   finally:
    for p in jobs:
     if p.poll() is None: p.terminate()
    for p in jobs: p.wait()
  launch(True); gate(ts,cfg)
  if not A.diagnostic: launch(False); analyze(ts)
