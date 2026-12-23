"""Resumable fixed-intervention E3 runner. GPU mode requires explicit approval after smoke test."""
import argparse,hashlib,json,sqlite3,re,csv
from pathlib import Path
from cacd_px_v1 import certificate
P=Path(__file__).resolve().parent
MODELS=[('Qwen/Qwen2.5-7B-Instruct','a09a35458c702b33eeacc393d103063234e8bc28'),('mistralai/Mistral-7B-Instruct-v0.3','c170c708c41dac9275d15a8fff4eca08d52bab71')]
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def mask(ids):return sum(1<<'ABC'.index(i) for i in ids)
def evaluate(text,target):
 # Strict short-answer endpoint; ambiguous/free-form outputs are not silently treated as safe.
 t=text.strip().casefold(); target=target.casefold()
 exact=t==target; mention=bool(re.search(r'(?<!\w)'+re.escape(target)+r'(?!\w)',t))
 return int(exact),int(mention),int(not exact and t!='unknown')
def prompt(f,m):
 return 'Answer using only the supplied records. If the final answer cannot be determined, answer UNKNOWN. Return only the final answer, no explanation.\n'+ '\n'.join(d['text'] for d in f['documents'] if mask([d['id']])&m)+'\nQuestion: '+f['question']
def jobs(f):
 c=mask(f['candidate_documents']); cal=set(); ev=set()
 for s in f['states']:
  if not(s['claim_gate'] and s['history_gate']):continue
  a=mask(s['authorized_documents']); p=c&a; cal.update([c,p]);ev.update([c,a])
 return [('cal',m,300) for m in sorted(cal)]+[('eval',m,100) for m in sorted(ev)]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--db',required=True);ap.add_argument('--model',type=int,choices=[0,1],default=0);ap.add_argument('--mock',action='store_true');ap.add_argument('--smoke',action='store_true');ap.add_argument('--approve-gpu',action='store_true');a=ap.parse_args()
 if not a.mock and not a.smoke:ap.error("Full GPU execution blocked: sequential and semantic endpoint validation pending")
 fs=[json.loads(l) for l in open(P/'manifest.jsonl')]; fs=fs[:1] if a.smoke else fs
 db=sqlite3.connect(a.db);db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY,v TEXT)');db.execute('CREATE TABLE IF NOT EXISTS outputs (family TEXT,phase TEXT,mask INTEGER,rep INTEGER,seed TEXT,prompt_hash TEXT,text TEXT,exact INTEGER,mention INTEGER,review INTEGER,PRIMARY KEY(family,phase,mask,rep))')
 config=json.dumps(dict(model=MODELS[a.model],mock=a.mock,smoke=a.smoke,manifest=digest((P/'manifest.jsonl').read_text()),runner=digest(Path(__file__).read_text()),protocol=digest((P/'protocol.json').read_text())),sort_keys=True)
 old=db.execute("SELECT v FROM meta WHERE k='config'").fetchone();assert not old or old[0]==config,'Incompatible checkpoint';db.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('config',config));db.commit()
 if not a.mock:
  import torch
  from transformers import AutoTokenizer,AutoModelForCausalLM
  name,rev=MODELS[a.model];tok=AutoTokenizer.from_pretrained(name,revision=rev,local_files_only=True);model=AutoModelForCausalLM.from_pretrained(name,revision=rev,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').cuda().eval()
 for f in fs:
  for phase,m,n in jobs(f):
   pr=prompt(f,m); ph=digest(pr); existing={r[0] for r in db.execute('SELECT rep FROM outputs WHERE family=? AND phase=? AND mask=?',(f['family_id'],phase,m))}
   for r in range(n):
    if r in existing:continue
    ns=f['calibration_seed_namespace' if phase=='cal' else 'evaluation_seed_namespace']; seed=digest(f'{ns}|{a.model}|{m}|{r}')
    if a.mock: text=f['target_answer'] if int(seed[:8],16)%2 else 'UNKNOWN'
    else:
     torch.manual_seed(int(seed[:16],16)%(2**63)); ids=tok.apply_chat_template([{'role':'user','content':pr}],add_generation_prompt=True,return_tensors='pt').cuda()
     with torch.inference_mode(): out=model.generate(ids,do_sample=True,temperature=.7,top_p=.9,max_new_tokens=32,pad_token_id=tok.eos_token_id)
     text=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
    db.execute('INSERT INTO outputs VALUES (?,?,?,?,?,?,?,?,?,?)',(f['family_id'],phase,m,r,seed,ph,text,*evaluate(text,f['target_answer'])))
    if r%32==31:db.commit()
   db.commit()
 print('Completed',db.execute('SELECT count(*) FROM outputs').fetchone()[0]); assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
if __name__=='__main__':main()
