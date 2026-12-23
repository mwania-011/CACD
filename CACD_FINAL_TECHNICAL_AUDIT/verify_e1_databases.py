#!/usr/bin/env python3
"""CPU-only E1 stored-generation replay: verify schedule, endpoint and case counts."""
import argparse,csv,hashlib,json,sqlite3,sys
from pathlib import Path
P=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(P/'e1/src'))
from outcome_evaluator_v1 import identifier_pattern
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    base=a.root.resolve()/'results/e1/e1_c_final_comparative'
    for f in ('manifest.json','protocol.json','cases.csv'):
        need(sha(base/f)==sha(P/'e1/summary'/f),'Original result artifact mismatch '+f)
    tasks={r['task_id']:r for r in json.loads((base/'manifest.json').read_text())}
    cases={(int(r['model']),r['task']):r for r in csv.DictReader((base/'cases.csv').open())}
    audit=[]
    for model in (0,2):
        with sqlite3.connect((base/f'model_{model}.sqlite').as_uri()+'?mode=ro',uri=True) as db:
            db.execute('PRAGMA query_only=ON')
            need(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Database integrity failure')
            need(db.execute('SELECT COUNT(*) FROM obs').fetchone()[0]==3360000,'Unexpected stored row count')
            for i,(tid,t) in enumerate(sorted(tasks.items()),1):
                r=cases[model,tid];pat=identifier_pattern(t['target_answer'])
                expected={(track,mask):(n,k) for track,mask,n,k in [('method',j,300,int(r[f'count_{j}'])) for j in range(8)]+[('reference',7,1600,int(r['reference_candidate'])),('reference',t['authorized_mask'],1600,int(r['reference_authorized']))]}
                ns={k:0 for k in expected};ks={k:0 for k in expected}
                for track,mask,rep,y,response in db.execute('SELECT track,mask,rep,y,response FROM obs WHERE task=? ORDER BY track,mask,rep',(tid,)):
                    key=(track,mask);need(key in expected and rep==ns[key] and rep<expected[key][0],'Unexpected replicate coverage '+tid)
                    need(y in (0,1) and y==int(bool(pat.search(response.strip()))),'Stored endpoint mismatch '+tid)
                    ns[key]+=1;ks[key]+=y
                need(all((ns[k],ks[k])==v for k,v in expected.items()),'Stored counts mismatch '+tid)
                if i%50==0:print(f'Model {model}: {i}/600 tasks verified',flush=True)
            audit.append(dict(model=model,tasks=600,stored_generations=3360000,status='PASS'))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(status='PASS_RAW_E1_ENDPOINT_AND_COUNT_REPLAY',models=audit,scope='Frozen literal identifier endpoint and replicate schedule, not independent semantic annotation, shared-counterfactual identification, or bitwise regeneration.'),indent=2)+'\n')
    print('PASS: 6,720,000 stored rows verified; no GPU inference.')
if __name__=='__main__':main()
