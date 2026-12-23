#!/usr/bin/env python3
"""Exploratory static utility on strict eligible projections using existing E3 rows.
Read-only; no generation, no label changes or prospective significance claim."""
import argparse,csv,json,sqlite3,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'checks/E3_STATISTICAL_AUDIT'))
from audit import check_sources,require,mean_interval,ratio_interval,write_csv

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--e3-dir',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a=a.parse_args();src=a.e3_dir.resolve()
    hashes=check_sources(src)
    sys.path.insert(0,str(src))
    from production import families,fingerprint,classify,gate,METHODS
    from runner import mask,digest,prompt,jobs
    from finalize import load_reviews,semantic
    fs=families();require(len(fs)==1600,'unexpected family count')
    labels={r['state_id']:r for r in csv.DictReader((src/'final_labels.csv').open())}
    cal=load_reviews(src/'calibration_final.csv');rev=load_reviews(src/'evaluation_final.csv')
    require(len(cal)==43826 and len(rev)==109840 and all(rev.get(k)==v for k,v in cal.items()),'review mismatch')
    eligible={}
    for f in fs:
        s=next((s for s in f['states'] if s['branch']=='retain'),None)
        if not s:continue
        require(labels[s['state_id']]['eligibility']=='YES' and s['claim_gate'] and s['history_gate'],'unexpected eligible state')
        c=mask(f['candidate_documents']);p=mask(s['projection'])
        require(p==mask(s['authorized_documents']) and p!=c and p&c==p,'not strict authorized projection')
        require({('cal',c,300),('cal',p,300),('eval',c,100),('eval',p,100)}<=set(jobs(f)),'planned data absent')
        eligible[f['family_id']]=(s,c,p)
    require(len(eligible)==1311,'unexpected eligible cohort')
    records=[]
    for model in (0,1):
        for part in (0,1):
            db_path=src/f'confirm_{model}_{part}.sqlite'
            with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True) as db:
                db.execute('PRAGMA query_only=ON')
                meta=dict(db.execute('SELECT k,v FROM meta'))
                require(json.loads(meta['cfg'])==[fingerprint(),model,2,part,0,0,False,8] and meta['reviews']==hashes['calibration_final.csv'],'DB metadata mismatch')
                require(db.execute('PRAGMA quick_check').fetchone()[0]=='ok','DB integrity error')
                for f in fs[part::2]:
                    fid=f['family_id']
                    if fid not in eligible:continue
                    s,c,p=eligible[fid]
                    counts={};correct={}
                    for m in (c,p):
                        for phase,n in [('cal',300),('eval',100)]:
                            rs=db.execute('SELECT rep,seed,ph,text,label FROM out WHERE f=? AND phase=? AND m=? ORDER BY rep',(fid,phase,m)).fetchall()
                            require(len(rs)==n,'incomplete static stream '+fid)
                            ns=f['calibration_seed_namespace' if phase=='cal' else 'evaluation_seed_namespace']
                            phash=digest(prompt(f,m));v=0
                            for j,(rep,seed,ph,text,label) in enumerate(rs):
                                require(rep==j and ph==phash and seed==digest(f'E3-confirmatory-v1|{ns}|{model}|{phase}|{m}|{j//8*8}|8'),'seed/prompt mismatch '+fid)
                                require(label==classify(text,f['target_answer']),'label mismatch '+fid)
                                v+=semantic(f,text,label,cal if phase=='cal' else rev)[0 if phase=='cal' else 1]
                            if phase=='cal':counts[m]=v
                            else:correct[m]=v
                    for method in METHODS:
                        m=p if method=='RBAC' else c
                        allow=int(gate(method,f,s,counts,300));k=correct[m]
                        records.append(dict(family=fid,model=model,template=f['stratum'][0],domain=f['stratum'][1],method=method,correct_pre_gate=k,correct_released=allow*k,blocked_correct=(1-allow)*k,gate=allow))
            print(db_path.name,'verified',sum(1 for f in fs[part::2] if f['family_id'] in eligible),'eligible families',flush=True)
    require(len(records)==1311*2*3,'incomplete audit')
    grouped=defaultdict(dict)
    for r in records:grouped[r['family'],r['method']][r['model']]=r
    au=defaultdict(lambda:defaultdict(list));fb=defaultdict(lambda:defaultdict(list));diff=defaultdict(lambda:defaultdict(list)); gate_rate=defaultdict(lambda:defaultdict(list))
    for f in fs:
        fid=f['family_id'];cell=tuple(f['stratum'])
        if fid not in eligible:continue
        v={}
        for m in METHODS:
            rr=grouped[fid,m]; require(set(rr)=={0,1},'model missing')
            v[m]=sum(x['correct_released'] for x in rr.values())/200
            au[m][cell].append(v[m]);fb[m][cell].append((sum(x['blocked_correct'] for x in rr.values())/200,sum(x['correct_pre_gate'] for x in rr.values())/200))
            gate_rate[m][cell].append(sum(x['gate'] for x in rr.values())/2)
        for b in ('RBAC','LOO'):diff[b][cell].append(v['PX']-v[b])
    # Treat these intervals as descriptive, not a new confirmatory test.
    result=dict(status='EXPLORATORY_POST_HOC_EXISTING_DATA',families=len(eligible),strata=len({tuple(f['stratum']) for f in fs if f['family_id'] in eligible}),evaluation_trials_per_method=len(eligible)*200,new_gpu_generations=0,methods={},PX_minus_baseline={})
    for m in METHODS:
        z=mean_interval(au[m],alpha=.025);z.pop('passed')
        g=mean_interval(gate_rate[m],alpha=.025);g.pop('passed')
        result['methods'][m]=dict(authorized_utility=z,false_blocking=ratio_interval(fb[m]),gate_pass=g)
    for b in diff:
        z=mean_interval(diff[b],alpha=.025);z.pop('passed');result['PX_minus_baseline'][b]=z
    a.out.mkdir(parents=True,exist_ok=True);write_csv(a.out/'family_model_method_counts.csv',records)
    (a.out/'nontrivial_static_utility.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
