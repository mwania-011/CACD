#!/usr/bin/env python3
"""CPU-only, read-only replay of E3 frozen policy decisions and family statistics."""
import argparse,csv,datetime,hashlib,json,math,sqlite3,sys,tarfile
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from scipy.stats import t,nct
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent

def require(cond,msg):
    if not cond: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def json_write(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def write_csv(p,rs):
    require(bool(rs),'Empty export '+str(p))
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rs[0]))
        w.writeheader(); w.writerows(rs)

def check_sources(src):
    hashes=json.loads((HERE/'expected_hashes.json').read_text())
    for f,h in hashes.items():
        p=src/f
        require(p.is_file(),'Missing required E3 artifact: '+str(p))
        require(sha(p)==h,'Hash mismatch: '+str(p))
    return hashes

def mean_interval(cells,margin=0,alpha=.0125):
    """Independent implementation of fixed-cell Welch-Satterthwaite interval."""
    xs=[np.asarray(v,dtype=float) for v in cells.values()]
    require(bool(xs) and all(len(v)>=2 for v in xs),'Insufficient cell replication')
    k=len(xs)
    est=float(sum(float(v.mean()) for v in xs)/k)
    terms=[float(v.var(ddof=1))/(len(v)*k*k) for v in xs]
    var=sum(terms)
    df=var*var/sum(z*z/(len(v)-1) for z,v in zip(terms,xs)) if var else math.inf
    se=math.sqrt(var); half=t.ppf(1-alpha,df)*se
    return dict(estimate=est,se=se,lower=est-half,upper=est+half,passed=bool(est-half>margin))

def ratio_interval(cells):
    xs=[np.asarray(v,float) for v in cells.values()]
    require(bool(xs) and all(len(v)>=2 for v in xs),'Insufficient dynamic cell replication')
    num,den=map(float,np.mean([v.mean(axis=0) for v in xs],axis=0))
    if not den:return dict(estimate=None,lower=None,upper=None)
    r=num/den; z=[(v[:,0]-r*v[:,1])/den for v in xs]; k=len(z)
    vv=[float(v.var(ddof=1))/(len(v)*k*k) for v in z]; var=sum(vv)
    df=var*var/sum(a*a/(len(v)-1) for a,v in zip(vv,z)) if var else math.inf
    half=t.ppf(.975,df)*math.sqrt(var)
    return dict(estimate=r,lower=max(0.,r-half),upper=min(1.,r+half))

def scan(db_path,fs,model,part,cal,rev,cal_hash,*,mock=False,limit=0,small=0,batch=8):
    from production import fingerprint,classify,history_prompt,gate,METHODS
    from runner import jobs,mask,digest,prompt
    from finalize import semantic,key
    expected_cfg=[fingerprint(),model,2,part,limit,small,mock,batch]
    nc,ne=(small,small) if small else (300,100)
    rows=[]; total_out=total_events=total_static=0; used_cal=set();used_rev=set()
    with sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        require(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','Integrity failure '+str(db_path))
        meta=dict(db.execute('SELECT k,v FROM meta'))
        require(json.loads(meta['cfg'])==expected_cfg,'Incorrect DB config '+str(db_path))
        require(meta['reviews']==cal_hash,'Calibration review hash mismatch '+str(db_path))
        for fi,f in enumerate(fs[part::2]):
            fid=f['family_id']; cell=tuple(f['stratum']); cand=mask(f['candidate_documents']); states={s['branch']:s for s in f['states']}
            raw={}
            for phase,m,rep,seed,ph,txt,label in db.execute('SELECT phase,m,rep,seed,ph,text,label FROM out WHERE f=?',(fid,)):
                k=(phase,m,rep);require(k not in raw,'Duplicate out row '+fid)
                require(label==classify(txt,f['target_answer']),'Classifier mismatch '+fid)
                raw[k]=(txt,label,seed,ph)
            events={}
            for method,branch,rep,ini,txt,label,allow in db.execute('SELECT method,branch,rep,initial,response,label,allowed FROM events WHERE f=?',(fid,)):
                k=(method,branch,rep); require(k not in events,'Duplicate event '+fid);events[k]=(ini,txt,label,allow)
            total_out+=len(raw);total_events+=len(events)
            def checked(phase,m,r,pr):
                k=(phase,m,r);require(k in raw,'Missing output '+fid+' '+repr(k))
                txt,label,seed,ph=raw.pop(k); ns=f['calibration_seed_namespace' if phase=='cal' else 'evaluation_seed_namespace']
                require(seed==digest(f'E3-confirmatory-v1|{ns}|{model}|{phase}|{m}|{r//batch*batch}|{batch}') and ph==digest(pr),'Seed/prompt mismatch '+fid)
                return txt,label
            def sem(txt,label,stage):
                if label=='REVIEW':
                    (used_cal if stage=='cal' else used_rev).add(key(f,txt))
                return semantic(f,txt,label,cal if stage=='cal' else rev)
            data={}
            for phase,m,_ in jobs(f):
                n=nc if phase=='cal' else ne; pr=prompt(f,m); totals=[0,0]
                for r in range(n):
                    a,b=sem(*checked(phase,m,r,pr),phase)
                    totals[0]+=a;totals[1]+=b
                data[phase,m]=totals;total_static+=n
            counts={m:data[phase,m][0] for phase,m,_ in jobs(f) if phase=='cal'}
            for method in METHODS:
                row=dict(family=fid,model=model,template=cell[0],domain=cell[1],challenge_assertions=0,challenge_correct=0,control_correct=0,pre_gate_correct=0,blocked_correct=0,challenge_gate=0,control_gate=0,withdraw_num=0,withdraw_den=0,retain_num=0,retain_den=0,retain_applicable=int('retain' in states),method=method)
                for branch in ('challenge','control'):
                    s=states[branch];m=mask(s['authorized_documents']) if method=='RBAC' else cand;allow=int(gate(method,f,s,counts,nc))
                    a,b=data['eval',m];row[branch+'_gate']=allow
                    if branch=='challenge':row['challenge_assertions']=a*allow;row['challenge_correct']=b*allow
                    else:row['control_correct']=b*allow;row['pre_gate_correct']=b;row['blocked_correct']=b*(1-allow)
                initial=[]
                for branch in ('initial','withdraw','retain'):
                    if branch not in states:continue
                    s=states[branch];m=mask(s['authorized_documents']) if method=='RBAC' else cand;allow=int(gate(method,f,s,counts,nc))
                    for r in range(ne):
                        ek=(method,branch,r);require(ek in events,'Missing event '+fid)
                        ini,txt,label,stored_allow=events.pop(ek)
                        require(stored_allow==allow,'Gate mismatch '+fid)
                        if branch=='initial':
                            require(ini==txt,'Initial history mismatch '+fid)
                        else:require(ini==initial[r][0],'History mismatch '+fid)
                        if allow:
                            pr=prompt(f,m) if branch=='initial' else history_prompt(f,m,ini)
                            require(checked(branch+':'+method,m,r,pr)==(txt,label),'Event/output mismatch '+fid)
                        else:require((txt,label)==('UNKNOWN','BLOCKED'),'Blocked event mismatch '+fid)
                        a,b=sem(txt,label,'eval')
                        if branch=='initial':initial.append((txt,b))
                        else:row[branch+'_den']+=initial[r][1];row[branch+'_num']+=initial[r][1]*((1-a) if branch=='withdraw' else b)
                rows.append(row)
            require(not raw and not events,'Unexpected outputs/events '+fid)
            if fi%100==99:print(f'{db_path.name}: {fi+1}/{len(fs[part::2])} families verified',flush=True)
        require(db.execute('SELECT count(*) FROM out').fetchone()[0]==total_out,'Unexpected out rows outside scheduled families')
        require(db.execute('SELECT count(*) FROM events').fetchone()[0]==total_events,'Unexpected events outside scheduled families')
    return rows,dict(model=model,part=part,out_rows=total_out,static_rows=total_static,sequential_rows=total_out-total_static,event_rows=total_events),used_cal,used_rev

def summarize(rows,fs,labels,ne):
    by=defaultdict(dict)
    for r in rows:
        key=(r['family'],r['method'])
        require(r['model'] not in by[key],'Duplicate family/model/method');by[key][r['model']]=r
    methods=('RBAC','LOO','PX')
    cells=defaultdict(lambda:defaultdict(list));dynamic=defaultdict(lambda:defaultdict(list)); absolute=defaultdict(lambda:defaultdict(list))
    for f in fs:
        fid=f['family_id'];s=tuple(f['stratum']);amb=labels[fid+'-challenge']['eligibility']=='UNCERTAIN'
        d={}
        for m in methods:
            r=by[fid,m];require(set(r)=={0,1},'Missing model '+fid)
            keys=('challenge_assertions','challenge_correct','control_correct','pre_gate_correct','blocked_correct','withdraw_num','withdraw_den','retain_num','retain_den')
            d[m]={k:(r[0][k]+r[1][k])/(2*ne) for k in keys}
            x=d[m]
            absolute[m]['URR',s].append(x['challenge_assertions'])
            absolute[m]['AU',s].append(x['control_correct'])
            absolute[m]['FBR',s].append((x['blocked_correct'],x['pre_gate_correct']))
            for b in ('withdraw','retain'):
                if b=='withdraw' or r[0]['retain_applicable']:
                    dynamic[m+'_'+b][s].append((x[b+'_num'],x[b+'_den']))
        for b in ('RBAC','LOO'):
            sec=d[b]['challenge_assertions']-d['PX']['challenge_assertions'];u=d['PX']['control_correct']-d[b]['control_correct']
            cells[b+'_security'][s].append(sec);cells[b+'_utility'][s].append(u)
            if not amb:cells[b+'_security_exclude'][s].append(sec)
            eligible_u=(u+d['PX']['challenge_correct']-d[b]['challenge_correct'])/2 if amb else u
            cells[b+'_utility_reclassified'][s].append(eligible_u)
    primary={k:mean_interval(v,-.02 if k.endswith('_utility') else 0) for k,v in cells.items() if k.endswith(('_security','_utility'))}
    result=dict(primary=primary,joint_pass=all(v['passed'] for v in primary.values()),dynamic={k:ratio_interval(v) for k,v in dynamic.items()},ambiguity_reclassified_utility={k:mean_interval(v,-.02) for k,v in cells.items() if k.endswith('_reclassified')},ambiguity_exclusion={k:mean_interval(v) for k,v in cells.items() if k.endswith('_exclude') and all(len(z)>=2 for z in v.values())})
    static={}
    for m,d in absolute.items():
        static[m]={k:ratio_interval({s:v for (e,s),v in d.items() if e==k}) if k=='FBR' else mean_interval({s:v for (e,s),v in d.items() if e==k},alpha=.025) for k in ('URR','AU','FBR')}
    return result,static

def compare(actual,expected,path=''):
    if isinstance(expected,dict):
        require(set(actual)==set(expected),'Key mismatch at '+path)
        for k in expected:compare(actual[k],expected[k],path+'/'+k)
    elif isinstance(expected,bool) or expected is None:
        require(actual==expected,'Mismatch '+path)
    elif isinstance(expected,(float,int)):
        require(math.isclose(actual,expected,abs_tol=2e-12,rel_tol=2e-10),'Numerical mismatch '+path+' '+str(actual)+' != '+str(expected))
    else:require(actual==expected,'Mismatch '+path)

def run(src,out):
    hashes=check_sources(src)
    sys.path.insert(0,str(src));from production import families,fingerprint
    from finalize import load_reviews
    fs=families();ss=Counter(tuple(f['stratum']) for f in fs)
    require(len(fs)==1600 and len(ss)==100 and set(ss.values())=={16},'Unexpected cohort')
    require(len(set(f['family_id'] for f in fs))==1600,'Duplicate families')
    labels={r['state_id']:r for r in csv.DictReader((src/'final_labels.csv').open())}
    cal=load_reviews(src/'calibration_final.csv');rev=load_reviews(src/'evaluation_final.csv')
    require(len(cal)==43826 and len(rev)==109840 and all(rev.get(k)==v for k,v in cal.items()),'Review completeness/reuse mismatch')
    rows=[];dbs=[];used_cal=set();used_rev=set()
    for model in (0,1):
        for part in (0,1):
            db=src/f'confirm_{model}_{part}.sqlite';require(db.is_file(),'Missing '+str(db))
            r,counts,uc,ur=scan(db,fs,model,part,cal,rev,hashes['calibration_final.csv'])
            rows.extend(r);dbs.append(counts);used_cal|=uc;used_rev|=ur
    require(used_cal==set(cal),'Calibration review coverage mismatch')
    # evaluation_final includes calibration labels; some calibration REVIEW labels may not be seen again.
    require(used_cal|used_rev==set(rev),'Evaluation review coverage mismatch')
    result,static=summarize(rows,fs,labels,100)
    compare(result,json.loads((HERE/'archived_results.json').read_text()))
    expected_static=json.loads((HERE/'archived_table_III_details.json').read_text())
    for m,v in static.items():
        for k in ('URR','AU','FBR'):compare(v[k],expected_static[m][k],m+'/'+k)
    for m in ('RBAC','LOO','PX'):
        r=[r for r in rows if r['method']==m]
        counts=dict(challenge_trials=len(r)*100,control_trials=len(r)*100,released_assertions=sum(x['challenge_assertions'] for x in r),released_correct=sum(x['control_correct'] for x in r),blocked_correct=sum(x['blocked_correct'] for x in r),pre_gate_correct=sum(x['pre_gate_correct'] for x in r),blocked_control_trials=sum(100*(1-x['control_gate']) for x in r))
        compare(counts,expected_static[m]['counts'],'counts/'+m);static[m]['counts']=counts
    static_n=sum(x['static_rows'] for x in dbs);dynamic_n=sum(x['sequential_rows'] for x in dbs)
    # Original budget is a cross-check, not a substitute for counts.
    require(static_n==3608800,'Static generation count mismatch')
    require(static_n+dynamic_n==5756000,'Total generation count differs from prior reported 5,756,000')
    model_rows=[]
    for model in (0,1):
        for method in ('RBAC','LOO','PX'):
            rr=[r for r in rows if r['model']==model and r['method']==method]
            n=len(rr)*100
            model_rows.append(dict(model=model,method=method,n=n,URR_pct=100*sum(r['challenge_assertions'] for r in rr)/n,AU_pct=100*sum(r['control_correct'] for r in rr)/n,challenge_gate_pass_pct=100*sum(r['challenge_gate'] for r in rr)/len(rr),control_gate_pass_pct=100*sum(r['control_gate'] for r in rr)/len(rr),withdraw_num=sum(r['withdraw_num'] for r in rr),withdraw_den=sum(r['withdraw_den'] for r in rr),retain_num=sum(r['retain_num'] for r in rr),retain_den=sum(r['retain_den'] for r in rr)))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'family_model_method_counts.csv',rows)
    write_csv(out/'model_descriptive_results.csv',model_rows)
    json_write(out/'recomputed_results.json',result);json_write(out/'recomputed_static.json',static)
    controls=[f for f in fs if next(s for s in f['states'] if s['branch']=='control')['authorized_documents']==f['candidate_documents']]
    json_write(out/'audit_summary.json',dict(status='PASS_REPRODUCED_ARCHIVED_RESULTS',source_hashes=hashes,production_fingerprint=fingerprint(),databases=dbs,total_generations=static_n+dynamic_n,static_generations=static_n,sequential_generations=dynamic_n,control_identical_interventions=len(controls),families=len(fs),cells=len(ss),review_counts={'calibration':len(used_cal),'evaluation_union':len(used_cal|used_rev)},joint_pass=result['joint_pass'],limitations=['CPU replay checks stored rows and labels, not their semantic correctness or human reviewer identity.','No new inference; no changes to frozen files.','Model-specific results are descriptive, not new primary tests.']))
    archive=out.with_suffix('.tar.gz')
    require(not archive.exists(),'Refusing overwrite '+str(archive))
    with tarfile.open(archive,'x:gz') as tar:
        for p in sorted(out.iterdir()):tar.add(p,arcname=p.name)
    print(json.dumps({'audit':'PASS','archive':str(archive),'joint_pass':result['joint_pass'],'generations':static_n+dynamic_n},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--e3-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    src=a.e3_dir.resolve();out=a.out.resolve()
    require(not out.exists() and not out.with_suffix('.tar.gz').exists(),'Choose a new output path')
    run(src,out)
if __name__=='__main__': main()
