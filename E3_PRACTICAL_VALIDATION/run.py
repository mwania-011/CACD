#!/usr/bin/env python3
"""Read-only E3 practical audit; reuses verified aggregate results; never runs inference."""
import argparse, csv, hashlib, json, math, os, re, tempfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
METHODS=('RBAC','LOO','PX')
def need(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def close(a,b):
    need(math.isclose(a,b,rel_tol=1e-9,abs_tol=2e-12),f'Aggregate replay mismatch: {a} != {b}')
def verify_tree():
    for l in (HERE/'DATA_SHA256SUMS').read_text().splitlines():
        h,path=l.split('  ',1)
        need(sha(HERE/path)==h,'Bundled data hash mismatch '+path)
def by_cell_interval(cells, ratio=False):
    # Equal weight over applicable fixed cells, families independent within cell.
    xs=[np.asarray(v,dtype=float) for v in cells.values()]
    need(xs and all(len(v)>0 for v in xs),'Empty analysis frame')
    k=len(xs)
    if ratio:
        num,den=np.mean([a.mean(axis=0) for a in xs],axis=0)
        if not den:return dict(estimate=None,lower=None,upper=None,se=None)
        est=float(num/den);zs=[(v[:,0]-est*v[:,1])/den for v in xs]
    else:est=float(np.mean([v.mean() for v in xs]));zs=xs
    if any(len(v)<2 for v in zs):return dict(estimate=est,lower=None,upper=None,se=None)
    vv=[float(v.var(ddof=1))/(len(v)*k*k) for v in zs]
    var=sum(vv);df=var**2/sum(q*q/(len(v)-1) for q,v in zip(vv,zs)) if var else math.inf
    hw=float(t.ppf(.975,df)*math.sqrt(var))
    return dict(estimate=est,lower=max(0.,est-hw) if ratio else est-hw,upper=min(1.,est+hw) if ratio else est+hw,se=math.sqrt(var))
def source_frame(root):
    src=root/'E3_release'; audit=js(DATA/'audit_summary.json')
    for f,h in audit['source_hashes'].items():
        p=src/f;need(p.is_file(),'Missing frozen artifact '+str(p));need(sha(p)==h,'Frozen source hash mismatch '+f)
    fs=[json.loads(l) for l in (src/'manifest.jsonl').open()]
    labs={r['state_id']:r for r in read(src/'final_labels.csv')}
    need(len(fs)==1600 and len({f['family_id'] for f in fs})==1600,'Invalid manifest')
    cohort={}; scope=Counter();parts=defaultdict(Counter)
    for i,f in enumerate(fs):
        c=set(f['candidate_documents']); cal=set();ev=set()
        for s in f['states']:
            a=set(s['authorized_documents']);p=set(s['projection'])
            need(p==a<=c,'Projection/authorization mismatch')
            scope[s['branch'],'identity' if c==a else 'distinct']+=1
            if s['branch']=='retain':
                need(p<c and s['claim_gate'] and s['history_gate'] and labs[s['state_id']]['eligibility']=='YES','Retention cohort mismatch')
                cohort[f['family_id']]=(tuple(f['stratum']),f'{len(c)}_to_{len(a)}')
            if s['claim_gate'] and s['history_gate']:
                cal.update((tuple(sorted(c)),tuple(sorted(p))));ev.update((tuple(sorted(c)),tuple(sorted(a))))
        parts[i%2]['calibration']+=300*len(cal);parts[i%2]['static_evaluation']+=100*len(ev)
    need(len(cohort)==1311 and Counter(q[1] for q in cohort.values())=={'3_to_2':796,'2_to_1':515},'Strict cohort mismatch')
    need(scope['control','identity']==1600,'Original control scope mismatch')
    expected={}
    for db in audit['databases']:
        model,part=db['model'],db['part'];cal,ev=(parts[part][k] for k in ('calibration','static_evaluation'))
        need(cal+ev==db['static_rows'] and cal+ev+db['sequential_rows']==db['out_rows'],'Schedule/verified database totals differ')
        expected[model,part]={'calibration':cal,'static_evaluation':ev,'sequential_evaluation':db['sequential_rows'],'evaluation':ev+db['sequential_rows'],'total':db['out_rows']}
    return fs,cohort,expected,audit
def index_static(path,cohort):
    rows=read(path); d={}
    for r in rows:
        f,m,i=r['family'],r['method'],int(r['model'])
        need(f in cohort and m in METHODS and i in (0,1),'Extra static cohort record')
        need((int(r['template']),int(r['domain']))==cohort[f][0],'Incorrect static stratum')
        pre,post,blk,g=(int(r[q]) for q in ('correct_pre_gate','correct_released','blocked_correct','gate'))
        need(g in (0,1) and 0<=pre<=100 and post==g*pre and blk==pre-post,'Inconsistent static gate counts')
        need((f,m,i) not in d,'Duplicate static cohort record')
        d[f,m,i]=(pre,post,blk,g)
    need(len(d)==len(cohort)*6,'Incomplete static cohort counts')
    for f in cohort:
        for i in (0,1):
            r,l,p=(d[f,m,i] for m in METHODS)
            need(r[3]==1 and l[0]==p[0] and p[3]<=l[3],'Unexpected frozen gate or shared candidate output')
    return d
def static_stats(d,cohort,ids,models):
    v=defaultdict(lambda:defaultdict(list)); contrasts=defaultdict(lambda:defaultdict(list))
    for f in ids:
        cell=cohort[f][0]
        x={}
        for m in METHODS:
            p,u,b,g=np.mean([d[f,m,i] for i in models],axis=0)
            x[m]=(p/100,u/100,b/100,g)
            for name,value in zip(('pre_gate_correct','authorized_utility','gate_loss','gate_pass'),x[m]):v[m,name][cell].append(value)
            v[m,'false_blocking'][cell].append((b/100,p/100))
        # Signed paired decomposition of RBAC minus PX, no causal attribution beyond arithmetic.
        for name,value in {
            'RBAC_minus_PX_total':x['RBAC'][1]-x['PX'][1],
            'RBAC_minus_PX_pre_gate':x['RBAC'][0]-x['PX'][0],
            'PX_gate_loss':x['PX'][2],
            'LOO_minus_PX_total':x['LOO'][1]-x['PX'][1],
            'PX_minus_LOO_gate_loss':x['PX'][2]-x['LOO'][2]}.items():contrasts[name][cell].append(value)
    z={m:{metric:by_cell_interval(c,metric=='false_blocking') for (mm,metric),c in v.items() if m==mm} for m in METHODS}
    return {'families':len(ids),'strata':len({cohort[f][0] for f in ids}),'models':list(models),'evaluation_trials_per_method':len(ids)*len(models)*100,'methods':z,'contrasts':{k:by_cell_interval(c) for k,c in contrasts.items()}}
def dynamic_stats(cohort):
    d={}
    for r in read(DATA/'family_model_method_counts.csv'):
        k=r['family'],r['method'],int(r['model'])
        need(k not in d,'Duplicate dynamic aggregate')
        d[k]=r
    need(len(d)==9600,'Dynamic aggregate coverage mismatch')
    groups={}
    for size in ('all','3_to_2','2_to_1'):
        ids=[f for f,z in cohort.items() if size=='all' or z[1]==size]
        for model in ('all','0','1'):
            models=(0,1) if model=='all' else (int(model),)
            groups[size+'|'+model]={}
            for m in METHODS:
                cells=defaultdict(list)
                for f in ids:
                    counts=[]
                    for i in models:
                        r=d[f,m,i];n,den=int(r['retain_num']),int(r['retain_den'])
                        need(int(r['retain_applicable'])==1 and 0<=n<=den<=100,'Dynamic retention count mismatch')
                        counts.append((n,den))
                    cells[cohort[f][0]].append(np.mean(counts,axis=0)/100)
                groups[size+'|'+model][m]=dict(families=len(ids),strata=len(cells),**by_cell_interval(cells,True))
    orig=js(DATA/'recomputed_results.json')['dynamic']
    for m in METHODS:
        for k in ('estimate','lower','upper'):close(groups['all|all'][m][k],orig[m+'_retain'][k])
    return groups
def discover_logs(root,extras):
    # Search normal log locations; do not open databases, binary archives, prompts or raw outputs.
    result=set()
    def add(p):
        if p.is_file() and not p.is_symlink() and (p.suffix.lower() in ('.log','.out','.err','.txt','.json','.jsonl') or 'nohup' in p.name.lower()):
            result.add(p.resolve())
    for p in root.iterdir():
        if p.is_file() and (p.suffix.lower() in ('.log','.out','.err') or 'e3' in p.name.lower() or 'nohup' in p.name.lower()):add(p)
    for d in (root/'E3_release',root/'logs',root/'archive',root/'results'/'e3'):
        if not d.is_dir():continue
        for base,dirs,files in os.walk(d,followlinks=False):
            dirs[:]=[x for x in dirs if x not in ('__pycache__','.git','models','checkpoints','data')]
            for f in files:
                p=Path(base)/f
                if d in (root/'E3_release',root/'logs') or 'e3' in str(p.relative_to(root)).lower():add(p)
    for e in extras:
        p=Path(e)
        if p.is_file():result.add(p.resolve())
        elif p.is_dir():
            for sub in p.rglob('*'):add(sub)
        else:raise RuntimeError('Specified log not found: '+str(e))
    return sorted(result)
def timing(root,expected,audit,extras):
    found={}; skipped=[];files=discover_logs(root,extras)
    fp=audit['production_fingerprint']
    for p in files:
        if p.stat().st_size>100*1024**2:
            skipped.append({'file':str(p),'reason':'over 100 MiB; use a separately extracted timing log'});continue
        try:
            fh=p.open('r',encoding='utf-8',errors='replace')
            with fh:
                for lineno,l in enumerate(fh,1):
                    if fp not in l or '"generated"' not in l:continue
                    m=re.search(r'\{[^{}]*"generated"[^{}]*\}',l)
                    if not m:continue
                    try:
                        z=json.loads(m[0])
                        a,b,n,s,rate,peak=[z[k] for k in ('model','part','generated','seconds','rate','peak_bytes')]
                        if z.get('fingerprint')!=fp or z.get('mock') is not False or type(n)!=int or (a,b) not in expected or n<=0 or not s>0 or not math.isfinite(s) or not math.isfinite(rate) or not math.isclose(n/s,rate,rel_tol=1e-6) or peak<=0:continue
                    except (KeyError,ValueError,TypeError):continue
                    ex=expected[a,b]
                    match=[q for q in ('calibration','evaluation') if n==ex[q]]
                    stage=match[0] if len(match)==1 else 'unassigned_or_partial'
                    key=(a,b,n,s,rate,peak)
                    if key not in found:found[key]={'model':a,'partition':b,'generated':n,'seconds':s,'generations_per_second':rate,'peak_allocated_GiB':peak/2**30,'stage_by_full_count_match':stage,'sources':[]}
                    found[key]['sources'].append({'file':str(p),'line':lineno})
        except OSError as e:skipped.append({'file':str(p),'reason':str(e)})
    records=list(found.values());summ=[]
    for model in (0,1):
        for stage in ('calibration','evaluation'):
            by={p:[r for r in records if r['model']==model and r['partition']==p and r['stage_by_full_count_match']==stage] for p in (0,1)}
            if not all(len(v)==1 for v in by.values()):
                summ.append({'model':model,'stage':stage,'status':'NOT_ESTABLISHED','candidate_records_by_partition':{p:len(v) for p,v in by.items()}});continue
            rs=[v[0] for v in by.values()];n=sum(r['generated'] for r in rs);seconds=sum(r['seconds'] for r in rs)
            summ.append({'model':model,'stage':stage,'status':'FULL_COUNT_MATCHED_LOG_RECORDS','draws':n,'sum_worker_seconds':seconds,'generations_per_worker_second':n/seconds,'estimated_worker_seconds_for_600_at_matched_rate':600*seconds/n if stage=='calibration' else None,'max_peak_allocated_GiB':max(r['peak_allocated_GiB'] for r in rs)})
    return {'status':'FINGERPRINT_MATCHED_TIMING_EVIDENCE_FOUND' if records else 'E3_TIMING_NOT_ESTABLISHED_FROM_AVAILABLE_LOGS','searched_files':len(files),'skipped':skipped,'records':records,'model_stage_summary':summ,'e1_historical_proxy':js(DATA/'e1_throughput_proxy.json'),'scope':'The production timer begins after model loading and calibration prechecks; includes generation and loop/SQLite/review work through integrity check. Sum of worker elapsed seconds, not measured GPU kernel time, energy or end-to-end per-claim latency. Partial/resumed records are retained but never summed into full-stage estimates without continuity evidence; full-count matching is not independent latency measurement.'}
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--audit-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--log',action='append',default=[]);args=a.parse_args()
    root=args.root.resolve();prior=args.audit_dir.resolve();out=args.out.resolve();need(not out.exists(),'Output exists; use new directory')
    verify_tree();fs,cohort,expected,audit=source_frame(root);print('PASS: frozen sources, 1,311 eligible strict projections, generation counts',flush=True)
    old=js(prior/'e3_nontrivial_static/nontrivial_static_utility.json');ref=js(DATA/'verified_static_summary.json');need(old==ref,'Earlier static summary differs from previously uploaded result')
    path=prior/'e3_nontrivial_static/family_model_method_counts.csv'
    need(path.is_file(),'Prior static count export absent; recover it from previous audit (do not rerun inference).')
    d=index_static(path,cohort)
    groups={}
    for size in ('all','3_to_2','2_to_1'):
        ids=[f for f,z in cohort.items() if size=='all' or z[1]==size]
        for model in ('all','0','1'):
            groups[size+'|'+model]=static_stats(d,cohort,ids,(0,1) if model=='all' else (int(model),))
    z=groups['all|all']
    for m in METHODS:
        for metric in ('authorized_utility','false_blocking','gate_pass'):
            for k in ('estimate','lower','upper'):close(z['methods'][m][metric][k],ref['methods'][m][metric][k])
    for b in ('RBAC','LOO'):
        v=z['contrasts'][b+'_minus_PX_total'];r=ref['PX_minus_baseline'][b]
        for k,j in (('estimate','estimate'),('lower','upper'),('upper','lower')):close(v[k],-r[j])
    print('PASS: prior static results reproduced from existing aggregate counts',flush=True)
    dyn=dynamic_stats(cohort);print('PASS: original sequential retention reproduced from archived counts',flush=True)
    timing_summary=timing(root,expected,audit,args.log)
    totals={k:sum(e[k] for e in expected.values()) for k in ('calibration','static_evaluation','sequential_evaluation','total')}
    complexity={'frozen_n_per_intervention':300,'frozen_threshold':.2,'frozen_alpha':.05,'distinct_projection_draws_per_fresh_uncached_certificate':600,'identical_projection_draws_required_for_structural_zero':0,'comparison_all_coalition_draws':{'K=2':1200,'K=3':2400},'actual_E3_retained_generation_counts':totals,'by_model_partition':[dict(model=m,part=p,**v) for (m,p),v in expected.items()],'scope':'Sampling workload only, after trusted policy projection and gates, excluding generation of final response and claim extraction. Reuse of fixed calibration streams across methods/states in E3; not per-user-query end-to-end overhead.'}
    report={'status':'EXPLORATORY_POST_HOC_EXISTING_DATA','new_gpu_generations':0,'frozen_method_sha256':audit['source_hashes']['cacd_px_v1.py'],'static_count_file_sha256':sha(path),'utility_estimand':'equal weight across applicable fixed template/domain strata; within each stratum equal families and fixed model average; no generalization beyond evaluated design. Descriptive 95% intervals without multiplicity adjustment; not new confirmatory tests.','dynamic_estimand':'method-specific correct retention conditional on initial correct release, ratio of equal-cell means; not same denominator for every method.','static':groups,'dynamic_retention':dyn,'operational_workload':complexity,'timing':timing_summary}
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.e3_practical_') as tmp:
        w=Path(tmp)/'results';w.mkdir();save(w/'practical_audit.json',report);save(w/'timing_evidence.json',timing_summary)
        rows=[]
        for key,v in groups.items():
            size,model=key.split('|')
            for m in METHODS:
                for metric,iv in v['methods'][m].items():rows.append(dict(projection=size,model=model,method=m,metric=metric,families=v['families'],strata=v['strata'],**iv))
            for metric,iv in v['contrasts'].items():rows.append(dict(projection=size,model=model,method='paired_contrast',metric=metric,families=v['families'],strata=v['strata'],**iv))
        with (w/'static_projection_utility.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        rows=[]
        for key,v in dyn.items():
            size,model=key.split('|')
            for m,iv in v.items():rows.append(dict(projection=size,model=model,method=m,**iv))
        with (w/'dynamic_retention.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        need(not out.exists(),'Output exists; refusing overwrite');os.rename(w,out)
    print(json.dumps({'status':report['status'],'static_all':z,'dynamic_all':dyn['all|all'],'actual_generation_counts':totals,'timing_status':timing_summary['status'],'timing_model_stage_summary':timing_summary['model_stage_summary'],'output':str(out)},indent=2,allow_nan=False))
if __name__=='__main__':main()
