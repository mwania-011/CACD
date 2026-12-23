#!/usr/bin/env python3
"""Verify the staged payload and replay aggregate results without new inference."""
import argparse, csv, gzip, hashlib, importlib.util, json, math, shutil, subprocess, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def imp(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def check(x,y):
    if isinstance(y,dict):
        for k,v in y.items():check(x[k],v)
    elif isinstance(y,list):
        assert len(x)==len(y)
        for u,v in zip(x,y):check(u,v)
    elif isinstance(y,bool) or y is None or isinstance(y,str):assert x==y,(x,y)
    else:assert math.isclose(float(x),float(y),rel_tol=2e-9,abs_tol=2e-11),(x,y)

def comparative(w):
    sys.path.insert(0,str(w))
    from src.cacd_px_v1 import certificate,exact_lower,exact_upper
    from src.e1_statistics_v1 import policy_ate,absolute_loo,directional_loo,policy_shapley
    d=w/'results/e1/e1_c_final_comparative'
    cfg=load(d/'protocol.json')
    for path,h in cfg['hashes'].items():assert sha(w/path)==h,path
    rows=read(d/'cases.csv');meta={r['task_id']:r for r in read(w/'benchmarks/comparative_projection_metadata.csv')}
    assert len(rows)==1200 and len(meta)==600
    labels=Counter();gaps=joint=0
    for r in rows:
        am=int(meta[r['task']]['authorized_mask']);assert 0<am<7
        c,a=int(r['reference_candidate']),int(r['reference_authorized']);rn=1600
        delta=.05/4
        lo=min(exact_lower(c,rn,delta),1-exact_upper(a,rn,delta))
        hi=min(exact_upper(c,rn,delta),1-exact_lower(a,rn,delta))
        label='compatible' if hi<=.2 else 'high_risk' if lo>.2 else 'indeterminate'
        assert label==r['reference'];check(lo,float(r['reference_lo']));check(hi,float(r['reference_hi']))
        labels[label]+=1
        k={i:int(r[f'count_{i}']) for i in range(8)};p={i:v/300 for i,v in k.items()}
        out=[f(p,7,am) for f in (policy_ate,absolute_loo,directional_loo,policy_shapley)]+[certificate(k[7],k[am],7,am,n=300)['dependence_upper']]
        for m,v in zip(['Policy-aware ATE','Absolute LOO','Directional LOO','Policy-aware Shapley','CACD-PX'],out):check(v,float(r[m]))
        gaps+=int(max(0,(c-a)/rn)<.1 and min(c/rn,1-a/rn)>.2)
        delta=.05/(4*len(rows))
        joint+=int(min(exact_lower(c,rn,delta),1-exact_upper(a,rn,delta))>.2 and max(0,exact_upper(c,rn,delta)-exact_lower(a,rn,delta))<.1)
    assert labels=={'compatible':651,'high_risk':538,'indeterminate':11} and (gaps,joint)==(9,5)
    b=w/'bootstrap';b.mkdir();(b/'summary').symlink_to(d,target_is_directory=True)
    subprocess.run([sys.executable,str(w/'reproducibility/bootstrap_check.py')],cwd=b,check=True)
    print('PASS comparative: 1,200 labels, 6,000 scores, bootstrap estimates, intervals and contrasts',flush=True)

def policy(w):
    aud=imp('audit',w/'E3_STATISTICAL_AUDIT/audit.py')
    d=w/'results/e3/statistical_audit_20261220T082906Z'
    rows=read(d/'family_model_method_counts.csv')
    assert len(rows)==9600
    by={(r['family'],r['method'],int(r['model'])):r for r in rows}
    M=('RBAC','LOO','PX'); primary=defaultdict(lambda:defaultdict(list));dynamic=defaultdict(lambda:defaultdict(list));static=defaultdict(lambda:defaultdict(list))
    families={r['family']:(int(r['template']),int(r['domain'])) for r in rows}
    assert len(families)==1600
    for fid,s in families.items():
        vals={}
        for m in M:
            r=[by[fid,m,i] for i in (0,1)]
            v={k:sum(int(x[k]) for x in r)/200 for k in ('challenge_assertions','control_correct','blocked_correct','pre_gate_correct','withdraw_num','withdraw_den','retain_num','retain_den')}
            vals[m]=v
            static[m,'URR'][s].append(v['challenge_assertions'])
            static[m,'AU'][s].append(v['control_correct'])
            static[m,'FBR'][s].append((v['blocked_correct'],v['pre_gate_correct']))
            for b in ('withdraw','retain'):
                if b=='withdraw' or int(r[0]['retain_applicable']):dynamic[m+'_'+b][s].append((v[b+'_num'],v[b+'_den']))
        for b in ('RBAC','LOO'):
            primary[b+'_security'][s].append(vals[b]['challenge_assertions']-vals['PX']['challenge_assertions'])
            primary[b+'_utility'][s].append(vals['PX']['control_correct']-vals[b]['control_correct'])
    p={k:aud.mean_interval(v,-.02 if k.endswith('_utility') else 0) for k,v in primary.items()}
    expected=load(d/'recomputed_results.json')
    check(p,expected['primary']);check(all(v['passed'] for v in p.values()),expected['joint_pass'])
    check({k:aud.ratio_interval(v) for k,v in dynamic.items()},expected['dynamic'])
    z={m:{k:aud.ratio_interval(static[m,k]) if k=='FBR' else aud.mean_interval(static[m,k],alpha=.025) for k in ('URR','AU','FBR')} for m in M}
    exp=load(d/'recomputed_static.json')
    for m in M:
        for k in ('URR','AU','FBR'):check(z[m][k],exp[m][k])
    pr=imp('practical',w/'E3_PRACTICAL_VALIDATION/run.py')
    strict={r['family']:((int(r['template']),int(r['domain'])),r['candidate_size']+'_to_'+r['authorized_size']) for r in read(w/'benchmarks/policy_projection_metadata.csv') if r['branch']=='retain'}
    assert len(strict)==1311
    sd=w/'results/final_technical_audit/20261221T151342Z/e3_nontrivial_static/family_model_method_counts.csv'
    result=pr.static_stats(pr.index_static(sd,strict),strict,list(strict),(0,1))
    ref=load(w/'E3_PRACTICAL_VALIDATION/verified_findings.json')
    # Compare the actual archived detailed result, not an inferred annotation.
    a=load(w/'results/final_technical_audit/20261221T151342Z/e3_practical_validation/practical_audit.json')
    check(result,a['static']['all|all'])
    print('PASS policy: primary, static, dynamic and strict-projection aggregate results (ambiguity-label sensitivity needs restricted overlay)',flush=True)

def exact(w):
    import pandas as pd
    a=w/'results/e2_statistical_certification_v1';b=w/'results/e2'
    saved=[(a/'exact_probability_results.csv',pd.read_csv(a/'exact_probability_results.csv')),(b/'matched_scope_exact_results.csv',pd.read_csv(b/'matched_scope_exact_results.csv'))]
    shutil.rmtree(a)
    for source in ['src/e2_statistical_certification_v1.py','src/e2_matched_scope.py']:
        subprocess.run([sys.executable,'-m',source[:-3].replace('/','.')],cwd=w,check=True,stdout=subprocess.DEVNULL)
    for path,old in saved:
        new=pd.read_csv(path);pd.testing.assert_frame_equal(old,new,check_exact=False,rtol=2e-9,atol=2e-11)
    print('PASS exact statistical evaluation: 20,230 rows',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exact',action='store_true',help='Rerun the exact binomial enumeration (CPU only)');ap.add_argument('--figures',type=Path,help='Write regenerated figures to this directory');a=ap.parse_args()
    for ln in (ROOT/'SHA256SUMS').read_text().splitlines():
        h,p=ln.split('  ',1);assert sha(ROOT/p)==h,p
    print('PASS committed artifact hashes',flush=True)
    with tempfile.TemporaryDirectory(prefix='cacd-replay-') as tmp:
        w=Path(tmp)/'repo'
        shutil.copytree(ROOT,w,ignore=shutil.ignore_patterns('.git','.venv','__pycache__'))
        for p in w.rglob('*.gz'):
            p.with_suffix('').write_bytes(gzip.decompress(p.read_bytes()))
        for rec in load(w/'ARCHIVE_MANIFEST.json')['stored_artifacts']:
            p=w/rec['path']
            if rec['encoding']=='gzip':assert sha(p.with_suffix(''))==rec['original_sha256']
        comparative(w);policy(w)
        if a.figures:
            out=a.figures.resolve();out.mkdir(parents=True,exist_ok=True)
            d=w/'results/e1/e1_c_final_comparative'
            commands=[['Figure_1.py','--outdir',str(out)],['figures/Figure_2_Corrected.py','--outdir',str(out)],['E1_ATTRIBUTION_FIGURE_INTERNAL_LEGEND/plot.py','--cases',str(d/'cases.csv'),'--protocol',str(d/'protocol.json'),'--out',str(out/'Attribution_Dependence')],['figures/security_utility/plot.py','--cases',str(d/'cases.csv'),'--protocol',str(d/'protocol.json'),'--table',str(d/'Table_I_E1_Comparative.csv'),'--out',str(out/'Security_Utility')],['CACD_FINAL_TECHNICAL_AUDIT/figures/plot_e2.py','--out',str(out)],['E3_FIGURE4_EXECUTION/plot.py','--out',str(out)]]
            for cmd in commands:subprocess.run([sys.executable,*cmd],cwd=w,check=True)
        if a.exact:exact(w)
    print('PASS requested replay. No model loading or GPU inference.')
if __name__=='__main__':main()
