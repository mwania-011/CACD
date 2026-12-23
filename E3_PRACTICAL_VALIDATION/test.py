#!/usr/bin/env python3
"""Tests use artificial fixtures, never new model generations."""
import json, tempfile
from pathlib import Path
import run as r
r.verify_tree()
cohort={'f1':((0,0),'3_to_2'),'f2':((0,0),'3_to_2')}
d={}
for f in cohort:
    for i in (0,1):
        for m,x in zip(r.METHODS,[(90,90,0,1),(80,80,0,1),(80,0,80,0)]):d[f,m,i]=x
z=r.static_stats(d,cohort,list(cohort),(0,1))
for k,v in {'RBAC_minus_PX_total':.9,'RBAC_minus_PX_pre_gate':.1,'PX_gate_loss':.8}.items():
    r.close(z['contrasts'][k]['estimate'],v)
with tempfile.TemporaryDirectory() as td:
    root=Path(td);(root/'E3_release').mkdir()
    fp='fixture_not_real_fingerprint'
    audit={'production_fingerprint':fp}
    expected={(m,p):{'calibration':100,'evaluation':200} for m in (0,1) for p in (0,1)}
    logs=[]
    for m,p in expected:
        z=dict(model=m,part=p,generated=100,seconds=20,rate=5,mock=False,peak_bytes=2**30,fingerprint=fp)
        logs.append(json.dumps(z))
        logs.append(json.dumps(z)) # duplicated copy
        logs.append(json.dumps({**z,'generated':20,'seconds':4}))
        logs.append(json.dumps({**z,'mock':True}))
        logs.append(json.dumps({**z,'fingerprint':'wrong'}))
    (root/'E3_release'/'calibration.log').write_text('\n'.join(logs))
    result=r.timing(root,expected,audit,[])
    assert len(result['records'])==8
    for q in result['model_stage_summary']:
        if q['stage']=='calibration':assert q['estimated_worker_seconds_for_600_at_matched_rate']==120
        else:assert q['status']=='NOT_ESTABLISHED'
print('PASS: weighted decomposition, frozen archive hashes, timing fingerprint, duplicate rejection, partial/missing-stage handling')
