PARENT='668525da581c5b456ff371597d30a85175277758cee8b68be79158339fefeefb'
import json, hashlib, sqlite3
from collections import Counter

def build(root,unused):
 old=root/'results/e1/e1_c_hybrid_v3'
 ts=json.loads((old/'manifest.json').read_text()); cfg=json.loads((old/'protocol.json').read_text())
 assert hashlib.sha256(json.dumps(ts,sort_keys=True).encode()).hexdigest()==cfg['manifest_sha']==PARENT
 assert len(ts)==1000 and not json.loads((old/'diagnostic_gate.json').read_text())['passed']
 excluded=set(cfg['diagnostic_ids'])
 for mi in (0,2):
  with sqlite3.connect(f"file:{old/f'model_{mi}_diagnostic.sqlite'}?mode=ro",uri=True) as db:
   assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
   assert db.execute('SELECT count(*) FROM obs').fetchone()[0]==6144
   assert {r[0] for r in db.execute('SELECT DISTINCT task FROM obs')}==excluded
 out=[dict(t,prior_diagnostic=t['task_id'] in excluded or t.get('v2_diagnostic',False)) for t in ts if t['source'] in ('Synthetic','HotpotQA')]
 assert Counter(t['source'] for t in out)=={'Synthetic':200,'HotpotQA':400}
 return out,dict(parent_manifest_sha=PARENT,excluded_source='MuSiQue',reason='V3 full-evidence gate failure in both models; post-diagnostic scope restriction',prior_diagnostic_ids=sorted(t['task_id'] for t in out if t['prior_diagnostic']),source_audit=json.loads((old/'dataset_audit.json').read_text()))
