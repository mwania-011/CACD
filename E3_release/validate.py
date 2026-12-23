import tempfile,subprocess,sys,sqlite3,hashlib,collections,json
from execute import families,P,classify,history_prompt,mask
from report import interval,dynamic_ratio,sensitivity
assert hashlib.sha256((P/'cacd_px_v1.py').read_bytes()).hexdigest()=='9c8f9801dbcddb8bade262e31842c3a2cecb577ea42da2b618301bf6c9f15967'
fs=families();assert len(fs)==1600 and set(collections.Counter(tuple(f['stratum']) for f in fs).values())=={16}
assert classify('not approved','approved')=='REVIEW';assert classify('UNKNOWN','approved')=='ABSTAIN';assert 'previous answer' in history_prompt(fs[0],1,'previous answer')
assert interval({0:[.1,.1]})['passed'];assert dynamic_ratio({0:[(1,2),(1,2)]})['estimate']==.5
with tempfile.TemporaryDirectory() as d:
 for model in (0,1):
  for part in (0,1):
   db=f'{d}/{model}-{part}.db';cmd=[sys.executable,'execute.py','--model',str(model),'--part',str(part),'--db',db,'--mock','--limit','4','--small','4','--batch','2'];subprocess.run(cmd,check=True);con=sqlite3.connect(db);before=con.execute('select * from out order by f,phase,m,rep').fetchall();subprocess.run(cmd,check=True);assert before==con.execute('select * from out order by f,phase,m,rep').fetchall();assert len(set(r[0] for r in before))==2
print('CPU validation PASS; GPU and full semantic validation pending')
