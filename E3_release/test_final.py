import tempfile,subprocess,sys,json,csv
from pathlib import Path
from finalize import read_dbs,analyze,export,semantic
from production import families
with tempfile.TemporaryDirectory() as d:
 paths=[]
 for m in (0,1):
  for p in (0,1):
   db=f'{d}/{m}-{p}.db';paths.append(db);cmd=[sys.executable,'production.py','--model',str(m),'--part',str(p),'--db',db,'--mock','--limit','4','--small','4','--batch','2'];subprocess.run(cmd+['--stage','cal'],check=True);subprocess.run(cmd+['--stage','eval'],check=True);subprocess.run(cmd+['--stage','eval'],check=True)
 fs,o,e=read_dbs(paths,'eval',True,4,4);r=analyze(fs,o,e,{}, {},4,4);assert len(r['primary'])==4;print(json.dumps(r,allow_nan=False));assert export(fs,o,f'{d}/review.csv','eval')==0
 try:semantic(fs[0],'maybe','REVIEW',{})
 except ValueError:pass
 else:raise AssertionError('unresolved accepted')
print('PASS mock end-to-end merge, resumption, analysis and unresolved-output rejection')
