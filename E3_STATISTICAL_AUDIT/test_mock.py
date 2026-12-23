"""Explicit CPU fixture. No empirical results; does not access production databases."""
import csv,importlib.util,json,sqlite3,subprocess,sys,tempfile
from pathlib import Path
import audit
def main():
    src=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(src))
    from production import families
    from finalize import read_dbs,analyze
    fs=families()[:4]; labels={r['state_id']:r for r in csv.DictReader((src/'final_labels.csv').open())}
    with tempfile.TemporaryDirectory() as tmp:
        rows=[];paths=[]
        for model in (0,1):
            for part in (0,1):
                db=Path(tmp)/f'{model}-{part}.db'; paths.append(db)
                args=[sys.executable,str(src/'production.py'),'--model',str(model),'--part',str(part),'--db',str(db),'--mock','--limit','4','--small','4','--batch','2']
                for stage in ('cal','eval'):subprocess.run(args+['--stage',stage],check=True,stdout=subprocess.DEVNULL)
                r,c,uc,ur=audit.scan(db,fs,model,part,{}, {},'none',mock=True,limit=4,small=4,batch=2);rows.extend(r)
                assert not uc and not ur
        replay,static=audit.summarize(rows,fs,labels,4)
        fs2,o,e=read_dbs(paths,'eval',True,4,4)
        original=analyze(fs2,o,e,{}, {},4,4)
        audit.compare(replay,original)
        # Tamper with a synthetic row; ensure strict replay rejects it.
        db=paths[0]
        with sqlite3.connect(db) as con:con.execute("UPDATE out SET ph='bad' WHERE rowid=(SELECT min(rowid) FROM out)")
        try:audit.scan(db,fs,0,0,{}, {},'none',mock=True,limit=4,small=4,batch=2)
        except RuntimeError:pass
        else:raise AssertionError('tampered synthetic DB not rejected')
    print('PASS: CPU mock family-level replay agrees with frozen analyzer; prompt-hash tamper rejected. NO REAL DATA REPLAYED.')
if __name__=='__main__':main()
