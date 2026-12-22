"""Coordinate a real late release across processes without wall-clock sleeps."""
import json, subprocess, sys, tempfile
from pathlib import Path
from unittest.mock import patch
from lease_probe import load

def child(root,db):
    mod=load(root)
    with patch.object(mod,'utc_ts',return_value=100.0) as tick:
        store=mod.RuntimeStateStore(db)
        try:
            store.create_run('handoff',run_id='r')
            old=store.acquire_lease('r',worker_id='A',ttl_seconds=10)
            print(json.dumps(old),flush=True)
            mode=sys.stdin.readline().strip()
            tick.return_value=112.0
            if mode=='compare-id':
                store._conn.execute('DELETE FROM leases WHERE run_id=? AND worker_id=? AND lease_id=?',
                                    ('r','A',old['lease_id']))
            elif mode=='as-is':
                store.release_lease('r',worker_id='A')
            else:raise ValueError(mode)
        finally:store.close()

def run(root,worker,mode):
    mod=load(root)
    with tempfile.TemporaryDirectory() as d:
        db=Path(d)/'handoff.db'
        with subprocess.Popen([sys.executable,'-B',__file__,'--worker',root,db],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p:
            old=json.loads(p.stdout.readline())
            newer=mod.RuntimeStateStore(db)
            try:
                with patch.object(mod,'utc_ts',return_value=111.0) as tick:
                    nxt=newer.acquire_lease('r',worker_id=worker,ttl_seconds=10)
                    if not (old['acquired'] and nxt['acquired'] and old['lease_id']!=nxt['lease_id']):
                        raise RuntimeError('unexpected setup')
                    p.communicate(mode+'\n',timeout=20)
                    if p.returncode:raise RuntimeError(p.returncode)
                    tick.return_value=113.0
                    third=newer.acquire_lease('r',worker_id='C',ttl_seconds=10)
                    return dict(worker=worker,release=mode,third_acquired=third['acquired'],
                                current_lease_survives=third['lease_id']==nxt['lease_id'])
            finally:newer.close()

if __name__=='__main__':
    if sys.argv[1]=='--worker':
        child(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        print(json.dumps([run(Path(sys.argv[1]),w,m) for w in ['A','B']
                          for m in ['as-is','compare-id']],indent=2))
