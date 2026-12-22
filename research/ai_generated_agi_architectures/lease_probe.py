"""Exercise the pinned upstream lease store on two connections and a fake clock."""
import argparse, hashlib, importlib.util, json, sqlite3, tempfile
from pathlib import Path
from unittest.mock import patch

REV='e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca'
EXPECTED='8f5aac400604b740ba0960935be627d61d5f829e0d62f13f360733a091d4bd49'

def load(root):
    path=root/'core/runtime/state_store.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Expected state_store.py at '+REV)
    spec=importlib.util.spec_from_file_location('store',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def exercise(mod,folder,worker,gap,mode,release):
    db=folder/'store.db'
    early=mod.RuntimeStateStore(db)
    late=mod.RuntimeStateStore(db)
    try:
        with patch.object(mod,'utc_ts',return_value=100.0) as tick:
            early.create_run('label',run_id='r')
            old=early.acquire_lease('r',worker_id='A',ttl_seconds=10)
            tick.return_value=100.0+gap
            new=late.acquire_lease('r',worker_id=worker,ttl_seconds=10)
            if not old['acquired']: raise AssertionError
            token=new if release=='latest' and new['acquired'] else old
            if mode=='as-is':
                early.release_lease('r',worker_id=token['worker_id'])
            else:
                # Candidate storage change only, executed against a disposable copy.
                early._conn.execute(
                    'DELETE FROM leases WHERE run_id=? AND worker_id=? AND lease_id=?',
                    ('r',token['worker_id'],token['lease_id']))
            test=late.acquire_lease('r',worker_id='C',ttl_seconds=10)
            expected=release=='latest' or not new['acquired']
            return dict(replacement=worker,elapsed=gap,release=release,mode=mode,
                        replacement_acquired=new['acquired'],third_acquired=test['acquired'],
                        expected_third=expected,ok=expected==test['acquired'])
    finally:
        late.close()
        early.close()

def probe(root):
    mod=load(root)
    rows=[]
    for worker in ['A','B']:
        for gap in [9,10,11]:
            for mode in ['as-is','compare-id']:
                for release in ['old','latest']:
                    with tempfile.TemporaryDirectory() as tmp:
                        rows.append(exercise(mod,Path(tmp),worker,gap,mode,release))
    return rows
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    print(json.dumps(probe(ap.parse_args().root),indent=2))
