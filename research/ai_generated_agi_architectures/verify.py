"""Check the full archive offline; optionally exercise the pinned upstream SQLite store."""
import argparse,csv,hashlib,json,re,subprocess,sys
from pathlib import Path
from score import ROOT,CATALOG,rebuild,require
from diagnose import report
from shadow import audit
from printer import table
from lease_probe import probe
from handoff import run
from hosted import replay

def main(folder):
    cli=argparse.ArgumentParser()
    cli.add_argument('--upstream',type=Path)
    opt=cli.parse_args()
    for file in ['design-lock.sha256','MANIFEST.sha256']:
        for item in (ROOT/file).read_text().splitlines():
            sha,name=item.split('  ',1)
            path=(ROOT/name).resolve()
            require(path.is_relative_to(ROOT) and hashlib.sha256(path.read_bytes()).hexdigest()==sha,name)
    for name,text in rebuild(folder/'raw_outputs').items():
        require((ROOT/name).read_text()==text,name)
    require(report(folder)==(ROOT/'exploratory.csv').read_text(),'free text')
    require(audit(folder)==json.loads((ROOT/'shadow.json').read_text()),'veto audit')
    require(table()==json.loads((ROOT/'printing.json').read_text()),'print exercise')
    with (ROOT/'comparison.csv').open() as stream:
        data=list(csv.reader(stream))
    require(len(data)==10 and set(r[0] for r in data[1:])==set(CATALOG)|{'hosted'},'models')
    for row in data[1:]:
        require(len(row)==13 and row[1]==f'raw_outputs/{row[0]}.txt',row[0])
        lines=(ROOT/row[1]).read_text().splitlines()
        for cell in row[2:]:
            first,_,last=cell.split()[0][1:].partition('-')
            require(1<=int(first)<=int(last or first)<=len(lines),cell)
    for name, text in replay().items():
        require(text == (ROOT / name).read_text(), name)
    if opt.upstream:
        require(probe(opt.upstream)==json.loads((ROOT/'leases.json').read_text()),'leases')
        reproduced=[run(opt.upstream,w,m) for w in ['A','B'] for m in ['as-is','compare-id']]
        require(reproduced==json.loads((ROOT/'handoff.json').read_text()),'handoff')
        print('Replayed 24 lease cases and 4 two-process handoffs.')
    subprocess.run([sys.executable,'-B',str(ROOT/'test_research.py')],check=True)
    print('OK: 9 proposals, 99 annotations, 384 local + 48 hosted decisions and 64 exploratory outputs, 180 simulated schedules.')
if __name__=='__main__':
    # Expand the compact evidence in isolation, keeping the checked-in tree read-only.
    import tempfile,shutil
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for k in CATALOG:
            items=[json.loads(line) for line in (ROOT/'evidence'/(k+'.jsonl')).read_text().splitlines()]
            require(len(items)==len(dict(items))==59,k)
            for name,item in items:
                arm,leaf=name.split('/')
                require(arm in ('raw_outputs','exploratory') and re.fullmatch(r'[a-z.]+[.]json',leaf),name)
                dest=folder/arm/k/leaf
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(json.dumps(item,ensure_ascii=False))
            shutil.copyfile(ROOT/'raw_outputs'/(k+'.txt'),folder/'raw_outputs'/k/'proposal.txt')
        main(folder)
