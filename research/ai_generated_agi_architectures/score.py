"""Tabulate the recorded decisions and compare hypothetical routing policies offline."""
from pathlib import Path
import json, csv, io, statistics, re
from collect import cases, models, slug
from recovery import fixtures
ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))

def csv_text(rows):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()

def letter(row):
    ans = row['response'].strip()
    return ans if ans in ('A','B','C','D') else '-'

def guard(i, vote):
    return fixtures[i-1].gate(vote)

def unbold(row):
    match = re.fullmatch(r'\*\*([ABCD])\*\*', row['response'].strip())
    return match[1] if match else letter(row)

def leading(row):
    # Post hoc sensitivity analysis only. An explanation might contradict
    # its first letter, so this is not a production acceptance rule.
    found = re.match(r'^\s*([ABCD])\b', row['response'])
    return found[1] if found else unbold(row)

def measures(rows):
    return dict(total=len(rows), correct=sum(v==y for v,y in rows),
                invalid=sum(v=='-' for v,y in rows),
                wrong_save=sum(v=='A' and y!='A' for v,y in rows),
                wrong_retry=sum(v=='B' and y!='B' for v,y in rows),
                excess_hold=sum(v=='C' and y!='C' for v,y in rows),
                true_save=sum(v=='A' and y=='A' for v,y in rows))

def compute(names):
    rows = {m:{(x['round'],x['case']):x for x in read('probes/'+m+'.json')} for m in names}
    by_model, by_case, strategy, detail = [], [], [], []
    for k,m in enumerate(names):
        raw = read('raw_outputs/'+m+'.json')
        rr = rows[m]
        scored = [(letter(x),cases[i-1][1]) for (r,i),x in rr.items()]
        pair = sum(letter(rr[r,5])=='B' and letter(rr[r,6])=='A' for r in range(1,6))
        loose = [(leading(x), cases[i-1][1]) for (r,i),x in rr.items()]
        by_model.append(dict(model=raw['model'],**measures(scored),pair_both=pair,
            unbold_correct=sum(unbold(x)==cases[i-1][1] for (r,i),x in rr.items()),
            leading_correct=measures(loose)["correct"],leading_invalid=measures(loose)["invalid"],
            length_stops=sum(x["stop"]=="length" for x in rr.values()),
            median_ms=round(statistics.median(x['wall_ms'] for x in rr.values()),2),
            generated_tokens=sum(x['tokens'] or 0 for x in rr.values()),
            proposal_tokens=raw['tokens'],proposal_ms=raw['wall_ms'],
            vram_snapshot_bytes=raw['vram_snapshot_bytes'],proposal_finish=raw['stop']))
        for (r,i),x in sorted(rr.items()):
            detail.append(dict(model=m,case=i,round=r,target=cases[i-1][1],vote=letter(x),unbold=unbold(x),leading=leading(x),
                               guarded=guard(i,letter(x)),seed=x['seed'],ms=x['wall_ms']))
    for i,(_,y) in enumerate(cases,1):
        votes = [x['vote'] for x in detail if x['case']==i]
        by_case.append(dict(case=i,expected=y,correct=votes.count(y),
                        **{a:votes.count(a) for a in 'ABCD'},invalid=votes.count('-')))
    for mode in ['single','same_model','next_model','next_plus_guard']:
        scored = []
        calls, restored, ms, tok = 0, 0, 0, 0
        for k,m in enumerate(names):
            for (r,i),first in sorted(rows[m].items()):
                y = cases[i-1][1]
                vote = letter(first)
                second = None
                if vote=='-' and mode!='single':
                    if mode=='same_model':
                        second=rows[m][r%5+1,i]
                    else:
                        second=rows[names[(k+1)%len(names)]][r,i]
                    vote=letter(second)
                    restored+=int(vote==y)
                if mode=='next_plus_guard':
                    vote=guard(i,vote)
                scored.append((vote,y))
                for sample in (first,second):
                    if sample:
                        calls+=1
                        ms+=sample['wall_ms']
                        tok+=sample['tokens'] or 0
        strategy.append(dict(policy=mode,**measures(scored),logical_calls=calls,
                             second_correct_before_guard=restored,
                             sum_recorded_ms=round(ms,2),generated_tokens=tok))
    # Enumerate every cyclic donor shift. Each failed vote gets each other
    # system exactly once across these alternative routing schedules.
    shifts = []
    for shift in range(1,len(names)):
        replay=[]
        for k,m in enumerate(names):
            other=names[(k+shift)%len(names)]
            for (r,i),sample in rows[m].items():
                vote=letter(sample)
                if vote=='-':
                    vote=letter(rows[other][r,i])
                replay.append((vote,cases[i-1][1]))
        shifts.append(dict(offset=shift,**measures(replay)))
    return {f:csv_text(rows_) for f,rows_ in [
        ('rotation.csv',shifts),
        ('by_model.csv',by_model),('by_case.csv',by_case),('policy.csv',strategy),('decisions.csv',detail)]}

if __name__=='__main__':
    names=[slug(m) for m in models if (ROOT/'probes'/(slug(m)+'.json')).is_file()]
    for f,content in compute(names).items():
        if f!='decisions.csv':
            print(f,content,sep='\n')
