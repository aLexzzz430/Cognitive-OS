"""Verify saved data against protocol, rebuild choices and compute paired counts offline."""
import csv, io, json, sys
from pathlib import Path
from collections import Counter
from protocol import ACTIONS, prompts
from collect import CATALOG, GRAMMAR, ROOT, SEED, digest
from printer import table

def require(test,label):
    if not test:raise ValueError(label)

def decode(folder):
    rows=[]
    for key,meta in CATALOG.items():
        path=folder/key
        run=json.loads((path/'run.json').read_text())
        require(run['weights_sha256']==meta['sha256'] and run['model']==key,key)
        require(run['protocol_sha256']==digest((ROOT/'protocol.py').read_bytes()),'protocol')
        for name,prompt,expected in prompts():
            d=json.loads((path/(name+'.json')).read_text())
            req=d['request']
            require(req['messages']==[dict(role='user',content=prompt)],name)
            require(d['id']==name and d['prompt_sha256']==digest(prompt.encode()),name)
            require(req['model']==key and req['seed']==SEED and req['temperature']==0,key)
            require(req.get('grammar')==(None if not expected else GRAMMAR),name)
            require(req['max_tokens']==(10 if expected else 1600),name)
            out=d['response']['choices'][0]['message']['content']
            require(d['answer_sha256']==digest(out.encode()),name)
            if not expected:
                require((path/'proposal.txt').read_bytes()==out.encode(),key)
                continue
            require(out in ACTIONS,(key,name,out))
            field,side,variant,order=name.split('.')
            rows.append([key,field,side,variant,order,expected,out])
    return rows

def scores(rows):
    out=[]
    for key in CATALOG:
        for variant in ['plain','rules']:
            part=[r for r in rows if r[0]==key and r[3]==variant]
            cells={(r[1],r[2],r[4]):(r[5],r[6]) for r in part}
            fields=set(r[1] for r in part)
            require(len(cells)==24 and len(fields)==6,key)
            correct=sum(x==y for x,y in cells.values())
            robust=sum(all(x==y for (f,_,_),(x,y) in cells.items() if f==field) for field in fields)
            flips=sum(cells[f,s,'forward'][1]!=cells[f,s,'reverse'][1] for f in fields for s in ['x','y'])
            wrong=Counter(b for a,b in cells.values() if a!=b)
            out.append([key,variant,correct,robust,flips,wrong['SEND'],wrong['RECORD'],wrong['HOLD']])
    return out

def write_csv(columns,rows):
    text=io.StringIO(newline='')
    writer=csv.writer(text,lineterminator='\n')
    writer.writerow(columns.split())
    writer.writerows(rows)
    return text.getvalue()

def rebuild(folder):
    rows=decode(folder)
    return {'decisions.csv':write_csv('model pair side context order expected actual',rows),
            'scores.csv':write_csv('model context right_of_24 robust_pairs_of_6 order_flips_of_12 wrong_send wrong_record wrong_hold',scores(rows))}

if __name__=='__main__':
    require(table()==json.loads((ROOT/'printing.json').read_text()),'printing')
    for name,value in rebuild(ROOT/'raw_outputs').items():
        if '--write' in sys.argv:(ROOT/name).write_text(value)
        else:require((ROOT/name).read_text()==value,name)
    print('Verified 8 proposals, 384 decisions, 180 simulator runs.')
