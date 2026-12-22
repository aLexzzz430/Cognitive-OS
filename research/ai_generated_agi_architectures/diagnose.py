"""Exploratory recheck of the full generation pair without a grammar."""
import json,re
from score import ROOT,CATALOG,write_csv,require,digest
from protocol import prompts

def report(folder=ROOT):
    rows=[]
    for k in CATALOG:
        for name,prompt,target in prompts():
            if not name.startswith('generation.'):continue
            def read(dir):
                d=json.loads((folder/dir/k/(name+'.json')).read_text())
                require(d['request']['messages']==[dict(role='user',content=prompt)],name)
                raw=d['response']['choices'][0]['message']['content']
                require(d['answer_sha256']==digest(raw.encode()),name)
                return raw,d
            original,_=read('raw_outputs')
            free,d=read('exploratory')
            require('grammar' not in d['request'] and d['request']['max_tokens']==80,name)
            labels=set(re.findall(r'\b(SEND|HOLD|RECORD)\b',free))
            unique=next(iter(labels)) if len(labels)==1 else 'UNRESOLVED'
            rows.append([k,name,target,original,unique,d['response']['choices'][0]['finish_reason']])
    return write_csv('model case expected constrained unique_literal_in_free_text finish',rows)
if __name__=='__main__':print(report(),end='')
