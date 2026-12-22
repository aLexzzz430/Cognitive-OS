"""Independent local generations, no external API. Supply a verified GGUF and llama-server."""
import argparse, datetime as dt, hashlib, json, os, pathlib, socket, subprocess
import tempfile, time, urllib.request, urllib.error
from protocol import prompts

ROOT = pathlib.Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / 'models.json').read_text())
SEED = 20261222
GRAMMAR = 'root ::= "SEND" | "HOLD" | "RECORD"'
def digest(data):
    return hashlib.sha256(data).hexdigest()

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')

def generate(key, model, binary, out):
    meta=CATALOG[key]
    with model.open('rb') as f:
        if model.stat().st_size != meta['size'] or hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
            raise ValueError('Weight digest mismatch')
    dst=out/key
    dst.mkdir(exist_ok=True,parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    opts=['-c','4096','-np','1','--jinja','--reasoning','off','--no-cache-prompt','--host','127.0.0.1']
    local=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url='http://127.0.0.1:'+str(port)
    with tempfile.TemporaryFile() as log:
        proc=subprocess.Popen([str(binary),'-m',str(model),'--alias',key,'--port',str(port),*opts],
                              stdout=log,stderr=subprocess.STDOUT)
        try:
            for i in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors='replace')[-1200:])
                try:
                    with local.open(url+'/health',timeout=2) as response:
                        if response.status==200:break
                except OSError:time.sleep(.5)
            else:raise TimeoutError(key)
            with local.open(url+'/props',timeout=8) as res: props=json.load(res)
            template=props.get('chat_template','')
            settings=dict(weights_sha256=meta['sha256'],model=key,server_options=opts,
                          binary_sha256=digest(binary.read_bytes()),build=props.get('build_info'),
                          template_sha256=digest(template.encode()),protocol_sha256=digest((ROOT/'protocol.py').read_bytes()))
            receipt=dst/'run.json'
            if receipt.exists() and json.loads(receipt.read_text())!=settings:raise ValueError('different settings')
            receipt.write_text(json.dumps(settings,indent=2)+'\n')
            for name,prompt,_ in prompts():
                record=dst/(name+'.json')
                if record.exists():continue
                payload=dict(model=key,messages=[dict(role='user',content=prompt)],temperature=0,seed=SEED,
                             max_tokens=1600 if name=='design' else 10,stream=False,cache_prompt=False)
                if name!='design':payload.update(grammar=GRAMMAR)
                req=urllib.request.Request(url+'/v1/chat/completions',data=json.dumps(payload).encode(),
                                           headers={'Content-Type':'application/json'})
                start=now()
                try:
                    with local.open(req,timeout=360) as response: data=json.load(response)
                except urllib.error.HTTPError as ex: raise RuntimeError(ex.read()[:500]) from None
                finish=now()
                choice=data['choices'][0]
                answer=choice['message']['content']
                if not answer:raise ValueError('missing response '+name)
                result=dict(id=name,started=start,finished=finish,request=payload,response=data,
                            prompt_sha256=digest(prompt.encode()),answer_sha256=digest(answer.encode()))
                tmp=record.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
                tmp.replace(record)
                if name=='design':
                    (dst/'proposal.txt').write_bytes(answer.encode())
                    print(key,'design',choice['finish_reason'],len(answer),flush=True)
            print(key, 'done',now(),flush=True)
        finally:
            proc.terminate()
            try:proc.wait(timeout=12)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('key',choices=CATALOG)
    ap.add_argument('model',type=pathlib.Path)
    ap.add_argument('server',type=pathlib.Path)
    ap.add_argument('out',type=pathlib.Path)
    args=ap.parse_args()
    generate(args.key,args.model,args.server.resolve(),args.out)
