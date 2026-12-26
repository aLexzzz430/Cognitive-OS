"""Verify saved evidence offline. Never downloads models or contacts a provider."""
from pathlib import Path
import csv, json, hashlib, datetime, sys, argparse
from collect import arch, cases, prompt, sha, models, slug
from score import ROOT, compute, read

def require(test, msg):
    if not test:
        raise ValueError(msg)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--upstream', type=Path, help='trusted checkout at e20d2ff')
    args = p.parse_args()
    base = ROOT
    manifest = read('manifest.json')
    for name,digest in manifest.items():
        require(hashlib.sha256((base/name).read_bytes()).hexdigest()==digest, name+' changed')
    for name in ['README.md','prompts.md','sources.md','comparison.csv','synthesis.md','summary.md',
                 'collect.py','score.py','verify.py','gateway_results.json','gateway_probe.py']:
        require(name in manifest, 'missing '+name)
    names = [slug(m) for m in models if (ROOT/'raw_outputs'/(slug(m)+'.json')).exists()]
    require(len(names)>=8 and len(names)==len(set(names)),'distinct systems')
    require(len(list((base/'raw_outputs').glob('*.json')))==len(names),'unmatched raw output')
    require(len(list((base/'probes').glob('*.json')))==len(names),'unmatched decision set')
    digests=set()
    for m in names:
        a=read('raw_outputs/'+m+'.json')
        require(a['prompt']==arch and sha(arch)==a['prompt_sha256'],m+' prompt')
        require(a['response'].strip() and sha(a['response'])==a['output_sha256'],m+' answer')
        require(a['model'] in models and slug(a['model'])==m and a['seed']==811,m+' ID')
        require(len(a['digest'])==64 and a['ollama'],m+' source')
        digests.add(a['digest'])
        samples=read('probes/'+m+'.json')
        require(len(samples)==60 and {(x['case'],x['round']) for x in samples}==
                {(i,r) for i in range(1,13) for r in range(1,6)},m+' incomplete')
        for row in [a]+samples:
            require(datetime.datetime.fromisoformat(row['utc']).utcoffset()==datetime.timedelta(0),m+' time')
            require(row['provider_model']==a['model'] and row['done'] is True,m+' completion')
            if 'case' in row:
                require(row['seed']==4100+100*(row['round']-1)+row['case']-1,m+' seed')
                require(row['prompt_sha256']==sha(prompt(row['case']-1)),m+' probe hash')
    require(len(digests)==len(names),'duplicate model digest')
    with (base/'comparison.csv').open(encoding='utf8',newline='') as f:
        comp=list(csv.DictReader(f))
    dims=['memory','planning','learning','tools','world','governance','evaluation','persistence',
          'coordination','feasibility','distinctive_idea_or_gap']
    require(len(comp)==len(names)*11,'matrix size')
    for m in names:
        raw=read('raw_outputs/'+m+'.json')['response'].splitlines()
        subset=[r for r in comp if r['system']==m]
        require([r['dimension'] for r in subset]==dims,m+' dimensions')
        for r in subset:
            require(r['assessment'].strip() and r['source']=='raw_outputs/'+m+'.json',m+' analysis')
            if r['line']:
                line=int(r['line'])
                require(0<line<=len(raw) and raw[line-1].strip()==r['source_line'],m+' anchor')
            else:
                require(r['coverage']=='omitted' and r['source_line']=='',m+' omitted')
    for filename,expected in compute(names).items():
        require((base/filename).read_text(encoding='utf8')==expected,filename+' inconsistent')
    from recovery import regression
    regression()
    controls=read('gateway_results.json')
    require(len(controls)==18,'control count')
    for r in controls:
        require(r['primary_calls']==1,'primary called multiple times')
        require(r['fallback_calls']==int(r['route']!='native' and not r['adapter_ok']),str(r))
    if args.upstream:
        from gateway_probe import experiment
        require(experiment(args.upstream)==controls,'upstream behavior changed')
    print(f'PASS  {len(names)} proposals | {len(comp)} assessments | {60*len(names)} decisions | '
          f'{len(controls)} gateway records | {len(manifest)} hashes')
    print('Gateway replay passed.' if args.upstream else 'Stored gateway records checked. Pass --upstream for live code replay.')

if __name__=='__main__':
    main()
