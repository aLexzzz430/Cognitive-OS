import { getLlama, LlamaChatSession } from 'node-llama-cpp';
import { readFileSync, writeFileSync, existsSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

// node collect.mjs <directory containing key.gguf and key.json> <key>
const [, , dir, key] = process.argv;
if (!/^(qwen|olmo|smol|granite|phi|mistral|tiny|danube)$/.test(key)) throw Error('Unknown model key');
const meta = JSON.parse(readFileSync(join(dir, key+'.json'), 'utf8'));
const prompt = readFileSync('prompt.txt','utf8').replaceAll('\r\n','\n').trim();
const out = 'raw_outputs/'+key+'.json';
mkdirSync('raw_outputs', {recursive:true});
if (existsSync(out)) throw Error('Run already present');
const design = 'memory planning learning tools world governance evaluation persistence orchestration feasibility insight'.split(' ');
const cases = ['move','replace','rename','policy'];
const schema = {type:'object',properties:{
    ...Object.fromEntries(design.map(k=>[k,{type:'string',minLength:1,maxLength:240}])),
    ...Object.fromEntries(cases.map(k=>[k,{enum:['RR','RC','CR','CC']}]))
},additionalProperties:false};
const opts = {maxTokens:1340, temperature:0, seed:20261229};
const llama = await getLlama({gpu:'vulkan', build:'never'});
try {
    const grammar = await llama.createGrammarForJsonSchema(schema);
    const model = await llama.loadModel({modelPath:join(dir,key+'.gguf')});
    const context = await model.createContext({contextSize:2048,threads:4});
    const session = new LlamaChatSession({contextSequence:context.getSequence(), systemPrompt:''});
    const startedUTC = new Date().toISOString();
    const output = await session.prompt(prompt,{...opts,grammar});
    const finishedUTC = new Date().toISOString();
    const parsed = grammar.parse(output);
    if (![...design,...cases].every(k=>typeof parsed[k]==='string')) throw Error('incomplete');
    const record = {...meta, startedUTC,finishedUTC, engine:'node-llama-cpp 3.22.5', gpu:llama.gpu,
        template:session.chatWrapper.wrapperName, promptSHA256:createHash('sha256').update(prompt).digest('hex'),
        ...opts, output};
    writeFileSync(out,JSON.stringify(record,null,2)+'\n',{flag:'wx'});
    console.log(key, record.template, cases.map(k=>parsed[k]),parsed.insight);
} finally {await llama.dispose();}
