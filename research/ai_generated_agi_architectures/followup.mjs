import { getLlama, LlamaChatSession } from 'node-llama-cpp';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';

const [, , dir, key] = process.argv;
const source = 'raw_outputs/'+key+'.json';
const rec = JSON.parse(readFileSync(source,'utf8'));
if (rec.key !== key || rec.followup || !existsSync(join(dir,key+'.gguf'))) throw Error('Invalid follow-up');
const read = f=>readFileSync(f,'utf8').replaceAll('\r\n','\n').trim();
const names = ['move','replace','rename','policy'];
const full = read('prompt.txt');
const [rules, rows] = full.split(' rechecks both.\n');
const header = rules.slice(rules.indexOf('The stored visual'))+' rechecks both.\n';
const edits = rows.split('\n');
const llama = await getLlama({gpu:'vulkan',build:'never'});
try {
    const model = await llama.loadModel({modelPath:join(dir,key+'.gguf')});
    const runs = [];
    async function ask(text, order) {
        const context = await model.createContext({contextSize:2048,threads:4});
        const session = new LlamaChatSession({contextSequence:context.getSequence(),systemPrompt:''});
        const grammar = order ? await llama.createGrammarForJsonSchema({
            type:'object', properties:Object.fromEntries(order.map(i=>[names[i],{enum:['RR','RC','CR','CC']}])),
            additionalProperties:false
        }) : undefined;
        const maxTokens = order ? 110 : 540;
        const startedUTC = new Date().toISOString();
        const output = await session.prompt(text,{temperature:0,seed:20261229,maxTokens,grammar});
        const finishedUTC = new Date().toISOString();
        if (order) grammar.parse(output);
        runs.push({type:order ? 'probe' : 'memo', order, maxTokens, startedUTC, finishedUTC,
            promptSHA256:createHash('sha256').update(text).digest('hex'),output});
        await context.dispose();
    }
    await ask(read('memo.txt'));
    for (const order of [[0,1,2,3],[3,2,1,0]]) {
        await ask(header+order.map(i=>edits[i]).join('\n'),order);
    }
    rec.followup=runs;
    writeFileSync(source,JSON.stringify(rec,null,2)+'\n');
    console.log(key, runs[0].output.slice(0,80), runs.slice(1).map(r=>JSON.parse(r.output)));
} finally {await llama.dispose();}
