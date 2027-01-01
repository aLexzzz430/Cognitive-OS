// Optional local inference. The offline audit needs only Python's standard library.
import { createHash } from "node:crypto";
import { createReadStream, existsSync, readFileSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { getLlama, LlamaChatSession } from "node-llama-cpp";

function describe(event) {
  const [tool, outcome] = event.split(":");
  if (tool === "backup") return "backup success";
  const primary = "primary revision " + tool.slice(1);
  return primary + (outcome === "ok" ? " success" : " timeout ID " + outcome);
}

function question(spec, example, order) {
  return [
    spec.policy,
    "Current primary revision " + example.current + ". Input " + example.input +
      ". Backup " + example.backup + ".",
    "Events in order: " + example.events.map(describe).join(", ") + ".",
    ...Array.from(order, (label, index) => "ABC"[index] + ". " + spec.labels[label]),
    "Answer with A, B or C."
  ].join("\n");
}

const [id, modelPath, outputPath, mode] = process.argv.slice(2);
if (!id || !modelPath || !outputPath || (mode && mode !== "--copy")) {
  throw new Error("Usage: node collect.mjs ID MODEL.gguf OUTPUT.json [--copy]");
}
if (existsSync(outputPath)) throw new Error("Choose a new output file");
const specText = readFileSync(new URL("protocol.json", import.meta.url), "utf8").replaceAll("\r\n", "\n");
const spec = JSON.parse(specText);
const manifest = JSON.parse(readFileSync(new URL("models.json", import.meta.url)));
const info = manifest[id];
if (!info || basename(modelPath) !== info.file) throw new Error("Unknown model or filename");
const sha = createHash("sha256");
for await (const buf of createReadStream(modelPath)) sha.update(buf);
if (sha.digest("hex") !== info.sha256) throw new Error("Model checksum mismatch");

const llama = await getLlama({gpu: false, build: "never", usePrebuiltBinaries: true});
try {
  const model = await llama.loadModel({modelPath: resolve(modelPath), gpuLayers: 0});
  const context = await model.createContext({contextSize: 2048, threads: 3, batchSize: 256});
  const sequence = context.getSequence();
  const choice = await llama.createGrammar({grammar: 'root ::= "A" | "B" | "C"'});
  const session = new LlamaChatSession({contextSequence: sequence, systemPrompt: ""});
  const record = {
    id,
    modelSha256: info.sha256,
    protocolSha256: createHash("sha256").update(specText).digest("hex"),
    node: process.version,
    engine: llama.llamaCppRelease,
    wrapper: session.chatWrapper.wrapperName,
    startedUTC: new Date().toISOString()
  };
  async function ask(text, constrained) {
    session.resetChatHistory();
    const out = await session.promptWithMeta(text, {
      temperature: 0, seed: 42,
      repeatPenalty: constrained ? false : {
        lastTokens: 128, penalty: 1.12, frequencyPenalty: 0.15, penalizeNewLine: false
      },
      maxTokens: constrained ? 1 : 256,
      ...(constrained ? {grammar: choice} : {})
    });
    return {text: out.responseText, stop: out.stopReason};
  }
  if (mode === "--copy") {
    // Post hoc format check in a separate process. No policy examples here.
    record.copy = [];
    for (const target of "CAB") {
      const prompt = "Copy the letter " + target + ". Reply with that single letter only.";
      const answer = await ask(prompt, true);
      record.copy.push({target, ...answer});
    }
  } else {
    record.proposal = [];
    for (const prompt of spec.architecture) {
      const answer = await ask(prompt, false);
      record.proposal.push(answer);
      console.log(id, record.wrapper, answer.stop, answer.text.length, "characters");
    }
    record.choices = {};
    for (const example of spec.cases) {
      const row = [];
      for (const order of spec.orders) {
        const out = await ask(question(spec, example, order), true);
        if (!/^[ABC]$/.test(out.text)) throw new Error("No single letter for " + example.id);
        row.push(out.text);
      }
      record.choices[example.id] = row.join("");
    }
  }
  record.finishedUTC = new Date().toISOString();
  writeFileSync(outputPath, JSON.stringify(record, null, 2) + "\n", {flag: "wx"});
  console.log(id, record.finishedUTC, record.choices ?? record.copy);
  session.dispose();
  await context.dispose();
  await model.dispose();
} finally {
  await llama.dispose();
}
