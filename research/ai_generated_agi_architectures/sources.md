# Sources and provenance

## Model runs

Each row links a transcript, the upstream model card and the pinned GGUF repository revision. Dates use UTC. The first and last timestamps of each run are in its JSON file. The model cards and public repository metadata were consulted on 2027-01-01. The weights came from public, ungated Hugging Face repositories. All inference was local.

| Run | Model and developer | GGUF publisher and format | Chat wrapper | Run date |
| --- | --- | --- | --- | --- |
| [qwen](raw_outputs/qwen.json) | [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · Qwen | [Qwen Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) | Qwen | 2027-01-01 |
| [granite](raw_outputs/granite.json) | [Granite 4.0 350M](https://huggingface.co/ibm-granite/granite-4.0-350m) · IBM Granite | [ibm-granite Q4_K_M](https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF/tree/e9eb7109c8415b16669bb0a2207c151babc4d18a) | JinjaTemplate | 2027-01-01 |
| [minicpm](raw_outputs/minicpm.json) | [MiniCPM4-0.5B](https://huggingface.co/openbmb/MiniCPM4-0.5B) · OpenBMB | [mradermacher Q4_K_M](https://huggingface.co/mradermacher/MiniCPM4-0.5B-GGUF/tree/232b2c20f1350b2dc667684f88c0737d7a070c2f) | ChatML | 2027-01-01 |
| [ernie](raw_outputs/ernie.json) | [ERNIE 4.5 0.3B PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT) · Baidu | [unsloth Q4_K_M](https://huggingface.co/unsloth/ERNIE-4.5-0.3B-PT-GGUF/tree/32b9743ef4cb56af53d71a6ab4b822d191ccb4fc) | JinjaTemplate | 2027-01-01 |
| [smol](raw_outputs/smol.json) | [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · Hugging Face | [HuggingFaceTB Q8_0](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/tree/593b5a2e04c8f3e4ee880263f93e0bd2901ad47f) | ChatML | 2027-01-01 |
| [tinyllama](raw_outputs/tinyllama.json) | [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) · TinyLlama | [TheBloke Q4_K_M](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465) | JinjaTemplate | 2027-01-01 |
| [olmo](raw_outputs/olmo.json) | [OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) · Allen Institute for AI | [allenai Q4_K_M](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/tree/62f8c199538474c3e33ed5d7e0580abd66686a27) | JinjaTemplate | 2027-01-01 |
| [danube](raw_outputs/danube.json) | [h2o-danube2-1.8b-chat](https://huggingface.co/h2oai/h2o-danube2-1.8b-chat) · H2O.ai | [mradermacher Q4_K_M](https://huggingface.co/mradermacher/h2o-danube2-1.8b-chat-GGUF/tree/6e8c26c460953c2a2d841fcce23d5f9b381348c0) | JinjaTemplate | 2027-01-01 |

[models.json](models.json) pins the filename, byte count, revision and SHA-256 for each file. File digests were checked against public LFS metadata, then checked again before inference. Seven GGUF cards list Apache-2.0. The [OLMo GGUF card](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF) points to [AI2's upstream card](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct), which lists Apache-2.0. This packet includes no weights, provider account material or inference service transcripts.

The sample spans compact releases that could run locally. It mixes pretraining, chat and instruction variants, model sizes, wrappers and quantization levels. In particular, ERNIE is the PT release, and SmolLM2 uses Q8_0. The comparison applies to these artifacts under this protocol. The eight models do not represent independent training data or a controlled study of architecture families.

## What was generated and what was edited

- **Raw files.** Each `raw_outputs/<id>.json` is the collector's JSON file. P1–P3 are the library's returned `responseText` values, with stop reasons. Raw strings retain repetitions, mistakes and cutoffs. For each case the three literal response letters are concatenated in presentation order. The wrapper may strip special tokens. The collector records response text after decoding. No manual rewriting, translation or completion was applied.
- **Control.** [copy_check.csv](copy_check.csv) is a transcription of separate collector runs. The only transformation of replies is concatenation in C, A, B request order. All timestamps come from the run records. The optional `--copy` branch was added after the first five systems. The main prompts, data and sampling settings stayed fixed.
- **Analysis.** OpenAI Codex prepared the prompts, ran the local collection, wrote the comparison and synthesis, and performed the checks. It is excluded from the eight sampled systems. The matrix includes interpretations and engineering judgments by this analyst. The excerpts in its last columns are contiguous strings from the specified responses. No independent human rating or inter-rater agreement is claimed. The [pilot](prompts.md#collection-controls-and-pilot) is excluded.
- **Data boundary.** Inputs consist of the published questions and synthetic indexing events. The text generated by each model is evidence of what it said. Its claims have no automatic authority over policy or tool execution.

## Reproducing a run

The offline checks in [README.md](README.md) do not need Node or model downloads. For fresh inference the reference environment was Windows x64, Node v24.22.3, pnpm 11.25.0, [node-llama-cpp 3.22.5](https://www.npmjs.com/package/node-llama-cpp/v/3.22.5) and the matching [CPU package](https://www.npmjs.com/package/@node-llama-cpp/win-x64/v/3.22.5). GPU offload and local builds were disabled. The native package reported `ggml-org/llama.cpp` with release string `v1.0.0`. That value is recorded verbatim and does not identify a specific upstream commit. The packaged `llama-addon.node` had SHA-256 `125f2860f8158114e2f7fc34ac93de75d28c77046b872e4648d8c207890bb6c3`.

On Qwen the loader warned that it was overriding the type of token 128247 (`</s>`). The default runtime behavior was retained. The published collector normalizes CRLF in the protocol to LF for the hash. The original input already used LF. A separate Qwen copy check with CRLF files reproduced the LF record except for timestamps. This check is excluded from the table.

1. Copy `collect.mjs`, `protocol.json` and `models.json` to an empty directory. Keep it outside the repository. Use the exact file in the relevant GGUF link above. Its public download path is `https://huggingface.co/{repo}/resolve/{revision}/{file}` with fields from the manifest.
2. In that directory, save this `package.json` for the Windows CPU build.

```json
{
  "name": "local-proposal-audit",
  "private": true,
  "type": "module",
  "version": "0.0.0",
  "dependencies": {
    "node-llama-cpp": "3.22.5",
    "@node-llama-cpp/win-x64": "3.22.5"
  }
}
```

These PowerShell commands install the dependencies and run Qwen once its GGUF file is in the directory.

```powershell
pnpm install --ignore-scripts --no-optional
$env:NODE_LLAMA_CPP_SKIP_DOWNLOAD = "true"
node collect.mjs qwen qwen2.5-0.5b-instruct-q4_k_m.gguf fresh-qwen.json
node collect.mjs qwen qwen2.5-0.5b-instruct-q4_k_m.gguf fresh-copy.json --copy
```

For a different model, substitute the exact run ID and GGUF filename, and choose unused output paths. The collector refuses to overwrite a file. Compare the returned text and letter sequences separately from timestamps. Runtime and hardware differences may change greedy decoding. The saved transcripts are the inputs to the reported numbers.

## Repository evidence

The [issue](https://github.com/aLexzzz430/Cognitive-OS/issues/5) defines the deliverables. The runtime observations use [Cognitive-OS at e20d2ff](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca). In particular, see [pattern fields](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/failure_learning.py#L126-L138), [record or reuse a lesson](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/state_store.py#L769-L844), [event storage](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/state_store.py#L430-L470), [event retention](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/runtime/state_store.py#L564-L593) and [approval decisions](https://github.com/aLexzzz430/Cognitive-OS/blob/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca/core/orchestration/execution_control.py#L887-L1104). A later revision may change these observations.
