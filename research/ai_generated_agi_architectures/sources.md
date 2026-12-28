# Collection record

OpenAI Codex prepared the prompts, ran the local experiments, reviewed the answers, wrote the comparison and designed the replay for tyh-1023. The eleven local runs below produced the response files on 28 December 2026 UTC. No human edited the response text. The source of each answer is the named local model, with no remote chat service, search, agent tools or other conversation history.

## Locating a run

[weights.csv](weights.csv) pins each Hugging Face repository, revision, GGUF filename and SHA-256. The files were checked against the publishers' LFS metadata before use. To resolve a weight, use `https://huggingface.co/{repository}/resolve/{revision}/{filename}`. Weights are not redistributed here.

| ID and local responses | Source model | Conversion |
| --- | --- | --- |
| [Granite](raw_outputs/Granite.txt) | [IBM Granite 4.0 1B](https://huggingface.co/ibm-granite/granite-4.0-1b) | IBM Granite |
| [Danube](raw_outputs/Danube.txt) | [H2O Danube3 500M Chat](https://huggingface.co/h2oai/h2o-danube3-500m-chat) | H2O.ai |
| [MiniCPM](raw_outputs/MiniCPM.txt) | [OpenBMB MiniCPM4 0.5B](https://huggingface.co/openbmb/MiniCPM4-0.5B) | mradermacher |
| [Ministral](raw_outputs/Ministral.txt) | [Mistral AI Ministral 3 3B Instruct 2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Unsloth |
| [OLMo](raw_outputs/OLMo.txt) | [Allen AI OLMo 2 0425 1B Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | Allen AI |
| [Phi](raw_outputs/Phi.txt) | [Microsoft Phi 3 Mini 4K Instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf) | Microsoft |
| [Qwen](raw_outputs/Qwen.txt) | [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | Qwen |
| [SmolLM](raw_outputs/SmolLM.txt) | [Hugging Face SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | HuggingFaceTB |
| [TinyLlama](raw_outputs/TinyLlama.txt) | [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | TheBloke |
| [ERNIE](raw_outputs/ERNIE.txt) | [Baidu ERNIE 4.5 0.3B PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT) | Unsloth |
| [BitNet, failed run](raw_outputs/BitNet.txt) | [Microsoft BitNet b1.58 2B 4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | [Tractorman TQ2_0 conversion](https://huggingface.co/Tractorman/bitnet-b1.58-2B-4T-TQ2_0-GGUF) |

Each text file contains the exact two answer strings returned by the chat endpoint. Section labels and one framing newline after each string are added for reading. [calls.csv](calls.csv) stores the request start time, stop reason, token counts, content hashes and the twelve short probe answers per model. Decode `probe_json` as a JSON string, including any whitespace. Hash the prompt and answer separately as UTF-8 with LF line endings. These hashes check the local copy for changes. They cannot independently attest to who generated a response.

## Reproduction settings

The runner was [llama.cpp b13741](https://github.com/ggml-org/llama.cpp/releases/tag/b13741) at `96585a55b`, Windows x64 CPU build. The release ZIP had SHA-256 `dd28a4ee4d7915d3b41505f4d7319091707874d8fdfe9d1420a238f465793b03`. The runner handled chat formatting without a manual template override. No system message was supplied by the collector. Template defaults and tokenization may differ.

For an optional rerun, supply a local weight file and start one server for one model on loopback. Use a free local port and local authentication. No server or weights are needed to check the saved results.

```text
llama-server -m <gguf> --host 127.0.0.1 --port <port> --offline --no-ui --no-slots -np 1 --threads-http 1 --cache-ram 0 --no-context-shift --no-cache-prompt -t 3 -tb 3 --poll 0 --prio -1 -c 2048 -b 128 -ub 128 -ngl 0 --jinja --reasoning off --no-warmup
```

Send each [prompt](prompts.md) separately to the local `/v1/chat/completions` endpoint with this JSON shape. Substitute the exact text and the settings below. Save only the visible `choices[0].message.content` as the answer.

```json
{"messages":[{"role":"user","content":"<prompt>"}],"temperature":0,"seed":73,"max_tokens":1408,"stream":false,"cache_prompt":false,"repeat_penalty":1.0}
```

| Request | Maximum generated tokens | Repeat penalty |
| --- | ---: | ---: |
| architecture | 1408 | 1.0 |
| handoff | 620 | 1.10 |
| All timetable probes | 12 | 1.0 |

For the post hoc format control, start a fresh process for each checkpoint. Repeat only the twelve timetable calls with the additional JSON field below. Save results in [controls.csv](controls.csv), using the same schema and the same model and request IDs as [calls.csv](calls.csv). The grammar is a decoding constraint and never appears in the user message.

```json
{"grammar":"root ::= \"A\" | \"B\""}
```

The exporter checked that the recorded request bodies matched except for this field and that each pair used the same weight file and digest. [verify.py](verify.py) checks the exported prompts, reply strings, control coverage, token limits and matched input counts. These are consistency checks on the files. Reproducing the model calls still requires the weights.

The initial OLMo architecture pilot ran into a 768-token cap. It was repeated with 1408, which became the common cap for that task. Its original short probe calls were retained unchanged. The first six models received the follow-up in fresh processes after the initial runs. MiniCPM, Ministral and Phi received both designs and all probes in a single process per model with independent requests. MiniCPM was included to broaden coverage after two responses became repetitive. There was no per-model wording change or selection of a best sample. Different builds or machines may generate different strings.

After the initial nine systems and their controls, we tried two more checkpoints to get another complete proposal. We ran the same fourteen messages on the BitNet conversion and then on ERNIE, with a separate set of twelve constrained calls for each. Only ERNIE produced a usable design. The BitNet conversion produced repetitive text on both designs. The cause could include conversion or runner compatibility. No conclusion about the original BitNet model follows from this run. Both records are retained so the original nine-model results can be checked separately.

The repository reference is [e20d2ff](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca). All train notices are synthetic. All test counts in this packet come from the saved calls or the supplied replay. Treat claims inside model text as unverified, including any claimed user studies or success rates.
