# Collection and sources

On 2026-12-18 UTC, each model ran in a separate local [llama.cpp b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) process on macOS arm64. Collection used the GGUF chat template, a 4,096-token context, one slot, four CPU threads, temperature zero, seed 73019, reasoning disabled and no prompt cache requested. The server used the loopback interface and offline mode. The runner archive was `llama-b13435-bin-macos-arm64.tar.gz`, SHA-256 `b8fc9481304339d3cc5f65765c15a586ac23685a889e7f1c0d72a2e3218240b4`.

Each row links to the base model, its raw reply and the exact Q4_K_M GGUF source revision, byte count and SHA-256. Each weight file was checked before inference. The files are available separately from their distributors.

| Model card | Raw proposal | GGUF record | Declared license | UTC start | Finish |
|---|---|---|---|---|---|
| [arcee-ai/AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) | [afm](raw_outputs/afm/proposal.txt) | [bartowski/arcee-ai_AFM-4.5B-GGUF](provenance/afm.json) | apache-2.0 | 08:28:05 | stop |
| [ibm-granite/granite-3.3-2b-instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) | [granite](raw_outputs/granite/proposal.txt) | [ibm-granite/granite-3.3-2b-instruct-GGUF](provenance/granite.json) | apache-2.0 | 06:48:57 | stop |
| [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | [ministral](raw_outputs/ministral/proposal.txt) | [unsloth/Ministral-3-3B-Instruct-2512-GGUF](provenance/ministral.json) | apache-2.0 | 06:57:12 | length |
| [allenai/OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | [olmo2](raw_outputs/olmo2/proposal.txt) | [unsloth/OLMo-2-0425-1B-Instruct-GGUF](provenance/olmo2.json) | apache-2.0 | 06:45:04 | stop |
| [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | [phi4](raw_outputs/phi4/proposal.txt) | [unsloth/Phi-4-mini-instruct-GGUF](provenance/phi4.json) | mit | 06:54:09 | stop |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | [qwen3](raw_outputs/qwen3/proposal.txt) | [unsloth/Qwen3-4B-Instruct-2507-GGUF](provenance/qwen3.json) | apache-2.0 | 07:02:44 | stop |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | [smollm2](raw_outputs/smollm2/proposal.txt) | [HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF](provenance/smollm2.json) | apache-2.0 | 06:51:06 | stop |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | [tinyllama](raw_outputs/tinyllama/proposal.txt) | [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](provenance/tinyllama.json) | apache-2.0 | 06:42:17 | length |
| [01-ai/Yi-1.5-6B-Chat](https://huggingface.co/01-ai/Yi-1.5-6B-Chat) | [yi](raw_outputs/yi/proposal.txt) | [bartowski/Yi-1.5-6B-Chat-GGUF](provenance/yi.json) | apache-2.0 | 08:46:07 | stop |

TinyLlama reached the output limit during item 7. Ministral reached it in an additional trade-off list after item 11. Yi was initially deferred for local disk space and was later collected using the same protocol. The same model-independent parser handles all outputs, including truncated responses.

## Editorial record

OpenAI Codex assisted with the experiment, collection, scoring, interpretation and writing. No human edits were applied to the raw responses. The collector writes the UTF-8 text of each returned message without adding a newline. The adjacent `record.json` holds the time, prompt and output hashes, token counts and finish reason. Analysis and quoted anchors are separate. No unavailable model has been simulated. The hash checks establish consistency with the stored records. They cannot independently attest the identity of the generator.

## Optional new collection

Use the exact runner release above and a weight file matching the selected record. For example, after verifying the size and SHA-256 against [the Yi record](provenance/yi.json), supply the paths in the two variables below. The output directory must be new.

```sh
python3 -B experiment/collect.py "$LLAMA_SERVER" "$YI_GGUF" yi ../yi-rerun
```

Compare the resulting `record.json` and text files with [the archived run](raw_outputs/yi/). A rerun on another machine can yield different completions. The offline checks in the [README](README.md) need no downloads.
