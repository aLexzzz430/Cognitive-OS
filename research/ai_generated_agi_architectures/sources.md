# Sources and provenance

Collected on 2026-12-27 UTC from public GGUF files on Hugging Face. Each model was run locally in a fresh offline llama.cpp process per prompt. The model card identifies the original family and its listed license. The second link in each row identifies the exact quantization and uploader, including third-party conversions. The timestamp marks the start of the architecture run.

| ID and proposal | Provider / original model | Card license | GGUF at fixed revision | Start (UTC) | Decision text |
| --- | --- | --- | --- | --- | --- |
| [smollm](raw_outputs/smollm.txt) | [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | Apache-2.0 | [HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/blob/2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf) | 2026-12-27T00:33:49Z | [replies](probes/smollm.json) |
| [qwen](raw_outputs/qwen.txt) | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Apache-2.0 | [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf) | 2026-12-27T00:31:50Z | [replies](probes/qwen.json) |
| [tinyllama](raw_outputs/tinyllama.txt) | [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | Apache-2.0 | [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/blob/52e7645ba7c309695bec7ac98f4f005b139cf465/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf) | 2026-12-27T00:35:08Z | [replies](probes/tinyllama.json) |
| [olmo](raw_outputs/olmo.txt) | [allenai/OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | Apache-2.0 | [allenai/OLMo-2-0425-1B-Instruct-GGUF](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/blob/62f8c199538474c3e33ed5d7e0580abd66686a27/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf) | 2026-12-27T00:37:04Z | [replies](probes/olmo.json) |
| [yi](raw_outputs/yi.txt) | [01-ai/Yi-1.5-6B-Chat](https://huggingface.co/01-ai/Yi-1.5-6B-Chat) | Apache-2.0 | [bartowski/Yi-1.5-6B-Chat-GGUF](https://huggingface.co/bartowski/Yi-1.5-6B-Chat-GGUF/blob/d91a0cede594cb9f627e4601b8660b55d09dd3c2/Yi-1.5-6B-Chat-Q4_K_M.gguf) | 2026-12-27T00:44:52Z | [replies](probes/yi.json) |
| [ministral](raw_outputs/ministral.txt) | [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Apache-2.0 | [bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF](https://huggingface.co/bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF/blob/0a9035302dea19872c96076896304552890a73c2/mistralai_Ministral-3-3B-Instruct-2512-Q4_K_M.gguf) | 2026-12-27T00:53:34Z | [replies](probes/ministral.json) |
| [granite](raw_outputs/granite.txt) | [ibm-granite/granite-3.3-2b-instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) | Apache-2.0 | [ibm-granite/granite-3.3-2b-instruct-GGUF](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/blob/7cdf86ccd1f1bb3491c9b7017b033f2e51367397/granite-3.3-2b-instruct-Q4_K_M.gguf) | 2026-12-27T00:58:12Z | [replies](probes/granite.json) |
| [phi](raw_outputs/phi.txt) | [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) | MIT | [microsoft/Phi-3-mini-4k-instruct-gguf](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/blob/a64113399c2f6b8ad3e11c394733a2ddadaa7f33/Phi-3-mini-4k-instruct-q4.gguf) | 2026-12-27T00:58:42Z | [replies](probes/phi.json) |
| [minicpm](raw_outputs/minicpm.txt) | [openbmb/MiniCPM4-8B](https://huggingface.co/openbmb/MiniCPM4-8B) | Apache-2.0 | [openbmb/MiniCPM4-8B-GGUF](https://huggingface.co/openbmb/MiniCPM4-8B-GGUF/blob/5e4751f57b110a0318cee65ec82109bad89c12b8/MiniCPM4-8B-Q4_K_M.gguf) | 2026-12-27T00:45:25Z | [replies](probes/minicpm.json) |

[weights.csv](weights.csv) gives the repository, revision, filename, byte size and SHA-256 digest for each file. Size and digest were checked against the Hugging Face file metadata before use. No model weights are included.

## Replaying a generation

The runner used [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/525dba5653262812d0a607e9ef1d81a9c74a2fee), build `b13719-525dba565`, Linux ARM64 CPU, four inference threads. The container image was `ghcr.io/ggml-org/llama.cpp@sha256:90cf3764864fc6de55188781840f8c02ccb8df2011bd6219b3a671a4066db2d5`. The following reproduces the inference settings with a compatible local build.

```sh
# Set MODEL to a verified GGUF, PROMPT to a block from prompts.md, LIMIT to its token budget.
llama-cli -m "$MODEL" -f "$PROMPT" -t 4 -c 2048 -n "$LIMIT" \
  --single-turn --offline --temp 0 --seed 42 --no-display-prompt \
  --no-show-timings --color off --reasoning off --no-mmproj
```

Use 1344 for the architecture question, 192 for the joint decision probe and 24 for each individual case. No custom system message was added. The supplied GGUF chat templates may differ. The processes had no network access and saw only the selected model and prompt as read-only input mounts. CPU quotas were four cores except for the individual Yi cases, which used two. Four inference threads were requested throughout.

[collection.csv](collection.csv) records each process start in UTC and the SHA-256 of the original console output stream. Its prompt IDs are `design`, `probe`, and A through H. Starts can interleave across models. Capture hashes include progress indicators, so they are inventory records, not targets for bit-for-bit regeneration. Different builds, kernels, quantizations and templates may change the generated text even with greedy decoding.

## Editing and disclosure

- OpenAI Codex added the SQLite follow-up after the initial synthesis. Its 90 schedules are permutations of six synthetic operations. They are separate from the 90 model generations. No additional model responses were collected and the original prompts, replies and scores are unchanged.

- OpenAI Codex prepared the prompts, operated the local runner, coded the comparison, wrote the analysis and executed the tests for the submitting account. Codex is not counted among the sampled models. The paper makes no claim of independent human scoring.
- Each proposal is the first successful response to its question. Only the CLI banner, command list, echoed input preview, exit message, outer blank lines and trailing line whitespace were removed. The CLI abbreviates the displayed input preview. The full file was passed via `-f`. No missing endings, absent sections or contradictory statements were repaired.
- The probe JSON files preserve the response bodies as strings with the same console framing removed. Quoting and line breaks use JSON escaping. Yi emitted literal template-like text in the batch answer. It is preserved as generated text. The packet includes no private instructions or account content.
- TinyLlama’s proposal ends mid-section. Its batch answer also ends abruptly. These are limitations of the collected samples. A ninth family, MiniCPM, was added after observing the incomplete proposal. The original remains in every table. All nine listed models were accessible.
- Batch scoring was defined before the first decision run. The individual prompts were added after the first two batches, and the duplicate sensitivity calculation after seeing Yi. These are exploratory analyses. No response was replaced based on its score.
- [SHA256SUMS](SHA256SUMS) covers the prompt document and the 18 preserved response files as committed with LF newlines. [checks.py](checks.py) checks those files, the table shape and the result calculations. Checksums can detect a changed file relative to this version. They do not establish authorship or independently attest that inference occurred.
