# Model and collection record

All eight systems ran locally on **2026-12-27 UTC**. Exact start and finish times are in each turn. Model names here identify particular quantized files. The linked repositories are the distributors of those files. The first two are LokalBot variants. Results apply to these artifacts and settings.

| Answer file | Model family and origin | GGUF distributor and pinned file |
| --- | --- | --- |
| [qwen](raw_outputs/qwen.json) | Qwen3.5 4B, Alibaba | stevyhacker · [Qwen3.5-4B-LokalBot-v4-Q4_K_M.gguf](https://huggingface.co/stevyhacker/Qwen3.5-4B-LokalBot-GGUF/blob/b7c9e3308abcf996350e35c9dc97d9590bf6a00a/Qwen3.5-4B-LokalBot-v4-Q4_K_M.gguf) |
| [gemma](raw_outputs/gemma.json) | Gemma 4 E2B, Google | stevyhacker · [Gemma-4-E2B-LokalBot-v4-i1-Q6_K.gguf](https://huggingface.co/stevyhacker/Gemma-4-E2B-LokalBot-GGUF/blob/e089648312aee558514a13dbbd4efb19a0b3eb25/Gemma-4-E2B-LokalBot-v4-i1-Q6_K.gguf) |
| [minicpm](raw_outputs/minicpm.json) | MiniCPM4 0.5B QAT, OpenBMB | openbmb · [MiniCPM4-0.5B-QAT-Int4_gptq_aware_q4_0.gguf](https://huggingface.co/openbmb/MiniCPM4-0.5B-QAT-Int4-GGUF/blob/4d70679dbea99c0dfa7bef0c6fa1bffc25997246/MiniCPM4-0.5B-QAT-Int4_gptq_aware_q4_0.gguf) |
| [olmo](raw_outputs/olmo.json) | OLMo 2 0425 1B Instruct, Ai2 | allenai · [OLMo-2-0425-1B-Instruct-Q4_K_M.gguf](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/blob/62f8c199538474c3e33ed5d7e0580abd66686a27/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf) |
| [smol](raw_outputs/smol.json) | SmolLM2 1.7B Instruct, Hugging Face | HuggingFaceTB · [smollm2-1.7b-instruct-q4_k_m.gguf](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/blob/2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf) |
| [granite](raw_outputs/granite.json) | Granite 3.3 2B Instruct, IBM | ibm-granite · [granite-3.3-2b-instruct-Q4_K_M.gguf](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/blob/7cdf86ccd1f1bb3491c9b7017b033f2e51367397/granite-3.3-2b-instruct-Q4_K_M.gguf) |
| [phi](raw_outputs/phi.json) | Phi 3.5 Mini Instruct, Microsoft | bartowski · [Phi-3.5-mini-instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/blob/6d70da17e749a471ccb62ade694486011a75cda3/Phi-3.5-mini-instruct-Q4_K_M.gguf) |
| [ministral](raw_outputs/ministral.json) | Ministral 3 3B Instruct 2512, Mistral AI | unsloth · [Ministral-3-3B-Instruct-2512-Q4_K_M.gguf](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/blob/7564922f37fa5bbb62b87f09a55c12f1f91d7a6a/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf) |

## Runtime and authorship

- [llama.cpp build 13604](https://github.com/ggml-org/llama.cpp/commit/eab7ba7ff), version 1.2.0-dev on Windows x86-64, Python 3.14.10, one workstation with an NVIDIA GeForce RTX 4090. Each loaded GGUF was checked against [models.json](protocol/models.json). No remote inference service was used.
- The underlying [Cognitive-OS revision](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca) was used for the synthetic ledger example. The museum, dates, workers and records are fictional.
- OpenAI Codex assisted with experiment design, execution, verification, code and editorial analysis. Only the eight named local artifacts produced scored answers. No human edits were made to the answer strings. The archive groups requests by model, lifts the common name and model digest to file level, and omits transport envelopes and server logs. CSV cells decode JSON fields directly. The analysis and combined design are separate interpretations.
- The packet includes no weights, input documents from real collections, private instructions, account data or credentials. Generated statements about costs, algorithms and safety are unverified proposals. Review them as data. Model-specific use terms remain with their respective publishers.
