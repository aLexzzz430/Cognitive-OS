# Source and handling record

The counted cohort uses one architecture response per local Ollama tag. All names below identify model projects. Distinct releases may share training data or architecture. The number of projects does not measure statistical independence. All counted runs were local on Windows on 25 December 2026. Links point to the model catalog. The request settings are in [prompts.md](prompts.md). The local identifiers, digests, token counts and UTC run times are in the records. TinyLlama and Llama 3.2 are different model projects with related architecture. Count them as systems, without assuming independent lineages.

| Model | Proposal UTC | Ollama version | Local digest prefix | Answer | Decision records |
|---|---|---|---|---|---|
| [llama3.2:3b](https://ollama.com/library/llama3.2:3b) | 18:39:41 | 0.40.22 | `a80c4f17acd5` | [Original](raw_outputs/llama3.2.json) | [60 calls](probes/llama3.2.json) |
| [qwen3.5:4b](https://ollama.com/library/qwen3.5:4b) | 18:42:29 | 0.40.22 | `e0b8c85c75aa` | [Original](raw_outputs/qwen3.5.json) | [60 calls](probes/qwen3.5.json) |
| [smollm2:1.7b](https://ollama.com/library/smollm2:1.7b) | 18:45:45 | 0.40.22 | `cef4a1e09247` | [Original](raw_outputs/smollm2.json) | [60 calls](probes/smollm2.json) |
| [gemma3:1b](https://ollama.com/library/gemma3:1b) | 18:43:36 | 0.40.22 | `97558784bdc9` | [Original](raw_outputs/gemma3.json) | [60 calls](probes/gemma3.json) |
| [granite3.3:2b](https://ollama.com/library/granite3.3:2b) | 18:50:41 | 0.40.22 | `07bd1f170855` | [Original](raw_outputs/granite3.3.json) | [60 calls](probes/granite3.3.json) |
| [falcon3:3b](https://ollama.com/library/falcon3:3b) | 18:54:28 | 0.40.22 | `784a7eab5b89` | [Original](raw_outputs/falcon3.json) | [60 calls](probes/falcon3.json) |
| [phi3.5:3.8b](https://ollama.com/library/phi3.5:3.8b) | 18:51:14 | 0.40.22 | `61819fb370a3` | [Original](raw_outputs/phi3.5.json) | [60 calls](probes/phi3.5.json) |
| [ministral-3:3b](https://ollama.com/library/ministral-3:3b) | 18:56:08 | 0.40.22 | `f04aa1c738f6` | [Original](raw_outputs/ministral-3.json) | [60 calls](probes/ministral-3.json) |
| [stablelm2:1.6b](https://ollama.com/library/stablelm2:1.6b) | 19:01:20 | 0.40.22 | `714a6116cffa` | [Original](raw_outputs/stablelm2.json) | [60 calls](probes/stablelm2.json) |
| [tinyllama:1.1b](https://ollama.com/library/tinyllama:1.1b) | 19:02:51 | 0.40.22 | `2644915ede35` | [Original](raw_outputs/tinyllama.json) | [60 calls](probes/tinyllama.json) |

## What was preserved

The response strings are unchanged. The collector selected final text and operational metadata from Ollama's generate responses. The shared packet contains only final responses and selected public collection metadata. JSON was serialized for storage. Prompt and output checksums cover the decoded UTF-8 strings. Probe files store a prompt digest and the case index for reconstruction from [the acquisition script](collect.py). SHA-256 checks detect changes to this copy. They do not independently authenticate model authorship.

OpenAI Codex designed the study, operated the local collection, wrote the analysis and code, and reviewed the answers. There was no independent human scoring pass. Codex is excluded from the model count. The comparison is an interpretation. Line numbers count from one in the decoded response field including blank lines. A source line is a navigation aid. The assessment can also refer to the trace or a missing detail elsewhere in the same response.

## Pilot and collection incidents

Three records from 18 December used an earlier prompt. None contribute to the count. Qwen 3.5 9B and DeepSeek R1 8B had a true completion flag and zero final characters. Llama 3.2 3B supplied 5,123 characters. The pilot records do not reveal the cause of either empty completion. Qwen 3.5 4B is a different model size. The fresh runs do not identify the cause of the pilot failures.

The host shared an RTX 3070 Ti with other work. Collectors used separate local Ollama services and both CPU and GPU placement. The initial Llama service switch produced a digest mismatch. The collector refused that mix. The probes used the manifest matching the saved proposal. A SmolLM2 file replacement was interrupted after 56 saved decisions. The valid staged 57th record was recovered and the remaining cases completed. Published records retain the completed sample at each unique case and seed. A new DeepSeek R1 8B attempt on 25 December reached the token cap with only a partial final proposal and mixed reasoning markup. It is excluded entirely, along with its 20 decision samples. The run was stopped. The Ollama registry did not resolve the candidate tags lfm2.5:1.2b and lfm2:1.2b. TinyLlama was added after these failures. All counted systems received the identical instructions. These choices introduce availability bias.

The packaged collection entry point accepts one model tag at a time. The live jobs were scheduled across several loopback ports. For reuse, the CLI now separates fresh runs from the packet, retries interrupted file replacements and lists only counted systems. The user prompts, inference parameters and seed generation are unchanged. Local model tags can move. A real-time rerun may differ even with the same seed.
