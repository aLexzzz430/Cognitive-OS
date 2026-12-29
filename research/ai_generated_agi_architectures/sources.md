# Sources and provenance

Collected locally on 29 December 2026 UTC. These are independent calls to eight instruction-tuned checkpoints, with no provider-side APIs. Some families share architectural ingredients. The sample is neither a random sample nor eight independent lines of research.

| Key and raw record | Publisher and checkpoint | Q4_K_M file repository on ModelScope |
|---|---|---|
| [qwen](raw_outputs/qwen.json) | [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | [Qwen](https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF) |
| [smol](raw_outputs/smol.json) | [Hugging Face SmolLM2 1.7B Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | [HuggingFaceTB](https://modelscope.cn/models/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF) |
| [olmo](raw_outputs/olmo.json) | [Allen AI OLMo 2 0425 1B Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | [Unsloth](https://modelscope.cn/models/unsloth/OLMo-2-0425-1B-Instruct-GGUF) |
| [granite](raw_outputs/granite.json) | [IBM Granite 3.3 2B Instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) | [Unsloth](https://modelscope.cn/models/unsloth/granite-3.3-2b-instruct-GGUF) |
| [tiny](raw_outputs/tiny.json) | [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | [TheBloke](https://modelscope.cn/models/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) |
| [phi](raw_outputs/phi.json) | [Microsoft Phi-4 Mini Instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | [Unsloth](https://modelscope.cn/models/unsloth/Phi-4-mini-instruct-GGUF) |
| [mistral](raw_outputs/mistral.json) | [Mistral AI Ministral 3 3B Instruct 2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | [Unsloth](https://modelscope.cn/models/unsloth/Ministral-3-3B-Instruct-2512-GGUF) |
| [danube](raw_outputs/danube.json) | [H2O.ai Danube3 4B Chat](https://huggingface.co/h2oai/h2o-danube3-4b-chat) | [Bartowski](https://modelscope.cn/models/bartowski/h2o-danube3-4b-chat-GGUF) |

## Collection trail

- [node-llama-cpp 3.22.5](https://www.npmjs.com/package/node-llama-cpp/v/3.22.5) on Windows x64, Node 24.24.0. The file metadata was read from ModelScope, and each complete weight file matched the published SHA-256 before use. The recorded revision is the file revision returned by the listing. The download URL can move with the default branch. Compare the digest when reproducing.
- The raw record stores the model response string returned by the chat library, escaped only for JSON storage. No human edits to the responses. Decoding can stop at a field or token limit. Awkward fragments, contradictions and repetitive language are preserved. No weights, private conversations or user media are included.
- Backend caveats observed during collection include a control-token type adjustment for Qwen and a warning that sliding-window attention was disabled for Phi. The results describe these specific local runs. They should not be treated as a ranking of the original checkpoints.
- The independent replay uses synthetic inputs. No conclusions rely on factual assertions about cost or performance made inside model outputs.
- The stated contract and case labels are an experimental design choice for [issue 5](https://github.com/aLexzzz430/Cognitive-OS/issues/5). Repository references in [synthesis.md](synthesis.md) use commit `e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca`. No claims of a defect, benchmark result or successful integration in the production runtime are made.
