# Collection log

Dates use Japan Standard Time (UTC+09). Links pin the publicly available MLX conversions used locally. License labels refer to model repository metadata at collection, not an independent license for generated text. The SHA-256 values cover the exact UTF-8 files in this packet, including any terminal newline.

Local inference used mlx-lm 0.32.2 and MLX 0.32.5. The user prompt was read from [prompts.md](prompts.md) with surrounding whitespace stripped, rendered with each model's own chat template (generation prompt on, enable_thinking=False where supported), and decoded greedily with a 1,550-token ceiling. No remote model code was enabled. Model text was written as returned by the generator. No human edits were made to the proposals. The comparison and simulation are separate editorial work by Codex.

The Codex entry is a contextual contribution from the same session that prepared the comparison. It had seen parts of Qwen's answer and the issue, so it is neither blind nor independent. It used the same scenario and dimensions in the ongoing conversation. Its timestamp is the local file capture time. No model ranking or controlled head-to-head performance claim follows from this sample.

## [codex](raw_outputs/codex.md)

[OpenAI Codex](https://openai.com/codex/) (GPT-6, desktop session)

Captured 2027-01-01T21:19:59+09:00

SHA-256 `c75ceb5108645bebb80710fbf7ce581920b5f5cd861770b776fc4f0d46db49f4`

## [granite](raw_outputs/granite.md)

[mlx-community/granite-3.3-2b-instruct-4bit](https://huggingface.co/mlx-community/granite-3.3-2b-instruct-4bit/tree/58246c5498495c14599525c852cfadb66c9f3084) (apache-2.0, local MLX)

Captured 2027-01-01T21:22:48.566220+09:00

SHA-256 `d7ef33aa4642132961d71170a2e95cdfd3ee85a6a0fa17501c1f928e9f8c199b`

## [llama](raw_outputs/llama.md)

[mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit](https://huggingface.co/mlx-community/TinyLlama-1.1B-Chat-v1.0-4bit/tree/01a708812690b4685ab18e3b0a27848f92c50746) (apache-2.0, local MLX)

Captured 2027-01-01T21:40:43.671621+09:00

SHA-256 `6d5f3049325812406417f846dd00f158ad3974249079d0a09b8f7c1121719abb`

## [mistral](raw_outputs/mistral.md)

[mlx-community/Mistral-7B-Instruct-v0.3-4bit](https://huggingface.co/mlx-community/Mistral-7B-Instruct-v0.3-4bit/tree/a4b8f870474b0eb527f466a03fbc187830d271f5) (apache-2.0, local MLX)

Captured 2027-01-01T21:35:28.739100+09:00

SHA-256 `178d6be688c032903f33b830dd0786b940b2aa6c9d62c2032d4820c9d7cc3583`

## [olmo2](raw_outputs/olmo2.md)

[mlx-community/OLMo-2-1124-7B-Instruct-4bit](https://huggingface.co/mlx-community/OLMo-2-1124-7B-Instruct-4bit/tree/d755f57773674e695b9eaca1a565160ff10099d4) (apache-2.0, local MLX)

Captured 2027-01-01T21:38:16.560322+09:00

SHA-256 `73b7260109395909e90aaee0509441d3479823265da28d289ec4060a309433b8`

## [phi3](raw_outputs/phi3.md)

[mlx-community/Phi-3.5-mini-instruct-4bit](https://huggingface.co/mlx-community/Phi-3.5-mini-instruct-4bit/tree/7b2052fd882fe017300d4d42a4eb06a27b816af4) (mit, local MLX)

Captured 2027-01-01T21:26:22.840405+09:00

SHA-256 `dd0d0a5f6cdf11c1745d5f0286426e0a7b5e8d20c7d64d6b888ee2de81c7e044`

## [qwen](raw_outputs/qwen.md)

[mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192) (apache-2.0, local MLX)

Captured 2027-01-01T21:19:03.367110+09:00

SHA-256 `444d98d5c96a2a9a02bb740c2ee35ab87ebaff450574b9491a43f9bdd5b9417c`

## [smollm3](raw_outputs/smollm3.md)

[mlx-community/SmolLM3-3B-4bit](https://huggingface.co/mlx-community/SmolLM3-3B-4bit/tree/d3a7e0594d6642dbcfb7d149bed8b0bdf49f95ce) (apache-2.0, local MLX)

Captured 2027-01-01T21:40:20.703271+09:00

SHA-256 `7de253fac1c4dd4c3e296f35256675ab47db5af7d54622871e61e2f900dffee2`

### Local loading note

TinyLlama's original weights.00.safetensors file was exposed under the loader's expected model.safetensors filename through a local symbolic link. The original bytes were unchanged. The initial load failed before generation. No response was discarded. The id llama here denotes TinyLlama, not a Meta-hosted model. SmolLM3 is brief and TinyLlama repeats several points. Both are preserved as generated.
