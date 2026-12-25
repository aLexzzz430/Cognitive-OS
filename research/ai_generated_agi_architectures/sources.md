# Collection ledger

Each heading links to the pinned Hugging Face distribution. The filename identifies the exact model and quantization. The hosting account can be a third-party quantizer. Times are UTC on the collection host at response receipt. All responses came from local llama.cpp (see [recipe](prompts.md)), without hosted inference.

OpenAI Codex assisted with prompt design, collection, coding, analysis and checks. No human edits to response text. Only visible assistant messages are included, with no added titles or final newline. Digests use UTF-8 with LF line endings. Length means the generation hit its token cap. Missing details may be artifacts of that cap.

## [TinyLlama](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/tree/52e7645ba7c309695bec7ac98f4f005b139cf465)

- TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF / `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`
- Weight SHA-256 `9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`
- [Response](raw_outputs/TinyLlama.txt) at 2026-12-25T18:46:21.979390+00:00 / 880 tokens / length
- Response SHA-256 `f8d4cc919c2f98f3d37198aec3f870fd78f9191ba69726782ae5fd792aacf4dc`

## [H2O-Danube](https://huggingface.co/bartowski/h2o-danube3-500m-chat-GGUF/tree/34005c67faf918e19c8748e501fa8418b51060fe)

- bartowski/h2o-danube3-500m-chat-GGUF / `h2o-danube3-500m-chat-Q4_K_M.gguf`
- Weight SHA-256 `cf914c12a2143bae2a7a3d87cfb7ebfb3b25a922ec40f183c9158b9889260648`
- [Response](raw_outputs/H2O-Danube.txt) at 2026-12-25T18:45:43.848407+00:00 / 880 tokens / length
- Response SHA-256 `23752fae9c27266c6591cf86e4223055f4e755a1011b30fa76f68e2591ef9b44`

## [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9)

- Qwen/Qwen2.5-1.5B-Instruct-GGUF / `qwen2.5-1.5b-instruct-q4_k_m.gguf`
- Weight SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`
- [Response](raw_outputs/Qwen.txt) at 2026-12-25T18:48:01.008442+00:00 / 880 tokens / length
- Response SHA-256 `f86b1eacede6d9f771b47b498d7a763c72cfaa8181af27c62acc2830408a18cf`

## [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/tree/2d4a76a30b4af41ecd395c35725ac11688d4cfe4)

- HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF / `smollm2-1.7b-instruct-q4_k_m.gguf`
- Weight SHA-256 `decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33`
- [Response](raw_outputs/SmolLM.txt) at 2026-12-25T18:48:29.427201+00:00 / 603 tokens / stop
- Response SHA-256 `242af13de34c76e702fb269a9dd3123fb3b0153fd7a48082ca0d59bcadd6b8b9`

## [OLMo](https://huggingface.co/unsloth/OLMo-2-0425-1B-Instruct-GGUF/tree/d224b117fade51a5c5bfbe4d043052a79305b2c2)

- unsloth/OLMo-2-0425-1B-Instruct-GGUF / `OLMo-2-0425-1B-Instruct-Q4_K_M.gguf`
- Weight SHA-256 `54b26d5388274d038608b42fdf1afb7544d2e51a0fac4d1abf4a8c54a813fbbc`
- [Response](raw_outputs/OLMo.txt) at 2026-12-25T18:50:09.081501+00:00 / 880 tokens / length
- Response SHA-256 `aabb19f737defc6ddb4ccbd9f84b19db86d87e37a4207cc1ee85563526da9ae8`

## [IBM-Granite](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct-GGUF/tree/7cdf86ccd1f1bb3491c9b7017b033f2e51367397)

- ibm-granite/granite-3.3-2b-instruct-GGUF / `granite-3.3-2b-instruct-Q4_K_M.gguf`
- Weight SHA-256 `ac71e9e32c0bea919b409c5918f69ca74339854b0319c5065e4e9fb6d95c4852`
- [Response](raw_outputs/IBM-Granite.txt) at 2026-12-25T18:50:44.039846+00:00 / 562 tokens / stop
- Response SHA-256 `1a84dd654b06382d1b25082a7a0ebf440bbd84be0e138ccabc9ac121a8c0a7f9`

## [Microsoft-Phi](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/tree/6d70da17e749a471ccb62ade694486011a75cda3)

- bartowski/Phi-3.5-mini-instruct-GGUF / `Phi-3.5-mini-instruct-Q4_K_M.gguf`
- Weight SHA-256 `e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5`
- [Response](raw_outputs/Microsoft-Phi.txt) at 2026-12-25T18:54:56.816586+00:00 / 685 tokens / stop
- Response SHA-256 `a1d0d4c4c5bc606870dffd7f2cbc8cb3ed211f0aa7b36202383dba0779cea09d`

## [Mistral](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/tree/eb599d408350ea2bb60452cb86be7c7b2fc28227)

- mistralai/Ministral-3-3B-Instruct-2512-GGUF / `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`
- Weight SHA-256 `9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8`
- [Response](raw_outputs/Mistral.txt) at 2026-12-25T18:54:38.575720+00:00 / 571 tokens / stop
- Response SHA-256 `e5c740bcca760f18e19b59ac215384c79e6b2bf28b9e4aba49e6a6a375ed92b0`
