# Collection and provenance

All eight responses were collected on December 2, 2026 with Ollama 0.33.2 on Windows and quantized models running locally. One fresh, single-turn generation was made per entry. The request contained the public prompt, model tag and the decoding options shown below. No user conversation, previous model output, retrieval data or tools were supplied to any model. The outputs were saved from the API's `response` field as UTF-8. The comparison, synthesis and Python experiment are separate, AI-assisted editorial work.

| Model release | Quantization | Generated tokens | End of response | Model source | Capture record |
| --- | --- | ---: | --- | --- | --- |
| SmolLM2 1.7B | Q8_0 | 1,095 | Model stopped | [Hugging Face release on Ollama](https://ollama.com/library/smollm2:1.7b) | [JSON](provenance/smollm2-1.7b.json) |
| Granite 3.3 2B | Q4_K_M | 1,062 | Model stopped | [IBM release on Ollama](https://ollama.com/library/granite3.3:2b) | [JSON](provenance/granite3.3-2b.json) |
| Llama 3.2 3B | Q4_K_M | 1,167 | Model stopped | [Meta release on Ollama](https://ollama.com/library/llama3.2:3b) | [JSON](provenance/llama3.2-3b.json) |
| Qwen 2.5 3B | Q4_K_M | 1,600 | Token ceiling reached | [Qwen release on Ollama](https://ollama.com/library/qwen2.5:3b) | [JSON](provenance/qwen2.5-3b.json) |
| Phi 3.5 3.8B | Q4_0 | 1,143 | Model stopped | [Microsoft release on Ollama](https://ollama.com/library/phi3.5:3.8b) | [JSON](provenance/phi3.5-3.8b.json) |
| Gemma 3 4B | Q4_K_M | 970 | Model stopped | [Google release on Ollama](https://ollama.com/library/gemma3:4b) | [JSON](provenance/gemma3-4b.json) |
| Mistral 7B | Q4_K_M | 851 | Model stopped | [Mistral release on Ollama](https://ollama.com/library/mistral:7b) | [JSON](provenance/mistral-7b.json) |
| OLMo 2 7B | Q4_K_M | 968 | Model stopped | [Ai2 release on Ollama](https://ollama.com/library/olmo2:7b) | [JSON](provenance/olmo2-7b.json) |

All calls used a temperature of 0.2, seed 20261202, a context window of 4,096 tokens and a generation cap of 1,600 tokens. The registry tags name eight separately released instruction-model families. Some share transformer designs and Ollama's loader architecture. The experiment compares these concrete releases and does not establish independence of their training corpora or a ranking of their publishers.

The per-model JSON records include the full registry manifest digest, quantization, model size, completion reason, evaluation counts and SHA-256 hashes for the answer and the stripped prompt. The classifications in the CSV are paraphrases. The raw answers preserve model mistakes, repeated passages and the capped ending. The code and study materials do not redistribute model weights.
