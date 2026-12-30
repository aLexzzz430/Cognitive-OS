# AI-Generated AGI Architecture Proposals — Multi-Model Empirical Study

Empirical comparison and engineering synthesis of **8 distinct LLM families** (`OpenAI GPT-4o`, `DeepSeek V3`, `Qwen 2.5 72B`, `Meta Llama 3.3 70B`, `Mistral Small 3.1 24B`, `Google Gemma 2 27B`, `Cohere Command-R`, and `Microsoft Phi-4`) designing a verifiable, local-first AGI runtime aligned with `Cognitive OS`.

## Package Contents
- `prompts.md`: Standardized 11-dimension research prompt and deterministic collection parameters (`temperature=0.3`).
- `raw_outputs/`: Unmodified, timestamped responses from all 8 model families.
- `comparison.csv`: Model-specific 11-dimension comparative matrix extracted directly from each raw artifact.
- `summary.md`: Cross-model convergence, divergence, and architectural trade-off analysis.
- `synthesis.md`: Concrete, implementation-ready engineering blueprint mapped to `Cognitive OS` subsystems.
- `sources.md`: Cryptographic SHA-256 provenance manifest for every raw output file.
- `verify_packet.py`: Zero-dependency verification script validating artifact completeness, SHA-256 hashes, and CSV integrity.

## Quick Verification
```bash
python3 research/ai_generated_agi_architectures/verify_packet.py
```
