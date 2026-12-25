# Who can change a closed road?

Eight local model families answered the same architecture question for [issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5). A delivery simulator makes one aspect of general-purpose agency testable. When plans fail, which components can change the plan, the learned policy or the evidence used to judge success?

**Two responses allow tools to edit the world being evaluated.** SmolLM allows obstacle and road edits. OLMo permits changing closure status. Mistral explicitly forbids changing a closed segment. This disagreement motivates a small executable test of the boundary between simulation and planning.

1. Start with [the comparison](comparison.csv) and [interpretation](summary.md). Each row points to an unedited answer and covers eleven dimensions.
2. Audit the [prompt and runtime](prompts.md), [model revisions, collection times and hashes](sources.md) and [raw answers](raw_outputs/).
3. Try the [combined design](synthesis.md). Run `python replay.py -v` from this directory with Python 3.10+ and no packages. The fixture tests the admission rule alone.

## Scope

One English prompt, one independently initialized local session per quantized model and one response per session. The collection used publicly downloadable weights. Four generations reached the token cap. Repetitive and partial outputs remain in the sample to expose misses. Model choices reflect local CPU constraints. Different templates, quantization, tokenization and sample sizes preclude a capability ranking.

The task probes revision of plans under changing evidence. Solving it would leave transfer to other domains, language grounding and long-horizon learning open.
