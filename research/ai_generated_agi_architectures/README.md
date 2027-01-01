# When the backup succeeds, what should the planner remember?

A primary indexer times out twice. The backup finishes the job. Both tools are available tomorrow. Which one should the planner choose?

This research packet for [issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5) compares eight local models' proposals for a general assistant. It follows one decision through planning, memory, verification and approval. The indexer is a small case in which a bad memory design changes a testable action.

**The most consequential finding is about restart behavior.** We wrote two histories to separate instances of Cognitive-OS's SQLite store. One timeout delivered twice and two distinct timeouts left the same failure lesson and compiled rules after reopening. The operator policy requires a retry in the first case and a switch in the second. A small per-attempt journal distinguished them. Pruning it without a complete checkpoint forced both decisions to human review in our fixture.

**A score can hide different behaviors.** Qwen always selected the primary. Granite always selected the first option. Both scored 12/36. Across eight systems, 95 of 288 choices were correct. No system solved both sides of any paired intervention under all three option orders. The [results](summary.md) separate the proposals, constrained choices and follow-up copying control.

**Design recommendation.** Keep goal completion, tool health and approval as separate records. Reuse existing failure lessons for planning hints. Track scoped attempt identity before acting on a timeout count. Evaluate this as a read-only recommendation alongside the current planner first. This packet changes no runtime behavior, dependency, adapter or public interface.

## Review the evidence

| Question | Where to look |
| --- | --- |
| What did each system propose? | [Unedited response text and choices](raw_outputs/) · [Model provenance](sources.md) |
| Were they asked the same questions? | [Messages and pilot](prompts.md) · [Exact cases and option orders](protocol.json) |
| How do eleven design dimensions compare? | [Comparison matrix](comparison.csv) · [Findings and limitations](summary.md) |
| How could Cognitive-OS use this? | [Restart experiment and proposed architecture](synthesis.md) |
| How can I rerun inference? | [Pinned model files](models.json) · [Collector](collect.mjs) · [Setup](sources.md#reproducing-a-run) |

Each system received three independent architecture questions and twelve policy cases in three orders, for 24 prose answers and 288 constrained choices. The separate [copy check](copy_check.csv) adds three replies per model. The question explicitly asks for memory and coordination. Claims about broader intelligence or production reliability would require different evidence.

## Verify offline

Run these commands from `research/ai_generated_agi_architectures/` with Python 3.10 or later. The default checks use only the standard library. They make no network requests and load no models.

```sh
python audit.py
python -m unittest -v
```

The [audit](audit.py) checks transcript digests, model and protocol IDs, two verbatim excerpts per model, case labels and metadata. It decodes all three orders, recomputes scores, compares two reference implementations over 22,408 inputs and counts errors after compressing memory. Add `--details` to display each letter sequence and its decoded actions. The [tests](test_replay.py) pin the baselines, replay edge cases, ablations and compression results. Checksums detect changes relative to this packet. They cannot authenticate the act of generation or validate an interpretation.

In a full checkout with the [repository environment](../../CONTRIBUTING.md) installed, run the optional probe from the same directory.

```sh
python audit.py --runtime
```

This also exercises the repository's SQLite store and approval evaluator in [replay.py](replay.py). Look for journal decisions `["P", "B"]` and pruned decisions `["H", "H"]`. The probe uses temporary databases, synthetic records and a candidate action. It never dispatches a tool.
