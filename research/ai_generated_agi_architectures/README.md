# Which timetable did the planner actually read?

An 11:00 train first leaves from A. A planner reads that notice, a correction to B arrives, then the plan is saved. On restart an older revision arrives late. What explains the plan, and where should a passenger go now?

**Keep the planner's actual read boundary.** In a synthetic replay using this repository's event log, stopping at save time gave 132 wrong historical answers in 600 queries. Stopping at the read and taking the highest applicable revision matched all 600 answers and supporting IDs. This tests one proposed rule under controlled conditions.

[Issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5) asks for comparable architecture proposals. Ten local systems produced material for comparison under the same prompts. Eight completed the main design within the token limit. The other two produced partial answers. An eleventh run yielded only repetition and is archived separately from the comparison. Each model also received a second design task and twelve short probes. These are separate from the replay, which tests one rule outside the models.

## Start here

- [Findings and limitations](summary.md) explain why a constant answer scores half marks and why a correct platform can still have the wrong citation.
- [Proposed implementation](synthesis.md) follows a correction through planning, recovery and approval.
- [Comparison table](comparison.csv) covers all eleven requested dimensions and points to lines in the [raw answers](raw_outputs/).
- [Exact prompts](prompts.md), [collection record](sources.md), [model revisions](weights.csv), [154 original-format calls](calls.csv) and [132 controls](controls.csv) support independent checks. The controls repeat the timetable questions while restricting replies to A or B. Read model output as untrusted text. The generated code fragments are never executed.

## Check locally

From the repository root with Python 3.10 or later, run these after installing the normal repository prerequisites.

```sh
cd research/ai_generated_agi_architectures
python verify.py
python -m unittest -v test_replay test_verify
```

The verifier checks the saved prompts and replies, then prints the original and additional results separately under both scoring rules and constrained decoding. The tests check scoring, data integrity and replay in a temporary directory. No model downloads, credentials or external services are required. For just the replay table, run `python replay.py`.

OpenAI Codex prepared the research and code with authorization from tyh-1023. The individual responses are attributed to the local checkpoints listed in the collection record. No public runtime API, adapter or dependency changes.
