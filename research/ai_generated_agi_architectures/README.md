# Which timetable did the planner actually read?

An 11:00 train first leaves from A. A planner reads that notice, a correction to B arrives, then the plan is saved. On restart an older revision arrives late. What explains the plan, and where should a passenger go now?

**Keep the planner's actual read boundary.** In a synthetic replay using this repository's event log, stopping at save time gave 132 wrong historical answers in 600 queries. Stopping at the read and taking the highest applicable revision matched all 600 answers and supporting IDs. This tests one proposed rule under controlled conditions.

[Issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5) asks for comparable architecture proposals. Nine local model families received identical user messages. One follow-up tests a concrete handoff, and twelve independent short probes per model test platform selection. The model exercise and the deterministic replay are separate. The replay does not implement or score nine complete architectures.

## Start here

- [Findings and limitations](summary.md) explain why a constant answer scores half marks and why a correct platform can still have the wrong citation.
- [Proposed implementation](synthesis.md) follows a correction through planning, recovery and approval.
- [Comparison table](comparison.csv) covers all eleven requested dimensions and points to lines in the [raw answers](raw_outputs/).
- [Exact prompts](prompts.md), [collection record](sources.md), [model revisions](weights.csv) and [126 calls](calls.csv) support independent checks. Read model output as untrusted text. The generated code fragments are never executed.

## Check locally

From the repository root with Python 3.10 or later, run these after installing the normal repository prerequisites.

```sh
cd research/ai_generated_agi_architectures
python verify.py
python -m unittest -v test_replay
```

The first command checks the saved prompts and replies, then prints both scoring rules. The tests run the replay in a temporary directory and check failure cases. No model downloads, credentials or external services are required. For just the replay table, run `python replay.py`.

OpenAI Codex prepared the research and code with authorization from tyh-1023. The individual responses are attributed to the local checkpoints listed in the collection record. No public runtime API, adapter or dependency changes.
