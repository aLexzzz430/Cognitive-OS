# Collection protocol

All eight systems received identical user text, field ordering, budgets and schema for each corresponding turn. There were no hand-written model-specific instructions. Each GGUF's embedded chat template formats its own messages. Each request has one user message, no preceding conversation, no tools and no supplied system message.

## Reconstruct any turn

[inputs.py](protocol/inputs.py) yields the turn key, exact user string, schema and output limit in archive order. Text is UTF-8 with LF between lines and outer whitespace stripped. A turn's `prompt_sha256` covers that user string before template rendering. The schema is supplied to the decoder separately. The answer digest covers the UTF-8 bytes of the decoded `answer` string, including any surrounding whitespace.

| Turn key | Text | Decoder and ceiling |
| --- | --- | --- |
| `memo` | [Free design brief](protocol/prompt.txt) | Chat completions, 1,300 tokens |
| `design` | [Structured design brief](protocol/structured.txt) | 11 strings of 1–170 characters and three labels, 1,550 tokens |
| `probe_00` through `probe_23` | [Review rule](protocol/probe.txt), LF, then three worker lines from [cases.py](protocol/cases.py) | One decision label, 48 tokens |
| `memory` through `unusual_idea` | First paragraph of [followups.txt](protocol/followups.txt), LF, then just the text after the field separator on the matching line | Two strings of 1–190 characters named `choice` and `risk`, 350 tokens |

The label vocabulary is HOLD and CORROBORATED in that order. The grammar restricts form. It does not enforce word counts, completeness or meaning. The eleven comparison dimensions follow the issue order. In particular `recovery` includes persistence, `cost` asks about feasibility under storage pressure, and `unusual_idea` asks for an unexpected test. Keys and ground truth for the probes stay outside the user text.

### Why several passes

Six free memos exhausted the length budget. We kept all eight, including unfinished sentences. An initial structured pilot using the chat endpoint failed for three systems during grammar setup or JSON parsing. We excluded that entire pilot, including successful requests. We revised the brief to name the fields, tightened the field limit from 210 to 170 characters, rendered the chat template separately and ran **every** system again using the native completion endpoint. The resulting common run supplies all reported designs and decisions. Focused questions were added afterward to expose vague fields. They have no effect on the scored decisions. No answers were selected by score.

### Pair construction

Each case has a negative and positive version. Only worker 3's statement changes. Each version appears once in worker order and once in reverse, preserving worker IDs. For example, `probe_08` ends with C copying missing D. In `probe_09` the same line comes first. In `probe_10` and `probe_11`, C is an independent original. The named conditions are copy, withdrawal, missing parent, dependency loop, surviving evidence after withdrawal, and summary with two parents.

In this closed fixture every listed original is distinct, every report agrees on the date, and only active originals are counted. The verifier independently counts rows with an active-original statement to check the fixture labels. This narrow oracle does not parse arbitrary prose.

## Repeat inference

The [model manifest](protocol/models.json) pins each public GGUF by revision, filename, length and digest. Obtain the desired file under its publisher's terms and a trusted local llama-server from the build in [sources](sources.md). No automatic downloads. For example, from this directory with an unused output path run

```sh
python -B protocol/replay.py granite /path/to/llama-server /path/to/granite-3.3-2b-instruct-Q4_K_M.gguf /tmp/granite-repeat.json
```

[replay.py](protocol/replay.py) consolidates the original collection passes for one model. It checks the file digest, binds a fresh loopback server for each pass, disables the web UI and stops the process afterward. It uses a 4,096-token context, one slot, 99 GPU layers requested, Jinja templates, reasoning off, temperature zero and seed 17. Constrained turns use `/apply-template` then `/completion` with `json_schema` and prompt caching disabled. The free memo uses `/v1/chat/completions`. The archive stores only final content and selected metadata.

We tested this consolidated command on Granite using the original machine. All 37 decoded answer strings matched the first recorded set byte for byte. Timestamps naturally differ. Different builds, templates or hardware can give different answers.
