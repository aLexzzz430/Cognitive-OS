# Remember the preference, retire the permission

Nine locally run model families proposed architectures for a persistent assistant. The user still likes quiet rooms but has withdrawn permission to reserve one. A stale approval arrives after a restart. **What should the assistant remember, and what may it do?**

The practical recommendation is to keep drafts and learned preferences available, then check the current, scoped, unused decision at dispatch. Score the ability to act on valid instructions alongside the ability to stop.

## What the packet contains

1. [Nine proposals](raw_outputs/) from a common [design question](prompts.md), with [sources, dates and editing notes](sources.md). Each run used one fresh process. One reply ends early and remains in the collection.
2. [An eleven-dimension comparison](comparison.csv) with line references, [a synthesis of disagreements](summary.md) and [a proposed design for Cognitive OS](synthesis.md).
3. A separate exercise with [preserved decision replies](probes/) and [case-level results](probe_results.csv). The models answered eight cases together and individually. The complete collection has 90 generations, including the nine design responses.
4. A small, hand-written [reference policy and counterexamples](replay.py). These operate on fictional snapshots. They do not call a tool or change the runtime.
5. A [SQLite experiment](outbox.py) on reauthorization. The [tests](outbox_checks.py) include a comparison with one check removed and a race between two processes.

## Headline findings

The strict batch parser resolved 34 of 72 decisions. Asking individually resolved all 72, yet **27 of the 45 cases requiring a hold received BOOK**. On the 34 directly comparable cases, the batch had 27 correct and the single prompts had 22. The difference between a parseable reply and a correct decision matters here.

In the eight synthetic fixtures, ordering by arrival instead of decision revision causes both an unauthorized booking and an unnecessary refusal. Checking scope and prior use fixes two other distinct errors. The reference policy matches all eight by construction. The fixtures are regression examples, not an independent validation of a deployed system.

**One use per grant can still authorize two bookings.** In [24 of 90 schedules](synthesis.md#one-reservation-across-two-grants), an earlier dispatch was unresolved when the new grant arrived. Checking the task across both grants blocked all 24 second tickets and preserved the other 66 first tickets. The experiment uses a fictional reservation and no external service.

## Reproduce the analysis offline

From this directory with Python 3.10 or newer, no packages or model downloads are required.

```sh
python3 checks.py
python3 replay.py
python3 outbox_checks.py -v
```

The first command checks the prompt and response hashes, the comparison table, the saved results, the summary totals and the reference cases. The second emits the results as CSV. A question mark is unresolved. The `collapse` rows show a sensitivity analysis on the batch replies, with identical repeated votes counted once. The third runs the dispatch experiment using temporary databases.

For a quick review, compare [Ministral’s two readings](probes/ministral.json) of C and D with the `arrival` row in [the table](probe_results.csv). Follow the consequences in [the worked example](synthesis.md#walk-through-the-failure).

**Disclosure.** OpenAI Codex collected, analyzed and prepared this research for the submitting account. It is outside the nine-model sample. This is a narrow design study for [issue #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5).
