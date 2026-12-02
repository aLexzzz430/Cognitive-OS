# A deadline correction in the archive queue

Eight local instruction-tuned models designed a cognitive runtime for the same document archive. We asked each model to account for two workers seeing different catalogue versions, a changed patron deadline, and an operator withdrawing permission. The archive example makes questions about memory, learning and authority concrete. The eight responses and their collection records are included in full.

One scheduling result matters for a first implementation. A worker can recheck its selected box, find its permission and deadline unchanged, and still scan the wrong box. Another patron may have acquired the earlier deadline. In a four-box experiment, a policy that rechecks the selected box made 72 such priority errors across 384 edits. A policy that compares an edited competitor with the current choice produced the reference choice in all 384 cases.

## Read the packet

- The [comparison](comparison.csv) codes all eight responses on eleven dimensions and links each judgment to the corresponding [raw answer](raw_outputs/).
- The [findings](summary.md) cover three points of agreement, disagreements about authority, and a truncated response.
- The [implementation proposal](synthesis.md) gives an event record, an execution rule, a worked correction and the limits of the experiment.
- The [prompt](prompts.md), [model sources](sources.md) and [per-model provenance](provenance/) document collection and verification.

## Reproduce

From this directory, run the experiment and its three regression tests with Python 3.10 or later.

```sh
python archive_probe.py
python -m unittest -v test_archive_probe
```

To collect fresh answers, use a separate checkout, install the Python package `requests` and start Ollama with enough disk space for the eight listed models. Move the copied `raw_outputs` and `provenance` directories aside in that checkout, then run `python collect.py`. The collector checks the hash of a saved answer and resumes past matching records. Keep the original records for comparison because model tags can move. The experiment is offline and independent of model downloads.
