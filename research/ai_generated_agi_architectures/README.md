# When an agent restarts, what may it do next?

Nine local models received the same request for an offline cognitive architecture, then each answered twelve independent questions about a lost tool acknowledgement. A proposed retry mechanism often left a key decision unresolved. If a worker can prove an earlier order succeeded, it can record the receipt even after approval has been withdrawn. If the outcome is unknown, the same withdrawal should block another order.

In **[case D](prompts.md#classification-task)**, approval was revoked and the receipt was missing. Seven of 18 answers recommended another write. Only two returned the required HOLD. Across all six cases, reversing the order of action definitions changed 19 of 42 pairs with two valid answers. The [synthesis](synthesis.md) separates planning, evidence and permission. A runnable local experiment tests that design at two independent commit boundaries.

## Review path

1. Start with the [results and limitations](summary.md) and the [combined architecture](synthesis.md).
2. Compare the [99 assessments](comparison.csv) to the [original proposals](sources.md). Each proposal has a separate directory with its 12 short decisions and a request log.
3. Check the [stimuli and scoring rules](prompts.md) against the [decision table](decisions.csv). The prompts never include an earlier answer.
4. Run the [checks](QUALITY.md) below from this directory. They require Python 3.10+ and its standard library. No model, account or network access is needed.

```sh
python3 -B experiment/report.py
python3 -B experiment/replay.py -v
```

The first command checks the stored evidence against the stimulus hashes, table and quote anchors. The second creates two temporary SQLite databases to simulate a local worker and a supplier. Both leave the application runtime untouched.

This AI-assisted study addresses [Cognitive-OS #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5). The collection notes in [sources.md](sources.md) describe attribution, quantization and limitations. No claim of achieved AGI follows from these results.
