# When does an empty answer count?

**10 local architecture proposals · 110 source-linked assessments · 600 recorded decisions**

Research for [Cognitive-OS issue 5](https://github.com/aLexzzz430/Cognitive-OS/issues/5). A worker has restarted. The provider says the job is done. Should the worker accept an empty mapping, ask again, stop, or look for a receipt?

## The decision worth changing

Preserve parse status alongside the payload until the runtime decides whether to recover. A missing answer and a valid empty mapping currently look identical to one gateway path. Then validate the value against the active task. An empty mapping can be a valid answer for one task and a missing field for another.

| Evidence | Result | Consequence |
|---|---|---|
| Six controlled read fixtures through three gateway paths | The native client invoked a configured fallback for 0 of 4 rejected inputs. Text and checked paths did so for 4 of 4. All preserved both valid controls. | Carry the existing success bit through the native boundary. |
| Same empty object under two contracts | 2 of 50 pairs received both correct decisions under strict scoring. | Give the controller the contract and test valid emptiness explicitly. |
| Offline switching after invalid votes | Invalid answers changed from 249 to 186. Wrong saves changed from 154 to 197. | All nine choices of rotation raised both total correct answers and wrong saves. |

## Review in five minutes

1. Compare cases 5 and 6 in [the prompts](prompts.md) and [the votes](by_case.csv).
2. Inspect the [results and tradeoffs](summary.md). The four policies replay existing decisions. Only the underlying model calls were collected live.
3. Read the [implementation proposal](synthesis.md) and [gateway records](gateway_results.json). The Python probe injects controlled final text and an available spare into upstream client and gateway code. It never calls a remote service.
4. Audit [model sources and incidents](sources.md), [raw proposals](raw_outputs/), [individual trials](probes/) and [all eleven dimensions](comparison.csv).

## Verify offline

Run from this directory with Python 3.12. The first command requires only the standard library. The second additionally loads the relevant Python modules from a trusted checkout of [e20d2ff](https://github.com/aLexzzz430/Cognitive-OS/tree/e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca).

```sh
python3 -B verify.py
python3 -B verify.py --upstream /path/to/Cognitive-OS
```

The first command checks the file manifest, distinct recorded model digests, raw output checksums, prompt hashes, the round and seed grid, comparison anchors and recomputed tables. It also runs the [SQLite restart fixture](recovery.py). The second replays the gateway fixture. The fixture labels the unmodified client native, the text-only client text, and a local validation wrapper checked. The wrapper is an experiment. No runtime code changes are required for this research packet.

The proposals and trials are AI-generated. Codex assisted collection, code, scoring and analysis. This study evaluates a narrow reliability decision. It makes no claim of achieved AGI or measured production failure rates. The research files introduce no public API or adapter dependency changes.
