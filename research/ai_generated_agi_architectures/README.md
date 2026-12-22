# One job, two workers

A print request is in flight. The agent crashes. Its replacement takes the same name and gets a fresh lease. Does cleanup by the old agent release the new worker's lease? Can the replacement safely print?

**The two checks have different owners.** The local store should compare the exact acquisition ID before releasing a lease. The service carrying out the effect should reject obsolete writers and deduplicate a stable job identity across acquisitions. The [two-process handoff](handoff.json) and [print simulator](printing.json) test those claims separately.

Across eight local models, explicit rules produced three more correct decisions but 34 more mistaken sends. A [separate hosted run](hosted.md) matched all 48 labels. Change one device guarantee and even its correct SEND can result in two prints.

[Companion runtime fix and regression tests](https://github.com/aLexzzz430/Cognitive-OS/pull/73) cover the stale cleanup. This research packet stands alone.

## Read in five minutes

1. [Findings and error counts](summary.md) · [open review.html locally](review.html) to inspect paired answers without software or a server.
2. [Comparison across eleven dimensions](comparison.csv) · each cell starts with a line reference to its original proposal. These are qualitative readings, not measurements of general intelligence.
3. [Combined design, counterexamples, upstream integration](synthesis.md) · includes an explicit case where automatic recovery is impossible.
4. [Exact prompts and scoring rules](prompts.md) · [model provenance](sources.md) · [decision ledger](decisions.csv) · [exploratory reruns](exploratory.csv).

## Replay offline

From this directory on Python 3.11+ run:

```sh
python3 -B verify.py
```

The verifier checks file integrity, extracts the records to an isolated temporary directory, checks raw text and prompt hashes, reconstructs all decisions, reruns the simulator and checks the table and controls. It does not invoke models or fetch files. For a live replay of the storage cases, provide a checkout of Cognitive-OS at e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca. Only the verified state-store module is loaded. Databases are temporary.

```sh
python3 -B verify.py --upstream /path/to/Cognitive-OS
```

## Run inference again (optional)

Obtain the indicated model artifact from [sources.md](sources.md) and llama.cpp b10830. The collector verifies the model against [models.json](models.json). Use a new empty output directory. The example below selects Granite; substitute the other seven keys and corresponding GGUFs for a full run.

```sh
python3 -B collect.py granite /path/to/granite.gguf /path/to/llama-server /tmp/new-primary
python3 -B free.py granite /path/to/granite.gguf /path/to/llama-server /tmp/new-exploratory
```

Separate processes, chat templates and hardware can change generated tokens. The saved observations are the basis of all reported results. Each local evidence file contains 59 JSON lines, each a pair of relative record name and original JSON object. These include two run manifests, one architecture response, 48 primary action responses and eight secondary responses. JSON whitespace was compacted for review. No response content was rewritten. The text files are exact copies of the eight local proposal contents. The hosted supplement has its own 49 records and a ninth proposal. The weights and server are intentionally excluded.

The protocol lock covers the original test definition and collector. The exploratory reruns, lease handoff extension, policy audit and annotations came later. The separate archive manifest covers the finished packet. No new runtime dependency, public interface change or private adapter import.
