# What survives an edit?

Eight local models proposed an architecture for Cognitive OS. Each also had to decide whether to reuse two earlier checks when an agent resumes after a change. Moving an unchanged shot and its captions together was particularly revealing. **None of the eight gave the correct pair of decisions for that case in the initial structured run.**

The distinction is practical. The prior picture check can stand. The prior timing result refers to absolute positions that have changed. A new export still requires its own approval.

## Inspect the evidence

| Question | Where to look |
|---|---|
| What did the models propose and where did they disagree? | [Comparison and findings](summary.md) · [11 design fields and decisions](comparison.csv) |
| What exactly did each system receive and return? | [Protocol](prompts.md) · [Sources](sources.md) · [Raw records](raw_outputs/) |
| Do the same decisions survive a change of order? | [Paired probes aligned by case](order.csv) |
| How would this fit Con OS? | [Design and integration points](synthesis.md) |

## Reproduce the comparison

From this directory, with Python 3.10+ and no third-party dependencies, run

```sh
python replay.py
```

The script creates a temporary SQLite database, reopens it, tests 128 combinations of edits and checks negative controls. It then reconstructs the four prompts, checks their digests against the eight records, re-scores the decisions and rewrites both CSVs. No API, GPU, network access or repository installation is needed for re-scoring.

Expected totals are 19 stale reuses and 16 unnecessary checks in 64 initial binary decisions. Of 32 paired cases in the two short probes, 21 changed answer and four were right in both orders. The deterministic replay is a separate experiment with a specified contract and synthetic frames. It does not measure video understanding or claim to have built AGI.
