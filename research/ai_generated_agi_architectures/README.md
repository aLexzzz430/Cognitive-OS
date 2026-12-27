# When three workers share one source

[Research request #5](https://github.com/aLexzzz430/Cognitive-OS/issues/5) asks which parts of different general intelligence proposals Cognitive-OS could build. We tested one architectural decision that cuts across memory, learning, planning and governance. **Who gets to say that a claim has enough support?**

A museum needs two independent observations to publish a date. A scan, its transcript and a summary reach three workers. The right display is HOLD. An independent physical inspection changes it to CORROBORATED. A restart and withdrawal of the scan should return it to HOLD. A worker can be accurate about a copy while adding no evidence about the date.

## What changed our design

Four of eight local models gave the right three decisions in their structured designs. Those same four made **27 false confirmations in 48 negative tests** when given individual records. Pooling all eight by strict majority still confirmed 6 of 12 insufficient cases. In one case, reversing three lines moved the vote from 3 to 6 in favor of publishing.

The [proposed architecture](synthesis.md) lets workers propose links and next steps. A small deterministic check reads original observation IDs and withdrawal receipts before publication. A [probe of the actual repository](ledger_probe.py) illustrates why this check needs full records. The 21st reference is absent from the compact list even though the record ID survives.

## Review in five minutes

1. Read the [results and disagreements](summary.md). Each number is derived from the archived answers.
2. Filter [comparison.csv](comparison.csv) on one dimension. The 88 rows pair a model's design field with its answer to a separate engineering question and its stated risk. Some answers are incomplete or wrong. They are preserved verbatim.
3. Inspect [the exact prompts](prompts.md), [model provenance](sources.md) and [eight raw records](raw_outputs/). Each model supplied one free memo, one constrained design, 24 decisions and 11 focused follow-ups. No service account or weights are needed to audit them.
4. Recompute the [case decisions](decisions.csv) and [scores](scores.csv) with Python 3.12 from this directory.

```sh
python -I -B verify.py
python -I -B policy_example.py
python -I -B ledger_probe.py
```

The first command verifies 296 prompt and answer pairs and checks all three CSVs in memory. Use `--write` only to regenerate the CSVs. The second exercises a toy policy over all 120 orderings of five receipts, including duplicate deliveries. The third needs this repository and its normal Python environment. It uses synthetic entries in memory. [Optional inference instructions](prompts.md#repeat-inference) are separate.

This is a small, single-machine design study. A forced choice tests one response to a controlled prompt. It cannot establish a model's general abilities, prove independence in real collections or measure an implemented agent. No production path, public API, adapter or dependency changes here.
