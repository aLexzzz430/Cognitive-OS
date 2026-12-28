"""Check the exported corpus and score the twelve independent probes per model."""
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def audit():
    prompts = (HERE / "prompts.md").read_text(encoding="utf-8")
    messages = dict(re.findall(r"^## ([\w-]+)\n\n```text\n(.*?)\n```$", prompts, re.M | re.S))
    models = [m["model"] for m in read_csv("weights.csv")]
    if len(set(models)) != len(models) or len(models) < 8 or len(messages) != 14:
        raise ValueError("expected distinct models and all 14 prompts")
    comparisons = read_csv("comparison.csv")
    if (sorted(row["model"] for row in comparisons) != sorted(models)
            or any(len(row) != 13 or not all(row.values()) for row in comparisons)):
        raise ValueError("incomplete comparison table")
    proposals = {}
    for model in models:
        output = (HERE / "raw_outputs" / (model + ".txt")).read_text(encoding="utf-8")
        if not (output.startswith("=== architecture ===\n") and output.endswith("\n")):
            raise ValueError(model)
        main, follow = output.removeprefix("=== architecture ===\n")[:-1].split("\n=== handoff ===\n")
        proposals[model, "architecture"] = main
        proposals[model, "handoff"] = follow
    for row in comparisons:
        for ref in row["source_lines"].split():
            match = re.fullmatch(r"([AH])(\d+)(?:-(\d+))?", ref)
            if not match:
                raise ValueError(ref)
            section = "architecture" if match[1] == "A" else "handoff"
            lines = proposals[row["model"], section].splitlines()
            if not 1 <= int(match[2]) <= int(match[3] or match[2]) <= len(lines):
                raise ValueError(f"line range outside {row['model']} {ref}")
    calls = {}
    for row in read_csv("calls.csv"):
        model, key = row["model"], row["request"]
        if (model, key) in calls:
            raise ValueError(f"duplicate {model} {key}")
        reply = proposals.get((model, key))
        if reply is None:
            reply = json.loads(row["probe_json"])
        if digest(reply) != row["output_sha256"] or digest(messages[key]) != row["prompt_sha256"]:
            raise ValueError(f"changed content {model} {key}")
        calls[model, key] = reply
    if set(calls) != {(m, k) for m in models for k in messages}:
        raise ValueError("missing or unexpected calls")
    print(f"{len(models)} models, {len(calls)} prompt and reply checks passed")
    return models, calls


def score(models, calls, *, leading=False):
    print("First standalone letter" if leading else "Exact letter")
    print("model       valid/12   hits/12   full08/2   asof08/2   full10/2   pairs/6")
    for model in models:
        valid = hits = 0
        pairs = []
        for hour, view in (("08", "full"), ("08", "asof"), ("10", "full")):
            both = 0
            for departure in ("10", "11"):
                # Only the 11:00 departure, viewed at 10:00, uses revision 3.
                letters = "BA" if (hour, departure) == ("10", "11") else "AB"
                correct = []
                for name, target in zip(("east", "west"), letters):
                    reply = calls[model, f"{name}-{hour}-{departure}-{view}"].strip()
                    if leading and (match := re.match(r"^([AB])\b", reply)):
                        reply = match[1]
                    valid += reply in ("A", "B")
                    hits += reply == target
                    correct.append(reply == target)
                both += all(correct)
            pairs.append(both)
        print(f"{model:10} {valid:8} {hits:9} {pairs[0]:10} {pairs[1]:10} {pairs[2]:10} {sum(pairs):9}")


if __name__ == "__main__":
    models, calls = audit()
    score(models, calls)
    score(models, calls, leading=True)
