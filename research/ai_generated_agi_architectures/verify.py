"""Check the exported corpus and score the free and constrained responses."""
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


def read_calls(rows, messages, models, proposals, *, constrained=False):
    expected = {(m, k) for m in models for k in messages
                if not constrained or k.startswith(("east-", "west-"))}
    calls = {}
    counts = {}
    for row in rows:
        model, key = pair = row["model"], row["request"]
        if pair in calls or pair not in expected:
            raise ValueError(f"duplicate or unexpected {model} {key}")
        reply = proposals.get(pair)
        limit = {"architecture": 1408, "handoff": 620}.get(key, 12)
        if reply is None:
            reply = json.loads(row["probe_json"])
        elif row["probe_json"]:
            raise ValueError(f"unexpected short answer {model} {key}")
        if constrained and (reply not in ("A", "B") or row["finish"] != "stop"):
            raise ValueError(f"invalid control {model} {key}")
        count = int(row["output_tokens"])
        counts[pair] = int(row["prompt_tokens"])
        if (not 1 <= count <= limit or counts[pair] < 1
                or row["finish"] not in ("stop", "length")
                or (row["finish"] == "length" and count != limit)):
            raise ValueError(f"invalid token counts or stop reason {model} {key}")
        if digest(reply) != row["output_sha256"] or digest(messages[key]) != row["prompt_sha256"]:
            raise ValueError(f"changed content {model} {key}")
        calls[pair] = reply
    if set(calls) != expected:
        raise ValueError("missing calls")
    return calls, counts


def audit():
    prompts = (HERE / "prompts.md").read_text(encoding="utf-8")
    messages = dict(re.findall(r"^## ([\w-]+)\n\n```text\n(.*?)\n```$", prompts, re.M | re.S))
    models = [m["model"] for m in read_csv("weights.csv")]
    if (len(set(models)) != len(models) or len(models) != 11
            or not {"ERNIE", "BitNet"}.issubset(models) or len(messages) != 14):
        raise ValueError("expected 11 distinct runs and all 14 prompts")
    comparisons = read_csv("comparison.csv")
    # The failed conversion run is archived alongside the others but yielded no proposal.
    eligible = [m for m in models if m != "BitNet"]
    if (sorted(row["model"] for row in comparisons) != sorted(eligible)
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
    calls, counts = read_calls(read_csv("calls.csv"), messages, models, proposals)
    controls, matched = read_calls(read_csv("controls.csv"), messages, models, {}, constrained=True)
    if any(n != counts[k] for k, n in matched.items()):
        raise ValueError("control prompt token count differs")
    print(f"{len(models)} models, {len(calls)} calls and {len(controls)} controls checked")
    return models, calls, controls


def score(models, calls, *, leading=False):
    print("First standalone letter" if leading else "Exact letter")
    totals = [0] * 6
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
        values = [valid, hits, *pairs, sum(pairs)]
        totals = [a + b for a, b in zip(totals, values)]
        print(f"{model:10} {valid:8} {hits:9} {pairs[0]:10} {pairs[1]:10} {pairs[2]:10} {sum(pairs):9}")
    print(f"{'Totals':10} {totals[0]:8} {totals[1]:9} {totals[2]:10} "
          f"{totals[3]:10} {totals[4]:10} {totals[5]:9}")
    return totals


if __name__ == "__main__":
    models, calls, controls = audit()
    original = [m for m in models if m not in ("BitNet", "ERNIE")]
    groups = [("Original set", original), ("Additional proposal", ["ERNIE"]),
              ("Failed design run", ["BitNet"])]
    for label, group in groups:
        print(label)
        score(group, calls)
        score(group, calls, leading=True)
        print("Constrained decoding")
        score(group, controls)
        valid = [k for k in controls if k[0] in group and calls[k].strip() in ("A", "B")]
        unchanged = sum(controls[k] == calls[k].strip() for k in valid)
        if valid:
            print(f"Original valid letters retained: {unchanged}/{len(valid)}")
