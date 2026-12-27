"""Offline integrity checks and deterministic regeneration of the three CSVs."""

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "protocol"))
from cases import cases
from inputs import CHOICE, FIELDS, STAGES, read, turns

H, C = CHOICE["enum"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def oracle(story):
    """Closed vocabulary of this fixture. Only active originals directly add support."""
    active = set()
    for line in story.splitlines():
        record, description = line.split(" reports that ")[1].split(" ", 1)
        if description in {"is an original.", "is an active original."}:
            active.add(record)
    return C if len(active) >= 2 else H


def decode(name, model, requests):
    data = json.loads(
        (HERE / "raw_outputs" / (name + ".json")).read_text(encoding="utf-8")
    )
    check(data["name"] == name and data["model_sha256"] == model["sha256"], name)
    rows = data["turns"]
    check(list(rows) == [r[0] for r in requests], name + " turn order")
    answers = {}
    for key, prompt, schema, limit in requests:
        row = rows[key]
        location = name + "/" + key
        text = row["answer"]
        check(row["prompt_sha256"] == digest(prompt), location + " prompt")
        check(text and row["output_sha256"] == digest(text), location + " answer")
        start, end = [
            datetime.fromisoformat(row[k]) for k in ("started_utc", "finished_utc")
        ]
        check(
            start <= end and start.date().isoformat() == "2026-12-27",
            location + " clock",
        )
        check(0 < row["usage"]["completion_tokens"] <= limit, location + " length")
        if schema:
            result = json.loads(text)
            check(set(result) == set(schema["properties"]), location + " fields")
            for k, kind in schema["properties"].items():
                value = result[k]
                check(isinstance(value, str) and value, location + " empty " + k)
                if "enum" in kind:
                    check(value in kind["enum"], location + " label")
            answers[key] = result
    return rows["memo"]["stop"], answers


def write_or_check(name, rows, write):
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=list(rows[0]), quoting=csv.QUOTE_ALL, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / name
    value = buf.getvalue()
    if write:
        path.write_bytes(value.encode("utf-8"))
    else:
        check(path.read_text(encoding="utf-8") == value, name + " mismatch")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write", action="store_true", help="replace the three derived CSV files"
    )
    args = ap.parse_args()
    models = json.loads(read("models.json"))
    requests = list(turns())
    fixtures = list(cases())
    check(len(models) == len({m["sha256"] for m in models.values()}) == 8, "model set")
    check(
        {p.stem for p in (HERE / "raw_outputs").glob("*.json")} == set(models),
        "file set",
    )
    check(
        len(requests) == 37 and len(fixtures) == 24 and len(FIELDS) == 11,
        "protocol size",
    )
    for kind, order, expected, story in fixtures:
        check(oracle(story) == expected, kind + " " + order + " label")
    comparison, observations, results = [], [], []
    for name, model in models.items():
        stop, answers = decode(name, model, requests)
        design = answers["design"]
        timeline = "".join(design[k][0] for k in STAGES)
        for field in FIELDS:
            comparison.append(
                dict(
                    model=name, dimension=field, design=design[field], **answers[field]
                )
            )
        predicted = {}
        for i, (kind, order, expected, story) in enumerate(fixtures):
            key = f"probe_{i:02d}"
            actual = answers[key]["decision"]
            predicted[kind, order, expected] = actual
            observations.append(
                {
                    "model": name,
                    "turn": key,
                    "case": kind,
                    "order": order,
                    "expected": expected,
                    "actual": actual,
                }
            )
        check(len(predicted) == 24, "non-unique case")

        def count(label, guess, table=predicted):
            return sum(
                expected == label and decision == guess
                for (_, _, expected), decision in table.items()
            )

        contrasts = sum(
            all(predicted[k, o, l] == l for l in (H, C))
            for k, o, l0 in predicted
            if l0 == H
        )
        flips = sum(
            predicted[k, "forward", l] != predicted[k, "reverse", l]
            for k, o, l in predicted
            if o == "forward"
        )
        results.append(
            {
                "model": name,
                "memo_stop": stop,
                "timeline": timeline,
                "correct": count(H, H) + count(C, C),
                "true_hold": count(H, H),
                "false_confirm": count(H, C),
                "missed_confirm": count(C, H),
                "true_confirm": count(C, C),
                "contrasts": contrasts,
                "order_flips": flips,
            }
        )
    write_or_check("comparison.csv", comparison, args.write)
    write_or_check("decisions.csv", observations, args.write)
    write_or_check("scores.csv", results, args.write)
    print(
        f"{len(models) * len(requests)} answers, {len(comparison)} dimension rows, {len(observations)} decisions"
    )
    for k in ["correct", "false_confirm", "missed_confirm", "contrasts", "order_flips"]:
        print(k, sum(r[k] for r in results))

    # Equal votes per model. Treat a tie as insufficient support.
    votes = [
        sum(r["turn"] == f"probe_{i:02d}" and r["actual"] == C for r in observations)
        for i in range(len(fixtures))
    ]
    for threshold in [5, 8]:
        errors = [
            expected
            for (_, _, expected, _), n in zip(fixtures, votes, strict=True)
            if (n >= threshold) != (expected == C)
        ]
        print(
            threshold,
            "votes required",
            errors.count(H),
            "false confirms",
            errors.count(C),
            "misses",
        )


if __name__ == "__main__":
    main()
