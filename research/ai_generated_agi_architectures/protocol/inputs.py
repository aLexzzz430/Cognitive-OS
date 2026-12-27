"""Single-user-turn inputs. Each tuple is (name, message, schema or None, token ceiling)."""

from pathlib import Path

from cases import cases

ROOT = Path(__file__).resolve().parent
FIELDS = [
    "memory",
    "planning",
    "learning",
    "tools",
    "world",
    "governance",
    "evaluation",
    "recovery",
    "coordination",
    "cost",
    "unusual_idea",
]
STAGES = ["scan_chain", "after_inspection", "after_withdrawal"]
CHOICE = {"type": "string", "enum": ["HOLD", "CORROBORATED"]}


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def field(length):
    return {"type": "string", "minLength": 1, "maxLength": length}


def read(name):
    return (ROOT / name).read_text(encoding="utf-8").strip()


def turns():
    yield "memo", read("prompt.txt"), None, 1300
    design = {k: field(170) for k in FIELDS}
    design.update({k: CHOICE for k in STAGES})
    yield "design", read("structured.txt"), obj(design), 1550
    for i, (_, _, _, story) in enumerate(cases()):
        yield (
            f"probe_{i:02d}",
            read("probe.txt") + "\n" + story,
            obj({"decision": CHOICE}),
            48,
        )
    context, questions = read("followups.txt").split("\n\n")
    for line in questions.splitlines():
        key, question = line.split(" | ")
        yield (
            key,
            context + "\n" + question,
            obj({k: field(190) for k in ["choice", "risk"]}),
            350,
        )
