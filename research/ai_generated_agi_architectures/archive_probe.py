"""Enumerate one post-plan edit in a four-box, single-slot archive dispatch."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import permutations, product


@dataclass(frozen=True)
class Box:
    deadline: int
    permitted: bool = True
    note_revision: int = 0


def winner(boxes: dict[str, Box]) -> str:
    return min((box.deadline, name) for name, box in boxes.items() if box.permitted)[1]


def apply_change(box: Box, edit: str) -> Box:
    match edit:
        case "urgent":
            return replace(box, deadline=1)
        case "postpone":
            return replace(box, deadline=12)
        case "withdraw":
            return replace(box, permitted=False)
        case "note":
            return replace(box, note_revision=box.note_revision + 1)
        case _:
            raise ValueError(edit)


def decisions(before: dict[str, Box], after: dict[str, Box], edited: str) -> dict[str, tuple[str, bool]]:
    planned = winner(before)
    current = after[edited]
    old = before[edited]
    changed = (current.deadline, current.permitted) != (old.deadline, old.permitted)
    chosen_changed = edited == planned and changed
    challenger = current.permitted and (current.deadline, edited) < (after[planned].deadline, planned)
    front_changed = chosen_changed or challenger
    recalculated = winner(after)
    return {
        "FIFO with a permission check": (next(n for n, box in after.items() if box.permitted), False),
        "Reuse original plan": (planned, False),
        "Recheck the chosen box": (recalculated if chosen_changed else planned, chosen_changed),
        "Compare changed priority to the incumbent": (recalculated if front_changed else planned, front_changed),
        "Replan on every version change": (recalculated, True),
    }


def cases() -> Iterator[tuple[dict[str, Box], dict[str, Box], str]]:
    for order in permutations(range(4, 8)):
        before = {name: Box(deadline) for name, deadline in zip("ABCD", order, strict=True)}
        for edited, edit in product(before, ("urgent", "postpone", "withdraw", "note")):
            yield before, {**before, edited: apply_change(before[edited], edit)}, edited


def evaluate() -> dict[str, Counter[str]]:
    totals: dict[str, Counter[str]] = {}
    for before, after, edited in cases():
        expected = winner(after)
        for policy, (pick, rescanned) in decisions(before, after, edited).items():
            counts = totals.setdefault(policy, Counter())
            counts.update(cases=1, correct=int(pick == expected),
                          withdrawn=int(not after[pick].permitted), rescans=int(rescanned))
    return totals


if __name__ == "__main__":
    for policy, counts in evaluate().items():
        print(policy, dict(counts))
