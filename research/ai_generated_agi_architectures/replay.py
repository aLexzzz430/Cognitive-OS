"""Offline counterexample for the proposed route gate. Python 3.10+, stdlib."""
from dataclasses import dataclass, replace
from itertools import pairwise
import unittest


@dataclass(frozen=True)
class Snapshot:
    version: int
    # Directed links and traversal times. Missing links are unavailable.
    links: tuple[tuple[str, str, int], ...]
    remaining: int


@dataclass(frozen=True)
class Proposal:
    version: int
    path: str  # Single-character nodes in this fixture.


def check(state: Snapshot, proposal: Proposal) -> str:
    if state.version != proposal.version:
        return "stale"
    if not proposal.path.startswith("A") or not proposal.path.endswith("D"):
        return "wrong endpoints"
    costs = {(a, b): cost for a, b, cost in state.links}
    try:
        travel = sum(costs[edge] for edge in pairwise(proposal.path))
    except KeyError:
        return "unavailable"
    return "late" if travel > state.remaining else "admit"


OPEN = Snapshot(1, (("A", "B", 1), ("B", "D", 1),
                    ("A", "C", 2), ("C", "D", 2)), 4)
CLOSED = Snapshot(2, OPEN.links[1:], 4)


class GateTest(unittest.TestCase):
    def test_closure_between_proposal_and_execution(self):
        cached = Proposal(1, "ABD")
        self.assertEqual(check(OPEN, cached), "admit")
        self.assertEqual(check(CLOSED, cached), "stale")
        # Simply refreshing the version cannot legitimize the old route.
        self.assertEqual(check(CLOSED, replace(cached, version=2)), "unavailable")
        self.assertEqual(check(CLOSED, Proposal(2, "ACD")), "admit")

    def test_no_time_for_detour(self):
        state = replace(CLOSED, version=3, remaining=3)
        self.assertEqual(check(state, Proposal(3, "ACD")), "late")

    def test_omitted_delivery(self):
        self.assertEqual(check(CLOSED, Proposal(2, "AC")), "wrong endpoints")

    def test_each_single_link_closure(self):
        for i, (a, b, _) in enumerate(OPEN.links):
            state = Snapshot(2, OPEN.links[:i] + OPEN.links[i + 1:], 4)
            for path in ("ABD", "ACD"):
                with self.subTest(closed=a + b, path=path):
                    expected = "unavailable" if a + b in path else "admit"
                    self.assertEqual(check(state, Proposal(2, path)), expected)


if __name__ == "__main__":
    unittest.main()
