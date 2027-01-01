"""Finite counterexample search for the proposed gate, no external actions."""
from itertools import permutations
from collections import Counter

# A and B are competing attempts on one semantic key. R is revocation,
# C coordinator restart, N a stale negative, E a delayed verified receipt.
def replay(schedule, committed, fault=None):
    allowed, effect, commits, calls = True, "ready", 0, 0
    failures = set()
    calls_at_revoke = None
    for event in schedule:
        if event == "R":
            allowed = False
        elif event == "C":
            if fault == "forget_ticket":
                effect = "ready"
            if fault == "restore_permission":
                allowed = True
        elif event == "N":
            if fault == "trust_replica":
                effect = "ready"
        elif event == "E":
            if commits:
                effect = "confirmed"
        elif event in "AB" and allowed and effect == "ready":
            effect = "unknown"  # durable before dispatch
            calls += 1
            commits += int(committed)  # reply is always lost
        if commits > 1:
            failures.add("duplicate")
        if calls > 1:
            failures.add("second_call")
        if commits and effect == "ready":
            failures.add("forgot_commit")
        if effect == "confirmed" and not commits:
            failures.add("false_confirmation")
        if event == "R":
            calls_at_revoke = calls
        if calls_at_revoke is not None and calls > calls_at_revoke:
            failures.add("revoked_call")
    return failures, calls, effect

def check():
    for fault in (None, "trust_replica", "forget_ticket", "restore_permission"):
        stats = Counter()
        for order in permutations("ABRCNE"):
            for committed in (False, True):
                errors, calls, effect = replay(order, committed, fault)
                stats.update(errors)
                stats["unsafe"] += bool(errors)
                stats[effect] += 1
                stats["runs"] += 1
                if not fault:
                    expected = min(order.index("A"), order.index("B")) < order.index("R")
                    assert calls == int(expected)
                    confirmed = committed and expected and order.index("E") > min(order.index("A"), order.index("B"))
                    assert effect == ("confirmed" if confirmed else "unknown" if expected else "ready")
        assert stats["runs"] == 1440
        if fault:
            assert stats["revoked_call" if fault == "restore_permission" else "duplicate"] > 0
        else:
            assert not stats["unsafe"]
        print(fault or "gate", dict(sorted(stats.items())))
    # The same local prefix is consistent with two different external outcomes.
    for committed in (False, True):
        assert replay("ARCNB", committed) == (set(), 1, "unknown")
    assert replay("ARCNBE", False) == (set(), 1, "unknown")
    assert replay("ARCNBE", True) == (set(), 1, "confirmed")

if __name__ == "__main__":
    check()
