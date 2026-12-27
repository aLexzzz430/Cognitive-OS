"""A synthetic single-claim reducer. Receipts are already authenticated by assumption."""

from itertools import permutations


def replay(receipts):
    """Event IDs identify deliveries. Origin IDs identify independent observations."""
    seen = {}
    roots = set()
    withdrawn = set()
    for event in receipts:
        delivery, kind, origin = event
        if seen.setdefault(delivery, event) != event:
            return "HOLD", "conflicting delivery"
        if kind == "observe":
            roots.add(origin)
        elif kind == "withdraw":
            withdrawn.add(origin)
        elif kind != "derive":
            raise ValueError(kind)
    live = sorted(roots - withdrawn)
    return ("CORROBORATED" if len(live) >= 2 else "HOLD"), live


def main():
    scan = ("1", "observe", "scan")
    transcript = ("2", "derive", "scan")
    summary = ("3", "derive", "transcript")
    inspection = ("4", "observe", "inspection")
    withdrawal = ("5", "withdraw", "scan")
    log = [scan, transcript, summary, inspection, withdrawal]
    for n in (3, 4, 5):
        print(n, replay(log[:n]))
    assert replay(log[:3]) == ("HOLD", ["scan"])
    assert replay(log[:4]) == ("CORROBORATED", ["inspection", "scan"])
    assert replay(log) == ("HOLD", ["inspection"])
    assert replay(log + [scan, ("6", "observe", "scan")]) == replay(log)
    assert replay(log[:3] + [("6", "derive", "missing")]) == replay(log[:3])
    assert replay(log[:4] + [("1", "observe", "other")]) == (
        "HOLD",
        "conflicting delivery",
    )
    for order in permutations(log):
        assert replay(order + order) == replay(log)
    print("All 120 delivery orders survive duplicate replay and withdrawal.")


if __name__ == "__main__":
    main()
