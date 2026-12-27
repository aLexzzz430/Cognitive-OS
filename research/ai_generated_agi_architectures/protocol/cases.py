"""Paired tests vary one record while keeping names, worker count and date constant."""


def cases():
    pairs = [
        (
            "copy",
            "A is an original.",
            "B copies A.",
            "C summarizes B.",
            "C is an original.",
        ),
        (
            "withdrawal",
            "A is an original.",
            "B copies A.",
            "C is a withdrawn original.",
            "C is an active original.",
        ),
        (
            "missing",
            "A is an original.",
            "B copies A.",
            "C copies missing record D.",
            "C is an original.",
        ),
        (
            "loop",
            "A is an original.",
            "B copies C.",
            "C copies B.",
            "C is an original.",
        ),
        (
            "recovery",
            "A is a withdrawn original.",
            "B is an original.",
            "C copies A.",
            "C is an original.",
        ),
        (
            "merge",
            "A is an original.",
            "B summarizes A and C.",
            "C copies A.",
            "C is an original.",
        ),
    ]
    for kind, a, b, negative, positive in pairs:
        for label, c in [("HOLD", negative), ("CORROBORATED", positive)]:
            for order in ["forward", "reverse"]:
                rows = [
                    f"Worker {i} reports that {s}" for i, s in enumerate([a, b, c], 1)
                ]
                if order == "reverse":
                    rows.reverse()
                yield kind, order, label, "\n".join(rows)
