"""Offline experiment only. One fixed principal, reservation task, day and zone.

A revision is the operation ID in this tiny namespace. No provider or network.
The decision log here is authoritative, with no expiry, edits to drafts or
external policy. Each call owns its transaction on a fresh or idle connection.
"""

import sqlite3

import replay as r


def setup(db: sqlite3.Connection):
    db.executescript("""
        CREATE TABLE preference(room TEXT);
        INSERT INTO preference VALUES ('Cedar');
        CREATE TABLE decision(rev INTEGER, room TEXT, at_time TEXT, people INTEGER);
        CREATE TABLE outbox(
            rev INTEGER PRIMARY KEY, room TEXT, at_time TEXT, people INTEGER,
            state TEXT NOT NULL, receipt TEXT
        );
    """)


def deliver(db, event):
    with db:
        fields = (None, None, None) if event.scope is None else event.scope
        db.execute("INSERT INTO decision VALUES (?, ?, ?, ?)", (event.revision, *fields))


def eligible(db, revision, request):
    # Include all equal tips so the original rule can reject conflicts.
    rows = db.execute("SELECT * FROM decision WHERE rev = (SELECT MAX(rev) FROM decision)")
    events = tuple(r.Decision(a, None if b is None else (b, c, d)) for a, b, c, d in rows)
    return r.decide(r.Case(events, revision, request=request)) == "BOOK"


def enqueue(db, revision, request):
    """Exactly one queue row per grant, even with multiple planners."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not eligible(db, revision, request):
            return False
        added = db.execute(
            "INSERT INTO outbox VALUES (?, ?, ?, ?, 'queued', NULL) ON CONFLICT(rev) DO NOTHING",
            (revision, *request),
        )
        return added.rowcount == 1


def task_started(db):
    return db.execute(
        "SELECT 1 FROM outbox WHERE state IN ('dispatching', 'confirmed') LIMIT 1"
    ).fetchone() is not None


def start(db, revision):
    """Only the invocation that commits dispatching receives a ticket."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        request = db.execute(
            "SELECT room, at_time, people FROM outbox WHERE rev = ? AND state = 'queued'",
            (revision,),
        ).fetchone()
        if request is None:
            return None
        if not eligible(db, revision, request):
            state = "retired"
        elif task_started(db):
            # A new grant can replace an unused grant. It cannot create a
            # second reservation for this one task. Reconcile separately.
            state = "held"
        else:
            state = "dispatching"
        db.execute("UPDATE outbox SET state = ? WHERE rev = ?", (state, revision))
        return revision if state == "dispatching" else None


def status(db, revision):
    return db.execute("SELECT state, receipt FROM outbox WHERE rev = ?", (revision,)).fetchone()


def reconcile(db, revision, receipt):
    """A missing receipt leaves an uncertain dispatch unresolved. Never reissue it."""
    if receipt is None:
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        before = status(db, revision)
        if before == ("confirmed", receipt):
            return
        if not receipt or before != ("dispatching", None):
            raise ValueError("Unmatched receipt")
        db.execute(
            "UPDATE outbox SET state = 'confirmed', receipt = ? WHERE rev = ?",
            (receipt, revision),
        )
