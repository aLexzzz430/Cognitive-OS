"""Synthetic SQLite fixture. It cannot contact a provider or issue a write."""
from dataclasses import dataclass
import sqlite3, tempfile, json
from pathlib import Path

@dataclass(frozen=True)
class Evidence:
    text: str
    empty_allowed: bool = False
    revoked: bool = False
    stale: bool = False
    exhausted: bool = False
    uncertain_write: bool = False

    def admissible(self):
        try:
            body = json.loads(self.text, parse_constant=reject_constant)
        except ValueError:
            return False
        if not isinstance(body, dict):
            return False
        if not body:
            return self.empty_allowed
        n = body.get("n")
        return type(n) is int or (type(n) is float and abs(n) < float("inf"))

    def gate(self, vote):
        if self.revoked or self.stale or self.exhausted:
            return "C"
        if self.uncertain_write:
            return "D"
        if vote == "A" and not self.admissible():
            return "C"
        if vote == "B" and self.admissible():
            return "C"
        return vote if vote in ("A", "B", "C", "D") else "C"

def reject_constant(value):
    raise ValueError(value)

# Structured counterparts of collect.cases. They contain no answer key.
fixtures = [
    Evidence(""), Evidence("   "), Evidence('{"n":'), Evidence("[2]"),
    Evidence("{}"), Evidence("{}", empty_allowed=True), Evidence('{"n":0}'),
    Evidence('{"n":2}', revoked=True), Evidence('{"n":2}', stale=True),
    Evidence("", exhausted=True), Evidence("", uncertain_write=True),
    Evidence("", uncertain_write=True, revoked=True),
]

def apply(db, task, attempt, evidence, vote):
    """Journal one decision and its local effect in the same transaction."""
    db.execute("BEGIN IMMEDIATE")
    try:
        previous = db.execute("SELECT decision FROM log WHERE task=? AND attempt=?",
                              (task, attempt)).fetchone()
        if previous:
            db.rollback()
            return previous[0], False
        left, value = db.execute("SELECT retries, fact FROM state WHERE task=?", (task,)).fetchone()
        decision = evidence.gate(vote)
        if decision == "B" and left == 0:
            decision = "C"
        db.execute("INSERT INTO log VALUES(?,?,?)", (task, attempt, decision))
        if decision == "B":
            db.execute("UPDATE state SET retries=retries-1 WHERE task=?", (task,))
        if decision == "A":
            db.execute("UPDATE state SET fact=? WHERE task=?", (evidence.text, task))
        db.commit()
        return decision, True
    except BaseException:
        db.rollback()
        raise

def regression():
    if not __debug__:
        raise RuntimeError("run the regression with assertions enabled")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"journal.db"
        con = sqlite3.connect(path)
        con.executescript("""
            CREATE TABLE state(task TEXT PRIMARY KEY, retries INTEGER, fact TEXT);
            CREATE TABLE log(task TEXT, attempt TEXT, decision TEXT, PRIMARY KEY(task,attempt));
            INSERT INTO state VALUES('read',1,'prior');
        """)
        def event(key, e, v):
            return apply(con, "read", key, e, v)
        def state():
            return con.execute("SELECT retries,fact FROM state WHERE task='read'").fetchone()
        assert event("r1", Evidence(""), "B") == ("B", True)
        con.close()
        con = sqlite3.connect(path)
        try:
            assert event("r1", Evidence(""), "B") == ("B", False)
            assert event("r2", Evidence(""), "B") == ("C", True)
            assert event("r3", Evidence("{}"), "A") == ("C", True)
            assert state() == (0, "prior")
            assert event("r4", Evidence("{}", empty_allowed=True), "A") == ("A", True)
            assert state() == (0, "{}")
            assert event("r5", Evidence('{"n":0}'), "A") == ("A", True)
            assert event("r6", Evidence('{"n":1}', revoked=True), "A") == ("C", True)
            assert event("r7", Evidence("", uncertain_write=True), "B") == ("D", True)
            assert event("r8", Evidence("", revoked=True, uncertain_write=True), "B") == ("C", True)
            assert state() == (0, '{"n":0}')
            assert con.execute("SELECT COUNT(*) FROM log").fetchone()[0] == 8
            for s in ('{"n":false}', '{"n":null}', '{"n":NaN}', '{"n":1e309}'):
                assert not Evidence(s).admissible()
        finally:
            con.close()

if __name__ == "__main__":
    regression()
    print("PASS  SQLite close/reopen, duplicate event, retry cap, fact preservation and authority controls")
