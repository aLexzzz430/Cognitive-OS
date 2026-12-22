"""Regression tests for a tick that outlives its lease."""

import pytest

from core.runtime import state_store
from core.runtime.long_run_supervisor import LongRunSupervisor
from core.runtime.state_store import RuntimeStateStore


@pytest.mark.parametrize("handoff_at", [109.0, 110.0, 111.0])
def test_late_tick_cleanup_preserves_replacement_lease(tmp_path, monkeypatch, handoff_at):
    # Same worker ID may renew early or reacquire at/after expiration.
    now = 100.0
    monkeypatch.setattr(state_store, "utc_ts", lambda: now)
    path = tmp_path / "state.sqlite3"
    first = RuntimeStateStore(path)
    second = RuntimeStateStore(path)
    try:
        supervisor = LongRunSupervisor(
            state_store=first, runs_root=tmp_path / "runs", worker_id="worker", lease_ttl_seconds=10
        )
        run_id = supervisor.create_run("test handoff")
        replacement = {}

        def handoff(run):
            nonlocal now
            now = handoff_at
            replacement.update(second.acquire_lease(run, worker_id="worker", ttl_seconds=10))
            assert replacement["acquired"]
            raise RuntimeError("old tick failed")

        monkeypatch.setattr(first, "get_run", handoff)
        with pytest.raises(RuntimeError, match="old tick failed"):
            supervisor.tick_once(run_id)

        # The first tick has now executed its finally block.
        other = second.acquire_lease(run_id, worker_id="other", ttl_seconds=10)
        assert not other["acquired"]
        assert other["lease_id"] == replacement["lease_id"]
    finally:
        second.close()
        first.close()


def test_current_tick_still_releases_its_own_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(state_store, "utc_ts", lambda: 100.0)
    store = RuntimeStateStore(tmp_path / "state.sqlite3")
    try:
        supervisor = LongRunSupervisor(state_store=store, runs_root=tmp_path / "runs")
        run_id = supervisor.create_run("idle")
        assert supervisor.tick_once(run_id)["status"] == "IDLE"
        assert store.acquire_lease(run_id, worker_id="next", ttl_seconds=10)["acquired"]
    finally:
        store.close()
