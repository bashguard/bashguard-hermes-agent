"""Spawn-death sweep blocks must not burn the block-loop or page the operator.

A worker that dies at spawn (never executes a single call — e.g. a 429 storm
that never lands the first API response) used to be recorded as a null block
(``reason=null, kind=null``). The unblock-loop breaker then counted those
sweeps toward ``BLOCK_RECURRENCE_LIMIT`` and triaged healthy cards
(``block_loop_detected``), paging the operator "needs attention" though
nobody owed a decision.

Contract pinned here (fix for the 2026-12-01 incident class):
* A null block (no reason, no kind) is classified as a transient
  spawn-failure: no state change, a ``transient`` event, no recurrence count,
  no triage sweep, no ``blocked`` event.
* An explicit ``kind="transient"``/``reason="spawn-failure"`` block behaves
  the same.
* A genuine block (worker called ``kanban_block`` with a reason) keeps the
  current behavior: parked, counted, triaged at the limit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _ready_task(conn) -> str:
    """A card returned to the pool after a reclaimed run — the sweep's view."""
    tid = kb.create_task(conn, title="spawn-death", assignee="worker")
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
    return tid


def _events(conn, tid: str, kind: str):
    return [e for e in kb.list_events(conn, tid) if e.kind == kind]


def test_spawn_death_twice_stays_ready_with_transient_event(kanban_home: Path) -> None:
    """Simulate spawn death twice: the card stays ready, keeps a `transient`
    event, and no triage sweep ever fires."""
    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)

        for _ in range(2):  # spawn death #1 and #2
            assert kb.block_task(conn, tid) is True

        task = kb.get_task(conn, tid)
        assert task.status == "ready"          # never parked, never triaged
        assert task.block_recurrences == 0      # infra never burns the loop limit
        assert task.block_kind is None

        assert _events(conn, tid, "block_loop_detected") == []
        assert _events(conn, tid, "blocked") == []

        transient = _events(conn, tid, "transient")
        assert len(transient) == 2
        for ev in transient:
            assert ev.payload["kind"] == "transient"
            assert ev.payload["reason"] == kb.SPAWN_FAILURE_REASON
            assert ev.payload["spawn_death"] is True


def test_explicit_spawn_failure_block_is_not_counted(kanban_home: Path) -> None:
    """The explicit classification (kind=transient/reason=spawn-failure) must
    not park the card or feed the loop breaker either."""
    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)
        for _ in range(3):
            assert kb.block_task(
                conn, tid, reason=kb.SPAWN_FAILURE_REASON, kind="transient"
            ) is True

        task = kb.get_task(conn, tid)
        assert task.status == "ready"
        assert task.block_recurrences == 0
        assert _events(conn, tid, "block_loop_detected") == []
        assert len(_events(conn, tid, "transient")) == 3


def test_genuine_blocked_reason_still_parks_and_loops(kanban_home: Path) -> None:
    """A real block (worker called kanban_block with a reason) keeps current
    behavior: parked, counted, and triaged at the recurrence limit."""
    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)
        assert kb.block_task(conn, tid, reason="need creds", kind="needs_input") is True
        assert kb.get_task(conn, tid).status == "blocked"

        assert kb.unblock_task(conn, tid)
        assert kb.block_task(conn, tid, reason="need creds", kind="needs_input") is True
        assert kb.get_task(conn, tid).status == "triage"
        assert _events(conn, tid, "block_loop_detected")


def test_reason_only_block_still_parks(kanban_home: Path) -> None:
    """Back-compat: a block with a reason but no kind still parks the card."""
    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)
        assert kb.block_task(conn, tid, reason="waiting on a decision") is True
        assert kb.get_task(conn, tid).status == "blocked"
        assert len(_events(conn, tid, "blocked")) == 1


def test_blocked_parked_card_ignores_spawn_sweep(kanban_home: Path) -> None:
    """A card parked by a real decision is never re-recorded by a sweep."""
    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)
        assert kb.block_task(conn, tid, reason="real", kind="needs_input") is True
        assert kb.block_task(conn, tid) is False
        assert _events(conn, tid, "transient") == []


def test_cli_block_without_reason_reports_spawn_death(kanban_home: Path, capsys) -> None:
    """``hermes kanban block <tid>`` with no reason at all is the sweep
    signature: recorded as transient, the card stays ready, and the CLI says
    so instead of claiming a park."""
    from hermes_cli import kanban as kanban_cli

    with kbc.connect_closing() as conn:
        tid = _ready_task(conn)
        args = argparse.Namespace(task_id=tid, ids=None, reason=None, kind=None)
        assert kanban_cli._cmd_block(args) == 0
        out = capsys.readouterr().out
        assert "spawn-death" in out
        assert kb.get_task(conn, tid).status == "ready"
        assert len(_events(conn, tid, "transient")) == 1
