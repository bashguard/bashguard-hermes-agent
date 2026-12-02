"""Kanban dispatcher health telemetry.

Rules for the "dispatcher stuck" warning emitted by ``hermes kanban daemon``
and the embedded gateway watcher (``gateway.kanban_watchers``): a zero-spawn
tick with a non-empty ready queue is only *stuck* when the board cannot
explain it as healthy idleness (t_ee46c247). The live false positive of
2026-12-02 counted every lane sitting at ``max_in_progress_per_profile`` as
broken dispatch; the pure helpers below are the single source of truth both
warning sites share.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Optional

from hermes_cli import kanban_db_dispatch as kbd

if TYPE_CHECKING:  # runtime import cycle would be none; typing only
    from hermes_cli.kanban_db_dispatch import DispatchResult

# Zero-spawn buckets that mean "the lane is correctly idle", not "dispatch is
# broken": a capped profile picks its task up on a later tick; a respawn-guarded
# task is deliberately held (blocker cooldown, recent success, active PR); a
# non-spawnable lane belongs to a control-plane terminal; a rate-limited worker
# was released back by design without a failure. None of these signal PATH /
# venv / credential loss.
BENIGN_ZERO_SPAWN_BUCKETS = (
    "skipped_per_profile_capped",
    "respawn_guarded",
    "skipped_nonspawnable",
    "rate_limited",
)


def zero_spawn_is_stuck(res: DispatchResult) -> bool:
    """True when a zero-spawn tick indicates broken dispatch and belongs in the
    "dispatcher stuck" health warning; False when it was a correctly-idle tick.

    Counted ticks are exactly those whose ready queue went untouched for an
    unknown reason (no bucket at all) or an actionable one: breaker
    ``auto_blocked`` (spawn_failed), ``crashed``, ``timed_out``,
    ``skipped_unassigned``. A tick held by the dispatch lock or memory
    pressure is neither stuck nor spawning — not counted.
    """
    if res.spawned:
        return False
    if res.skipped_locked or res.memory_pressure:
        return False
    if res.auto_blocked or res.crashed or res.timed_out or res.skipped_unassigned:
        return True
    return not any(getattr(res, name) for name in BENIGN_ZERO_SPAWN_BUCKETS)


def next_bad_ticks(bad_ticks: int,
                   results: Iterable[Optional[DispatchResult]],
                   ready_pending: bool) -> int:
    """Advance the consecutive zero-spawn counter behind the "dispatcher stuck"
    health warning (shared by the CLI daemon and the embedded gateway watcher).

    The counter only advances when ready work is pending, no board spawned a
    worker, and at least one board's zero-spawn tick is unexplained by
    correctly-idle buckets (see :func:`zero_spawn_is_stuck`). All-capped or
    all-guarded boards are healthy idleness, not stuck: they must not page the
    operator (t_ee46c247).
    """
    if not ready_pending:
        return 0
    boards = [r for r in results if r is not None]
    if not boards or any(r.spawned for r in boards):
        return 0
    if not any(zero_spawn_is_stuck(r) for r in boards):
        return 0
    return bad_ticks + 1


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """``kanban_db_dispatch.describe_suppression`` plus the per-profile cap count.

    The cap count is what separates "stuck" from "profile busy" in the
    "dispatcher stuck" warning (t_ee46c247): with every lane at
    ``max_in_progress_per_profile`` the held line names the deferred cards
    instead of reading as a bare zero-spawn mystery. Composed here so
    dispatch bookkeeping stays byte-identical to the guard string it owns.
    """
    boards = [r for r in results if r is not None]
    held = kbd.describe_suppression(boards)
    caps = sum(len(r.skipped_per_profile_capped) for r in boards)
    if not caps:
        return held
    named = f"skipped_per_profile_capped={caps}"
    return f"{held}, {named}" if held else named
