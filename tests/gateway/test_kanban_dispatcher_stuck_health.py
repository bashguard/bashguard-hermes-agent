"""Regression tests for the "dispatcher stuck" health telemetry (t_ee46c247).

Live failure (2026-12-02): every lane sat at ``max_in_progress_per_profile`` and
ready cards were respawn-guarded — all *correctly idle* — yet the counter
flagged 60 consecutive zero-spawn ticks and warned "dispatcher stuck". The
counter must only advance on zero-spawn ticks the board cannot explain as
healthy idleness.
"""
from __future__ import annotations

from gateway import kanban_watchers
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_health as kbh


def _res(**kw):
    return kbd.DispatchResult(**kw)


class TestZeroSpawnIsStuck:
    def test_capped_only_is_not_stuck(self):
        # The exact live shape: ready cards deferred because profiles are busy.
        res = _res(skipped_per_profile_capped=[("t1", "coder-1", 1), ("t2", "coder-2", 1)])
        assert not kbh.zero_spawn_is_stuck(res)

    def test_respawn_guarded_only_is_not_stuck(self):
        res = _res(respawn_guarded=[("t3", "active_pr")])
        assert not kbh.zero_spawn_is_stuck(res)

    def test_nonspawnable_only_is_not_stuck(self):
        res = _res(skipped_nonspawnable=["t4"])
        assert not kbh.zero_spawn_is_stuck(res)

    def test_rate_limited_only_is_not_stuck(self):
        res = _res(rate_limited=["t5"])
        assert not kbh.zero_spawn_is_stuck(res)

    def test_no_buckets_at_all_is_stuck(self):
        # Ready work, zero spawns, nothing held it back — unknown breakage.
        assert kbh.zero_spawn_is_stuck(_res())

    def test_spawn_failed_breaker_is_stuck(self):
        assert kbh.zero_spawn_is_stuck(_res(auto_blocked=["t6"]))

    def test_crashed_is_stuck(self):
        assert kbh.zero_spawn_is_stuck(_res(crashed=["t7"]))

    def test_timed_out_is_stuck(self):
        assert kbh.zero_spawn_is_stuck(_res(timed_out=["t8"]))

    def test_unassigned_is_stuck(self):
        assert kbh.zero_spawn_is_stuck(_res(skipped_unassigned=["t9"]))

    def test_benign_mixed_with_actionable_is_stuck(self):
        # A capped lane does not excuse a co-existing breaker trip.
        res = _res(skipped_per_profile_capped=[("t1", "coder-1", 1)],
                    auto_blocked=["t2"])
        assert kbh.zero_spawn_is_stuck(res)

    def test_spawned_tick_is_never_stuck(self):
        assert not kbh.zero_spawn_is_stuck(_res(spawned=[("t", "p", 1)]))

    def test_lock_and_memory_hold_is_not_stuck(self):
        assert not kbh.zero_spawn_is_stuck(_res(skipped_locked=True))
        assert not kbh.zero_spawn_is_stuck(_res(memory_pressure="critical"))


class TestNextBadTicks:
    def test_all_capped_board_never_advances_counter(self):
        # The acceptance repro: 2 lanes at cap + ready cards, 10 ticks on.
        capped = _res(skipped_per_profile_capped=[("t1", "coder-1", 1), ("t2", "coder-2", 1)])
        bad = 0
        for _ in range(10):
            bad = kbh.next_bad_ticks(bad, [capped], True)
        assert bad < kanban_watchers._HEALTH_WINDOW

    def test_all_guarded_board_never_advances_counter(self):
        guarded = _res(respawn_guarded=[("t3", "active_pr"), ("t4", "recent_success")])
        bad = 0
        for _ in range(10):
            bad = kbh.next_bad_ticks(bad, [guarded], True)
        assert bad == 0

    def test_unknown_tick_advances_counter(self):
        bad = 0
        for _ in range(3):
            bad = kbh.next_bad_ticks(bad, [_res()], True)
        assert bad == 3

    def test_actionable_tick_advances_counter(self):
        bad = kbh.next_bad_ticks(0, [_res(crashed=["t1"])], True)
        assert bad == 1

    def test_no_ready_work_resets(self):
        assert kbh.next_bad_ticks(5, [_res()], False) == 0

    def test_any_board_spawning_resets(self):
        capped = _res(skipped_per_profile_capped=[("t1", "coder-1", 1)])
        spawned = _res(spawned=[("t2", "coder-3", 1)])
        assert kbh.next_bad_ticks(3, [capped, spawned], True) == 0

    def test_mixed_boards_one_broken_lane_counts(self):
        capped = _res(skipped_per_profile_capped=[("t1", "coder-1", 1)])
        broken = _res()  # ready work on this board, zero spawns, no explanation
        assert kbh.next_bad_ticks(0, [capped, broken], True) == 1

    def test_none_entries_and_empty_results_do_not_warn(self):
        assert kbh.next_bad_ticks(3, [None, None], True) == 0
        assert kbh.next_bad_ticks(3, [], True) == 0


class TestDescribeSuppression:
    def test_capped_lane_shows_in_held_string(self):
        # The accepted fallback evidence: the warning names "profile busy".
        res = _res(skipped_per_profile_capped=[("t1", "coder-1", 1), ("t2", "coder-2", 1)],
                    respawn_guarded=[("t3", "active_pr")])
        held = kbh.describe_suppression([res])
        assert "skipped_per_profile_capped=2" in held
        assert "active_pr=1" in held

    def test_capped_alone_without_other_holds(self):
        res = _res(skipped_per_profile_capped=[("t1", "coder-1", 1)])
        assert kbh.describe_suppression([res]) == "skipped_per_profile_capped=1"

    def test_no_caps_unchanged_from_dispatch_string(self):
        res = _res(respawn_guarded=[("t3", "active_pr")])
        assert kbh.describe_suppression([res]) == kbd.describe_suppression([res])

    def test_none_results_tolerated(self):
        assert kbh.describe_suppression([None]) == ""

    def test_empty_results_empty_string(self):
        assert kbh.describe_suppression([]) == ""
