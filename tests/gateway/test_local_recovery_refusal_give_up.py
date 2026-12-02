"""A receipt whose check can never pass is refused a bounded number of times, then parked as stuck.

The live fault: one local session's receipt row was gone while a 5s sweep kept restoring it, so
``gateway.session_local_recovery`` logged ``receipt refused: storage_unavailable`` once per tick
forever (854+ lines in 80 minutes) — no backoff, no give-up, no alert. The contract: identical
consecutive refusals log the first time and the give-up time, never more; the session ends in a
parked state naming its reason; a healthy session's recovery is untouched.
"""
import logging
from types import SimpleNamespace

import pytest

from gateway.session_controls import AuthorityConnection
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import policy_key, raw_holder


async def _owner(tmp_path, monkeypatch, instance_id):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _adapter_for_source=lambda source: None)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id=instance_id)
    return authority, AuthorityConnection(authority, object(), {'user_id': 'owner'})


def _delete_receipt(store, sid):
    """The live shape: the receipt row is gone, so every read refuses ``storage_unavailable``."""
    raw_holder(store)._execute_write(
        lambda conn: conn.execute('DELETE FROM state_meta WHERE key=?', (policy_key(sid),)))


def _corrupt_receipt(store, sid):
    """A different durable refusal: the receipt exists but does not parse (a different check text)."""
    raw_holder(store)._execute_write(
        lambda conn: conn.execute('INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)',
                                  (policy_key(sid), 'not-json')))


def _refusal_lines(caplog, sid):
    return [r for r in caplog.records if 'session_local_recovery' in r.name and sid in r.getMessage()
            and 'refus' in r.getMessage()]


@pytest.mark.asyncio
async def test_repeated_identical_refusals_log_bounded_then_park_as_stuck(tmp_path, monkeypatch, caplog):
    from gateway import session_local_recovery as recovery
    from gateway.session_local import create_local_session

    monkeypatch.setattr(recovery, '_REFUSAL_GIVE_UP', 3)
    caplog.set_level(logging.WARNING, logger='gateway.session_local_recovery')
    authority, connection = await _owner(tmp_path, monkeypatch, 'first')
    try:
        ref = create_local_session(authority, connection.actor, {'request_id': 'r', 'source': 'tui',
                                                                 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
        sid = ref.session_id
        _delete_receipt(authority.persistence, sid)
        for _ in range(30):  # the sweep's cadence: far past any sane give-up
            with pytest.raises(recovery._ReceiptRefused):
                recovery.prepare_local_session(authority, sid)
        lines = _refusal_lines(caplog, sid)
        assert len(lines) == 2, f'expected first-refusal + give-up lines, got {len(lines)}: {[r.getMessage() for r in lines]}'
        assert 'recovery stuck' in lines[1].getMessage()
        assert 'storage_unavailable' in lines[1].getMessage(), 'the parked state names its reason'
        streak = authority._local_refusal_streaks[sid]
        assert streak[1] >= 3 and 'local_receipt' in streak[0]
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_parked_session_stays_parked_until_cleared_then_recovers(tmp_path, monkeypatch, caplog):
    """The give-up is terminal: repairing the receipt does not resurrect the session until the
    stuck state is cleared (operator action), after which the restore succeeds."""
    from gateway import session_local_recovery as recovery
    from gateway.session_local import create_local_session

    monkeypatch.setattr(recovery, '_REFUSAL_GIVE_UP', 3)
    caplog.set_level(logging.WARNING, logger='gateway.session_local_recovery')
    authority, connection = await _owner(tmp_path, monkeypatch, 'first')
    try:
        ref = create_local_session(authority, connection.actor, {'request_id': 'r', 'source': 'tui',
                                                                 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
        sid = ref.session_id
        with raw_holder(authority.persistence)._read_ctx() as conn:
            receipt_value = conn.execute('SELECT value FROM state_meta WHERE key=?', (policy_key(sid),)).fetchone()[0]
        _delete_receipt(authority.persistence, sid)
        for _ in range(5):
            with pytest.raises(recovery._ReceiptRefused):
                recovery.prepare_local_session(authority, sid)
        assert len(_refusal_lines(caplog, sid)) == 2
        # Repair the receipt: still parked (no storage read, no log growth).
        raw_holder(authority.persistence)._execute_write(
            lambda conn: conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)', (policy_key(sid), receipt_value)))
        with pytest.raises(recovery._ReceiptRefused):
            recovery.prepare_local_session(authority, sid)
        assert len(_refusal_lines(caplog, sid)) == 2
        recovery.clear_local_recovery_stuck(authority, sid)
        assert recovery.prepare_local_session(authority, sid)[0]['session_id'] == sid
        assert sid not in getattr(authority, '_local_refusal_streaks', {})
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_different_check_restarts_the_streak(tmp_path, monkeypatch, caplog):
    """A new event (the failure changes shape) is judged and logged again from scratch."""
    from gateway import session_local_recovery as recovery
    from gateway.session_local import create_local_session

    monkeypatch.setattr(recovery, '_REFUSAL_GIVE_UP', 3)
    caplog.set_level(logging.WARNING, logger='gateway.session_local_recovery')
    authority, connection = await _owner(tmp_path, monkeypatch, 'first')
    try:
        ref = create_local_session(authority, connection.actor, {'request_id': 'r', 'source': 'tui',
                                                                 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
        sid = ref.session_id
        _delete_receipt(authority.persistence, sid)
        for _ in range(2):  # two identical refusals: one line so far
            with pytest.raises(recovery._ReceiptRefused):
                recovery.prepare_local_session(authority, sid)
        assert len(_refusal_lines(caplog, sid)) == 1
        _corrupt_receipt(authority.persistence, sid)  # a different check: the streak restarts
        with pytest.raises(recovery._ReceiptRefused):
            recovery.prepare_local_session(authority, sid)
        assert len(_refusal_lines(caplog, sid)) == 2
        assert authority._local_refusal_streaks[sid][1] == 1
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_healthy_session_recovery_never_enters_the_streak(tmp_path, monkeypatch, caplog):
    """The give-up mechanism is invisible to sessions that restore: no streak entry, no extra log."""
    from gateway import session_local_recovery as recovery
    from gateway.session_local import create_local_session

    caplog.set_level(logging.WARNING, logger='gateway.session_local_recovery')
    authority, connection = await _owner(tmp_path, monkeypatch, 'first')
    try:
        ref = create_local_session(authority, connection.actor, {'request_id': 'r', 'source': 'tui',
                                                                 'cwd': str(tmp_path), 'model': 'm', 'toolsets': []})
        for _ in range(5):
            assert recovery.prepare_local_session(authority, ref.session_id)[0]['session_id'] == ref.session_id
        assert ref.session_id not in getattr(authority, '_local_refusal_streaks', {})
        assert _refusal_lines(caplog, ref.session_id) == []
    finally:
        await connection.close()
        close_stores_under(authority.persistence.scope.profile_dir)
