"""Live feed for owner-run kanban workers: the owner tees its own turn activity into the
task's worker log.

WHY THIS EXISTS
---------------
The dispatcher's spawned worker is ``hermes_cli.kanban_worker_client`` — a thin client that
submits the claim to the profile OWNER's gateway and "never runs an agent" (commit
``5aeba055f28``, 2026-09-10, "route claimed Kanban tasks through trusted owner admission").
Before that change the dispatcher spawned a real ``hermes -p <profile> chat -q`` subprocess
whose stdout *was* the worker log, so the dashboard's Worker log panel and ``hermes kanban
log`` streamed the run live.

After it, the agent runs INSIDE the owner process, and the only thing writing the per-task log
is the thin client: a ``Session: <id>`` line, then the attempt's last output at the end. The
panel therefore shows a session id and nothing else while a run is in flight, and an operator
cannot watch — or interrupt — a worker mid-run.

The activity is not lost (it reaches the session store and the gateway's event stream), but the
panel reads the *file*. This module closes the gap at the source: when the owner executes a
kanban claim it appends its own reasoning/text deltas and tool lifecycle to that same file, so
the panel shows the live feed again.

Deliberately a no-op for every non-kanban turn: it keys off the ``HERMES_KANBAN_TASK`` /
``HERMES_KANBAN_BOARD`` vars that ``session_kanban.bind_worker_context`` sets on this process.
"""
import json
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

MAX_LINE_CHARS = 2000          # a single rendered line; long payloads are clipped
MAX_FIELD_CHARS = 900          # per tool arg / result field inside a line
_lock = threading.Lock()
_active = {}


def _task_and_board():
    """(task_id, board) for this process, or (None, None) when it is not a kanban worker."""
    task = os.environ.get('HERMES_KANBAN_TASK')
    board = os.environ.get('HERMES_KANBAN_BOARD')
    return (task or None, board or None)


def _clip(text, limit):
    text = str(text or '').replace('\r', '')
    if len(text) <= limit:
        return text
    return text[:limit] + f' … (+{len(text) - limit} chars)'


def _stamp():
    return time.strftime('%H:%M:%S')


class TaskLog:
    """Append-only, bounded sink for one kanban task's worker log."""

    def __init__(self, path):
        self.path = path
        self._buf = []
        self._closed = False

    # -- writers -----------------------------------------------------------
    def _append(self, text):
        if self._closed or not text:
            return
        # 0600 from creation: the log carries tool payloads.
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, text.encode('utf-8', 'replace'))
            finally:
                os.close(fd)
        except OSError:
            # Never let logging break the turn.
            self._closed = True

    def _line(self, text):
        self._append(_clip(text, MAX_LINE_CHARS).rstrip() + '\n')

    def delta(self, text):
        """Assistant text / reasoning as it streams; flushed per line so the feed stays live."""
        if self._closed or not text:
            return
        self._buf.append(str(text))
        joined = ''.join(self._buf)
        while '\n' in joined:
            line, _, joined = joined.partition('\n')
            self._line(f'[{_stamp()}] {line}')
        self._buf = [joined] if joined else []
        if len(joined) > MAX_LINE_CHARS:      # a long unbroken line still surfaces
            self._line(f'[{_stamp()}] {joined}')
            self._buf = []

    def tool_start(self, name, args):
        self._flush()
        self._line(f'[{_stamp()}] 🔧 {self._render_call(name, args)}')

    def tool_complete(self, name, result):
        self._line(f'[{_stamp()}] ↳ {_clip(result, MAX_FIELD_CHARS).strip()}')

    def note(self, text):
        self._flush()
        self._line(f'[{_stamp()}] {text}')

    # -- helpers -----------------------------------------------------------
    def _flush(self):
        if self._buf:
            pending, self._buf = ''.join(self._buf), []
            if pending.strip():
                self._line(f'[{_stamp()}] {pending}')

    def _render_call(self, name, args):
        """`name(key=value, …)` from the executor-redacted display args."""
        if not isinstance(args, dict) or not args:
            return f'{name}()'
        parts = []
        for key, value in list(args.items())[:6]:
            parts.append(f'{key}={_clip(value, 200)}')
        return f'{name}({", ".join(parts)})'

    def close(self):
        if not self._closed:
            self._flush()
            self._closed = True


def open_task_log():
    """The task's worker-log sink, or None when this turn is not a kanban worker.

    Never raises: a logging failure must not fail the attempt.
    """
    task, board = _task_and_board()
    if not task:
        return None
    key = (task, board)
    with _lock:
        existing = _active.get(key)
        if existing is not None and not existing._closed:
            return existing
        try:
            from hermes_cli import kanban_db as kb
            path = kb.worker_log_path(task, board=board)
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except Exception:
            # Never fail the attempt over logging -- but say so once, in the worker log the
            # operator already has, so a broken feed is visible instead of silently absent.
            logger.warning('kanban worker log unavailable for %s (board %s); live feed disabled',
                           task, board, exc_info=True)
            return None
        sink = TaskLog(path)
        sink.note('──── live activity (owner-run worker) ────')
        _active[key] = sink
        return sink


def close_task_log(sink):
    if sink is not None:
        try:
            sink.close()
        except Exception:
            pass
        with _lock:
            for key, value in list(_active.items()):
                if value is sink:
                    _active.pop(key, None)


def render_call(name, args):
    """Shared with tool_frame so the log and the UI agree on how a call reads."""
    return TaskLog.__new__(TaskLog)._render_call(name, args)